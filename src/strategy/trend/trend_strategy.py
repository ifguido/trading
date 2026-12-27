"""Estrategia de tendencia diaria: Donchian solo largo, concentrada en las mas fuertes.

Una vez por dia, apenas cierra la vela diaria de Binance (00:00 UTC), baja el
ultimo ano de velas diarias de cada moneda por REST, decide que monedas tener
(rules.select_targets) y publica las senales:

1. CLOSE para cada moneda que no esta entre las elegidas (si no hay posicion, el
   gestor de riesgo la ignora).
2. LONG para cada elegida (si ya esta comprada, el gestor de riesgo la ignora).

Las ventas van primero para liberar lugar y saldo. No depende de velas armadas
con ticks ni guarda estado: al reiniciar recalcula todo desde el historial.
El stop que exige el gestor de riesgo es de emergencia (``emergency_stop_pct``
debajo del precio): la salida normal es la regla diaria.
"""

from __future__ import annotations

import asyncio
import logging
import time
from decimal import Decimal
from typing import Any, Awaitable, Callable

import pandas as pd

from src.core.event_bus import EventBus
from src.core.events import CandleEvent, OrderBookEvent, SignalDirection, SignalEvent, TickEvent
from src.strategy.base_strategy import BaseStrategy
from src.strategy.trend.rules import TrendDecision, TrendParams, select_targets

logger = logging.getLogger(__name__)

_DAY_MS = 86_400_000
FetchDaily = Callable[[str, int], Awaitable[list[list[float]]]]


class TrendStrategy(BaseStrategy):
    """Ver docstring del modulo. Parametros (``params``):

    entry_days, exit_days, momentum_days, top_k: reglas (ver rules.py).
    emergency_stop_pct: distancia del stop de emergencia (0.30 = 30% debajo).
    run_after_seconds: segundos despues de las 00:00 UTC para evaluar (default 60).
    history_days: velas diarias a pedir (default 365).
    exchange_config, market: para crear el cliente publico de Binance.
    fetch_daily: (tests) corrutina (symbol, limit) -> filas OHLCV, reemplaza al exchange.
    """

    def __init__(
        self,
        name: str,
        symbols: list[str],
        event_bus: EventBus,
        params: dict[str, Any] | None = None,
        ai_model: Any | None = None,
        feature_pipeline: Any | None = None,
        symbol_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(name, symbols, event_bus, params, ai_model, feature_pipeline)
        p = self._params
        self.rules = TrendParams(
            entry_days=int(p.get("entry_days", 20)),
            exit_days=int(p.get("exit_days", 10)),
            momentum_days=int(p.get("momentum_days", 20)),
            top_k=int(p.get("top_k", 5)),
        )
        self._stop_pct = Decimal(str(p.get("emergency_stop_pct", "0.30")))
        self._run_after = float(p.get("run_after_seconds", 60))
        self._history_days = int(p.get("history_days", 365))
        self._fetch_daily: FetchDaily | None = p.get("fetch_daily")
        self._exchange_config = p.get("exchange_config")
        self._market = p.get("market", "spot")
        self._exchange: Any = None
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self.last_decision: TrendDecision | None = None
        self.last_run_ts: float | None = None

    # -- Ciclo de vida ---------------------------------------------------------

    async def initialize(self) -> None:
        await super().initialize()
        if self._fetch_daily is None:
            from src.core.markets import make_exchange

            self._exchange = make_exchange(self._exchange_config, self._market, authenticated=False)
            self._fetch_daily = self._fetch_from_exchange
        if self._params.get("schedule", True):
            self._task = asyncio.create_task(self._scheduler(), name=f"{self._name}:daily")
        logger.info(
            "Trend strategy ready: %d symbols, entry %dd / exit %dd, top %d, emergency stop %.0f%%",
            len(self._symbols), self.rules.entry_days, self.rules.exit_days, self.rules.top_k,
            float(self._stop_pct * 100),
        )

    async def shutdown(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        if self._exchange is not None:
            try:
                await self._exchange.close()
            except Exception:
                logger.debug("Error closing trend exchange client", exc_info=True)
            self._exchange = None
        await super().shutdown()

    async def _scheduler(self) -> None:
        # Al arrancar se evalua con la ultima vela cerrada (dejar que conecten los feeds).
        await asyncio.sleep(float(self._params.get("startup_delay", 15)))
        while True:
            try:
                await self.evaluate()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Trend daily evaluation failed (will retry at the next run)")
            await asyncio.sleep(self.seconds_until_next_run(time.time()))

    def seconds_until_next_run(self, now: float) -> float:
        """Segundos hasta la proxima evaluacion (00:00 UTC + run_after)."""
        day = 86_400
        next_run = (now // day) * day + self._run_after
        if next_run <= now:
            next_run += day
        return max(next_run - now, 1.0)

    # -- Datos -----------------------------------------------------------------

    async def _fetch_from_exchange(self, symbol: str, limit: int) -> list[list[float]]:
        from src.core.markets import exchange_symbol

        return await self._exchange.fetch_ohlcv(exchange_symbol(symbol, self._market), "1d", limit=limit)

    async def load_daily(self, now_ms: int | None = None) -> dict[str, pd.DataFrame]:
        """Velas diarias cerradas por simbolo (las que fallan se omiten)."""
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        sem = asyncio.Semaphore(5)
        out: dict[str, pd.DataFrame] = {}

        async def one(symbol: str) -> None:
            async with sem:
                try:
                    rows = await self._fetch_daily(symbol, self._history_days + 1)
                except Exception as exc:
                    logger.warning("Trend: could not load daily candles for %s: %s", symbol, exc)
                    return
            rows = [r for r in rows if r[0] + _DAY_MS <= now_ms]  # solo velas cerradas
            if rows:
                out[symbol] = pd.DataFrame(
                    rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
                ).sort_values("timestamp").reset_index(drop=True)

        await asyncio.gather(*(one(s) for s in self._symbols))
        return out

    # -- Decision --------------------------------------------------------------

    async def evaluate(self, now_ms: int | None = None) -> TrendDecision | None:
        """Una evaluacion completa: datos -> decision -> senales."""
        async with self._lock:
            daily = await self.load_daily(now_ms)
            if not daily:
                logger.warning("Trend: no daily data, skipping evaluation")
                return None
            decision = select_targets(daily, self.rules)
            self.last_decision = decision
            self.last_run_ts = time.time()
            logger.info(
                "Trend daily decision: buy/hold %s | in trend %s | evaluated %d/%d",
                decision.targets or "nothing (all USDC)", decision.in_trend,
                len(decision.evaluated), len(self._symbols),
            )
            targets = set(decision.targets)
            # 1) Salidas primero: liberan lugar y saldo para las entradas.
            for symbol in decision.evaluated:
                if symbol not in targets:
                    await self._publish_signal(SignalEvent(
                        symbol=symbol, direction=SignalDirection.CLOSE,
                        strategy_name=self._name, confidence=1.0,
                        metadata={"reason": "trend_exit" if symbol not in decision.in_trend else "trend_rotation"},
                    ))
            # 2) Entradas, la mas fuerte primero.
            for symbol in decision.targets:
                price = Decimal(str(decision.last_close[symbol]))
                stop = (price * (Decimal(1) - self._stop_pct)).quantize(Decimal("0.00000001"))
                await self._publish_signal(SignalEvent(
                    symbol=symbol, direction=SignalDirection.LONG,
                    strategy_name=self._name, confidence=1.0, stop_loss=stop,
                    metadata={"entry_price": str(price), "momentum": round(decision.momentum[symbol], 4)},
                ))
            return decision

    # -- Eventos de mercado (no se usan: decide con velas diarias por REST) ------

    async def on_tick(self, event: TickEvent) -> None:
        return

    async def on_candle(self, event: CandleEvent) -> None:
        return

    async def on_order_book(self, event: OrderBookEvent) -> None:
        return
