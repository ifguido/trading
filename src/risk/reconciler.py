"""Reconciliador: mantiene el estado del bot alineado con el exchange.

Cada `interval` segundos compara las posiciones que cree tener el bot con las
que informa Binance y corrige las diferencias:

- Posicion en el exchange que el bot no conoce -> la adopta (y la protege).
- Posicion que el bot cree tener pero el exchange no -> se cerro por fuera
  (stop-loss ejecutado, venta manual, liquidacion): la da de baja.
- Cantidades distintas (comisiones, parciales) -> toma la del exchange.
- Saldos por debajo del minimo operable (polvo) -> se ignoran.
- Futuros: toda posicion debe tener un stop-loss en el exchange; si falta, lo pone.
- Equity real del exchange -> portfolio + circuit breaker (drawdown / perdida diaria).

Las altas/bajas se publican como FillEvent (strategy_name="reconcile") para que
portfolio, trailing stop, base de datos y metricas las vean igual que un fill real.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from src.core.event_bus import EventBus
from src.core.events import AlertEvent, FillEvent, Side
from src.core.markets import exchange_symbol, internal_symbol

logger = logging.getLogger(__name__)

_QTY_TOLERANCE = Decimal("0.02")   # 2% de diferencia antes de corregir cantidades
_DEFAULT_MIN_NOTIONAL = Decimal("5")


def _d(value: Any) -> Decimal:
    try:
        return Decimal(str(value)) if value is not None else Decimal(0)
    except Exception:
        return Decimal(0)


@dataclass
class ExchangePosition:
    symbol: str
    side: Side
    qty: Decimal
    entry_price: Decimal
    mark_price: Decimal


class Reconciler:
    """Sincroniza posiciones y equity con el exchange (solo modo live)."""

    def __init__(
        self,
        *,
        event_bus: EventBus,
        executor: Any,
        portfolio: Any,
        trailing: Any,
        risk_manager: Any,
        circuit_breaker: Any,
        market: str,
        symbols: list[str],
        quote: str,
        stop_loss_pct: Decimal,
        data_store: Any = None,
        interval: float = 60.0,
    ) -> None:
        self._bus = event_bus
        self._executor = executor
        self._portfolio = portfolio
        self._trailing = trailing
        self._risk = risk_manager
        self._cb = circuit_breaker
        self._market = market
        self._symbols = list(symbols)
        self._quote = quote
        self._stop_loss_pct = stop_loss_pct
        self._data_store = data_store
        self._interval = interval

        self._task: asyncio.Task | None = None
        self._day = datetime.now(timezone.utc).date()
        self.last_sync: float = 0.0
        self.last_error: str = ""
        self.exchange_equity: Decimal = Decimal(0)

    # -- Ciclo de vida ----------------------------------------------------------

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="reconciler")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._interval)
                await self.reconcile_once()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                self.last_error = str(exc)[:300]
                logger.exception("Reconciliation failed")

    @property
    def snapshot(self) -> dict:
        return {
            "last_sync_age_s": round(time.time() - self.last_sync, 1) if self.last_sync else None,
            "last_error": self.last_error,
            "exchange_equity": float(self.exchange_equity),
        }

    # -- Reconciliacion -----------------------------------------------------------

    async def reconcile_once(self) -> None:
        exchange = self._executor.exchange
        if exchange is None:
            return
        if self._market == "futures":
            positions, equity = await self._futures_state(exchange)
        else:
            positions, equity = await self._spot_state(exchange)

        for symbol in self._symbols:
            await self._reconcile_symbol(symbol, positions.get(symbol))

        if self._market == "futures":
            await self._ensure_stops(positions)

        self.exchange_equity = equity
        if equity > 0:
            self._portfolio.sync_equity(equity)
            self._cb.update_equity(equity)

        today = datetime.now(timezone.utc).date()
        if today != self._day:
            self._day = today
            self._cb.start_new_day(equity if equity > 0 else self._portfolio.get_total_equity())

        self.last_sync = time.time()
        self.last_error = ""

    async def _reconcile_symbol(self, symbol: str, ex_pos: ExchangePosition | None) -> None:
        tr_pos = self._portfolio.get_position(symbol)

        if ex_pos is None and tr_pos is None:
            return

        if ex_pos is not None and tr_pos is None:
            await self._adopt(ex_pos)
            return

        if ex_pos is None and tr_pos is not None:
            await self._drop(symbol, tr_pos, reason="closed outside the bot (stop-loss, manual or dust)")
            return

        assert ex_pos is not None and tr_pos is not None
        if ex_pos.side != tr_pos.side:
            await self._drop(symbol, tr_pos, reason="exchange shows the opposite side")
            await self._adopt(ex_pos)
            return

        diff = abs(ex_pos.qty - tr_pos.qty) / ex_pos.qty if ex_pos.qty > 0 else Decimal(1)
        if diff > _QTY_TOLERANCE:
            entry = ex_pos.entry_price if self._market == "futures" else tr_pos.entry_price
            logger.warning("Reconcile %s: qty bot=%s exchange=%s -> using exchange",
                           symbol, tr_pos.qty, ex_pos.qty)
            self._portfolio.set_position(symbol, tr_pos.side, ex_pos.qty, entry, ex_pos.mark_price)

    async def _adopt(self, pos: ExchangePosition) -> None:
        logger.warning("Reconcile: adopting %s %s qty=%s entry=%s (not tracked by the bot)",
                       pos.symbol, pos.side.value, pos.qty, pos.entry_price)
        await self._bus.publish(FillEvent(
            symbol=pos.symbol, side=pos.side, quantity=pos.qty, price=pos.entry_price,
            exchange_order_id="", client_order_id=f"reconcile-{uuid.uuid4().hex[:8]}",
            strategy_name="reconcile",
        ))
        await self._bus.publish(AlertEvent(
            severity="warning", symbol=pos.symbol, title="Posicion adoptada",
            message=f"{pos.symbol} {'LONG' if pos.side == Side.BUY else 'SHORT'} {pos.qty} @ {pos.entry_price} "
                    "estaba en Binance pero el bot no la tenia registrada.",
        ))

    async def _drop(self, symbol: str, tr_pos: Any, reason: str) -> None:
        price = self._last_price(symbol) or tr_pos.current_price or tr_pos.entry_price
        logger.warning("Reconcile: %s %s qty=%s %s -> removing (price~%s)",
                       symbol, tr_pos.side.value, tr_pos.qty, reason, price)
        close_side = Side.SELL if tr_pos.side == Side.BUY else Side.BUY
        await self._bus.publish(FillEvent(
            symbol=symbol, side=close_side, quantity=tr_pos.qty, price=price,
            exchange_order_id="", client_order_id=f"reconcile-{uuid.uuid4().hex[:8]}",
            strategy_name="reconcile",
        ))
        self._risk.clear_pending(symbol)
        self._trailing.untrack(symbol)
        if self._market == "futures":
            await self._executor.cancel_protective_stops(symbol)
        await self._bus.publish(AlertEvent(
            severity="warning", symbol=symbol, title="Posicion cerrada por fuera",
            message=f"{symbol}: {reason}. Precio aprox {price}.",
        ))

    async def _ensure_stops(self, positions: dict[str, ExchangePosition]) -> None:
        """Futuros: cada posicion abierta tiene que tener stop-loss en el exchange."""
        for symbol, pos in positions.items():
            if symbol in self._risk.pending_closes:
                continue
            pct = self._stop_loss_pct
            if pos.side == Side.BUY:
                stop = pos.entry_price * (Decimal(1) - pct)
                breached = pos.mark_price > 0 and pos.mark_price <= stop
            else:
                stop = pos.entry_price * (Decimal(1) + pct)
                breached = pos.mark_price > 0 and pos.mark_price >= stop
            try:
                if breached:
                    if await self._executor.has_protective_stop(symbol, pos.side):
                        continue
                    logger.critical("%s is past its stop (%s) with no stop order — closing", symbol, stop)
                    await self._risk.request_close(symbol, reason="stop_guard")
                    continue
                ok = await self._executor.ensure_protective_stop(symbol, pos.side, pos.qty, stop)
                if not ok:
                    logger.critical("Could not protect %s — closing it", symbol)
                    await self._risk.request_close(symbol, reason="stop_guard")
            except Exception as exc:
                logger.error("Stop check failed for %s: %s", symbol, exc)

    # -- Lectura del exchange -------------------------------------------------------

    async def _futures_state(self, exchange: Any) -> tuple[dict[str, ExchangePosition], Decimal]:
        ex_symbols = [exchange_symbol(s, "futures") for s in self._symbols]
        raw = await exchange.fetch_positions(ex_symbols)
        positions: dict[str, ExchangePosition] = {}
        for p in raw:
            contracts = _d(p.get("contracts"))
            if contracts <= 0:
                continue
            symbol = internal_symbol(p.get("symbol") or "")
            if symbol not in self._symbols:
                continue
            contract_size = _d(p.get("contractSize")) or Decimal(1)
            side = Side.BUY if p.get("side") == "long" else Side.SELL
            positions[symbol] = ExchangePosition(
                symbol=symbol, side=side, qty=contracts * contract_size,
                entry_price=_d(p.get("entryPrice")), mark_price=_d(p.get("markPrice")),
            )
        balance = await exchange.fetch_balance()
        equity = _d((balance.get(self._quote) or {}).get("total"))
        return positions, equity

    async def _spot_state(self, exchange: Any) -> tuple[dict[str, ExchangePosition], Decimal]:
        balance = await exchange.fetch_balance()
        equity = _d((balance.get(self._quote) or {}).get("total"))
        positions: dict[str, ExchangePosition] = {}
        for symbol in self._symbols:
            base = symbol.split("/")[0]
            total = _d((balance.get(base) or {}).get("total"))
            if total <= 0:
                continue
            price = self._last_price(symbol)
            if price <= 0:
                try:
                    ticker = await exchange.fetch_ticker(symbol)
                    price = _d(ticker.get("last"))
                except Exception:
                    continue
            value = total * price
            equity += value
            if value < self._min_notional(exchange, symbol):
                continue  # polvo: no es una posicion operable
            tracked = self._portfolio.get_position(symbol)
            entry = tracked.entry_price if tracked is not None else price
            positions[symbol] = ExchangePosition(
                symbol=symbol, side=Side.BUY, qty=total, entry_price=entry, mark_price=price,
            )
        return positions, equity

    def _min_notional(self, exchange: Any, symbol: str) -> Decimal:
        try:
            market = exchange.market(exchange_symbol(symbol, self._market))
            cost_min = _d(((market.get("limits") or {}).get("cost") or {}).get("min"))
            return max(cost_min, Decimal(1)) if cost_min > 0 else _DEFAULT_MIN_NOTIONAL
        except Exception:
            return _DEFAULT_MIN_NOTIONAL

    def _last_price(self, symbol: str) -> Decimal:
        if self._data_store is None:
            return Decimal(0)
        tick = self._data_store.get_latest_tick(symbol)
        if tick is None or tick.last <= 0:
            return Decimal(0)
        return tick.last
