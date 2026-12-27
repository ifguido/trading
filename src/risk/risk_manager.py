"""Puerta central de riesgo.

Se suscribe a SignalEvents. Para cada senal:
1. Valida contra las reglas de riesgo.
2. Si se aprueba, dimensiona la orden y publica un OrderEvent.
3. Si se rechaza, lo registra en el log y descarta la senal.

Ademas garantiza que los cierres se completen: un cierre pedido queda
"pendiente" y se reintenta con espera creciente hasta que el portfolio confirme
que la posicion ya no existe. Antes, si la venta fallaba una vez, el bot se
olvidaba y la posicion quedaba abierta sin proteccion.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from decimal import Decimal

from src.core.config_loader import RiskConfig
from src.core.event_bus import EventBus
from src.core.events import (
    FillEvent,
    OrderEvent,
    OrderFailedEvent,
    OrderType,
    Side,
    SignalDirection,
    SignalEvent,
)

from .circuit_breaker import CircuitBreaker
from .portfolio_tracker import PortfolioTracker
from .position_sizer import PositionSizer

logger = logging.getLogger(__name__)

# Espera entre reintentos de cierre (segundos): 15, 30, 60, 120, 120, ...
_CLOSE_RETRY_DELAYS = (15, 30, 60, 120)
_RETRY_LOOP_INTERVAL = 5.0
# Una entrada enviada y todavia sin fill/fallo cuenta como posicion durante este tiempo
_INFLIGHT_TTL = 60.0


@dataclass
class PendingClose:
    """Cierre pedido que todavia no se confirmo."""
    symbol: str
    reason: str
    attempts: int = 0
    first_requested: float = field(default_factory=time.time)
    next_try: float = 0.0
    last_error: str = ""


class RiskManager:
    """Evalua cada senal contra las reglas de riesgo antes de convertirla en orden.

    Parametros
    ----------
    event_bus : EventBus
    config : RiskConfig
    portfolio : PortfolioTracker
    sizer : PositionSizer
    circuit_breaker : CircuitBreaker
    allow_short : bool
        Si True (futuros), las senales SHORT abren posiciones cortas. Si False
        (spot), una senal SHORT solo cierra un long existente.
    leverage : int
        Apalancamiento (futuros). Escala el tope de nocional por posicion.
    tradeable : set[str] | None
        Simbolos operables. None = todos.
    """

    def __init__(
        self,
        event_bus: EventBus,
        config: RiskConfig,
        portfolio: PortfolioTracker,
        sizer: PositionSizer,
        circuit_breaker: CircuitBreaker,
        *,
        allow_short: bool = False,
        leverage: int = 1,
        tradeable: set[str] | None = None,
    ) -> None:
        self._bus = event_bus
        self._cfg = config
        self._portfolio = portfolio
        self._sizer = sizer
        self._cb = circuit_breaker
        self._allow_short = allow_short
        self._leverage = max(int(leverage), 1)
        self.tradeable = tradeable

        self._pending: dict[str, PendingClose] = {}
        self._retry_task: asyncio.Task | None = None
        # Entradas enviadas al exchange sin confirmar: symbol -> (nocional, timestamp)
        self._inflight: dict[str, tuple[Decimal, float]] = {}

        self._bus.subscribe(SignalEvent, self._on_signal, name="RiskManager.signal")
        self._bus.subscribe(OrderFailedEvent, self._on_order_failed, name="RiskManager.order_failed")
        self._bus.subscribe(FillEvent, self._on_fill, name="RiskManager.fill")

    # -- Ciclo de vida (loop de reintentos) -----------------------------------

    async def start(self) -> None:
        if self._retry_task is None:
            self._retry_task = asyncio.create_task(self._retry_loop(), name="risk-close-retry")

    async def stop(self) -> None:
        if self._retry_task is not None:
            self._retry_task.cancel()
            try:
                await self._retry_task
            except asyncio.CancelledError:
                pass
            self._retry_task = None

    @property
    def pending_closes(self) -> dict[str, PendingClose]:
        return dict(self._pending)

    def clear_pending(self, symbol: str) -> None:
        """La posicion ya no existe (lo informa el reconciliador)."""
        self._pending.pop(symbol, None)

    # -- Manejador de senales -------------------------------------------------

    async def _on_signal(self, event: SignalEvent) -> None:
        symbol = event.symbol
        direction = event.direction

        if direction == SignalDirection.HOLD:
            return

        if direction == SignalDirection.CLOSE:
            await self.request_close(symbol, reason=event.strategy_name or "close")
            return

        want_side = Side.BUY if direction == SignalDirection.LONG else Side.SELL
        position = self._portfolio.get_position(symbol)

        if direction == SignalDirection.SHORT and not self._allow_short:
            # Spot: bajista = salir del long si hay uno. No se puede shortear.
            if position is not None and position.side == Side.BUY:
                await self.request_close(symbol, reason=event.strategy_name or "bearish")
            else:
                logger.info("Signal SHORT for %s ignored: shorts disabled (spot)", symbol)
            return

        if self.tradeable is not None and symbol not in self.tradeable:
            logger.warning("Signal REJECTED for %s: symbol not tradeable", symbol)
            return

        if position is not None and position.side == want_side:
            logger.info("Signal %s for %s ignored: already in that position", direction.value, symbol)
            return

        if symbol in self._pending:
            logger.warning("Signal REJECTED for %s: a close is still pending", symbol)
            return

        if symbol in self._active_inflight():
            logger.info("Signal for %s ignored: an entry order is already in flight", symbol)
            return

        # Posicion en la direccion contraria: dar vuelta (flip) o mantener.
        if position is not None and position.side != want_side and not self._cfg.flip_on_opposite:
            logger.info("Signal %s for %s ignored: %s position open, exits via stop/trailing",
                        direction.value, symbol, position.side.value)
            return
        if position is not None and position.side != want_side:
            logger.info("Flipping %s: closing %s before opening %s",
                        symbol, position.side.value, want_side.value)
            await self.request_close(symbol, reason=f"flip:{event.strategy_name}")
            if self._portfolio.has_position(symbol):
                logger.warning("Flip of %s aborted: close not confirmed (will retry close)", symbol)
                return

        rejection = self._validate(event, want_side)
        if rejection is not None:
            logger.warning("Signal REJECTED for %s (%s): %s", symbol, direction.value, rejection)
            return

        equity = self._portfolio.get_total_equity()
        entry_price = self._estimate_entry_price(event)
        stop_distance = self._stop_distance(event, entry_price)
        if stop_distance <= Decimal(0):
            logger.warning("Signal REJECTED for %s: could not compute valid stop distance", symbol)
            return

        risk_per_trade = self._cfg.risk_per_trade_pct or self._cfg.max_daily_loss_pct
        qty = self._sizer.calculate(
            equity=equity,
            risk_per_trade=risk_per_trade,
            entry_price=entry_price,
            stop_distance=stop_distance,
            symbol=symbol,
            leverage=self._leverage,
        )
        if qty <= Decimal(0):
            logger.warning("Signal REJECTED for %s: calculated qty is zero", symbol)
            return

        order = OrderEvent(
            symbol=symbol,
            side=want_side,
            order_type=OrderType.MARKET,
            quantity=qty,
            stop_loss=event.stop_loss,
            take_profit=event.take_profit,
            strategy_name=event.strategy_name,
        )
        logger.info(
            "Signal APPROVED for %s: side=%s qty=%s notional~%s stop=%s",
            symbol, want_side.value, qty, (qty * entry_price).quantize(Decimal("0.01")),
            event.stop_loss,
        )
        # Reservar el lugar antes de publicar: el exchange tarda y llegan otras senales
        self._inflight[symbol] = (qty * entry_price, time.time())
        await self._bus.publish(order)

    # -- Cierres garantizados -------------------------------------------------

    async def request_close(self, symbol: str, reason: str) -> None:
        """Pide cerrar la posicion y la marca como pendiente hasta confirmarse."""
        position = self._portfolio.get_position(symbol)
        if position is None or position.qty <= 0:
            self._pending.pop(symbol, None)
            logger.debug("CLOSE for %s but no open position", symbol)
            return

        pending = self._pending.get(symbol)
        if pending is None:
            pending = PendingClose(symbol=symbol, reason=reason)
            self._pending[symbol] = pending
        pending.attempts += 1
        delay = _CLOSE_RETRY_DELAYS[min(pending.attempts - 1, len(_CLOSE_RETRY_DELAYS) - 1)]
        pending.next_try = time.time() + delay

        close_side = Side.SELL if position.side == Side.BUY else Side.BUY
        logger.info("CLOSE order for %s (%s, attempt %d): side=%s qty=%s",
                    symbol, reason, pending.attempts, close_side.value, position.qty)
        await self._bus.publish(OrderEvent(
            symbol=symbol,
            side=close_side,
            order_type=OrderType.MARKET,
            quantity=position.qty,
            strategy_name=reason,
            reduce_only=True,
        ))
        if not self._portfolio.has_position(symbol):
            self._pending.pop(symbol, None)

    def _active_inflight(self) -> dict[str, tuple[Decimal, float]]:
        """Entradas en camino que todavia no vencieron (las vencidas se descartan)."""
        now = time.time()
        for symbol, (_, ts) in list(self._inflight.items()):
            if now - ts > _INFLIGHT_TTL:
                self._inflight.pop(symbol, None)
        return self._inflight

    async def _on_fill(self, event: FillEvent) -> None:
        self._inflight.pop(event.symbol, None)

    async def _on_order_failed(self, event: OrderFailedEvent) -> None:
        if not event.reduce_only:
            self._inflight.pop(event.symbol, None)
        pending = self._pending.get(event.symbol)
        if event.reduce_only and pending is not None:
            pending.last_error = event.reason
            logger.error(
                "Close of %s failed (attempt %d): %s — retrying in %ds",
                event.symbol, pending.attempts, event.reason,
                max(int(pending.next_try - time.time()), 0),
            )

    async def retry_due_closes(self) -> None:
        """Reintenta los cierres pendientes cuyo tiempo de espera ya paso."""
        now = time.time()
        for symbol, pending in list(self._pending.items()):
            if not self._portfolio.has_position(symbol):
                self._pending.pop(symbol, None)
                continue
            if now >= pending.next_try:
                await self.request_close(symbol, reason=pending.reason)

    async def _retry_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(_RETRY_LOOP_INTERVAL)
                await self.retry_due_closes()
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("Error in close retry loop")

    # -- Validacion -----------------------------------------------------------

    def _validate(self, event: SignalEvent, side: Side) -> str | None:
        if self._cb.is_tripped:
            return f"circuit breaker is tripped ({self._cb.trip_reason})"

        if self._cfg.mandatory_stop_loss and event.stop_loss is None:
            return "stop-loss is mandatory but not provided"

        if event.stop_loss is not None and "entry_price" in event.metadata:
            entry = Decimal(str(event.metadata["entry_price"]))
            if side == Side.BUY and event.stop_loss >= entry:
                return "stop-loss must be below entry for a long"
            if side == Side.SELL and event.stop_loss <= entry:
                return "stop-loss must be above entry for a short"

        inflight = {
            s: v for s, v in self._active_inflight().items()
            if s != event.symbol and not self._portfolio.has_position(s)
        }
        occupied = self._portfolio.open_position_count + len(inflight)
        if (
            not self._portfolio.has_position(event.symbol)
            and occupied >= self._cfg.max_concurrent_positions
        ):
            return (
                f"max concurrent positions reached "
                f"({occupied}/{self._cfg.max_concurrent_positions}, {len(inflight)} in flight)"
            )

        equity = self._portfolio.get_total_equity()
        if equity > Decimal(0):
            exposure = self._portfolio.get_total_exposure() + sum(
                (n for n, _ in inflight.values()), Decimal(0)
            )
            exposure_ratio = exposure / equity
            if exposure_ratio >= self._cfg.max_total_exposure_pct:
                return (
                    f"total exposure {exposure_ratio:.2%} exceeds limit "
                    f"{self._cfg.max_total_exposure_pct:.2%}"
                )
        elif equity <= Decimal(0):
            return "equity is zero"

        return None

    # -- Auxiliares -----------------------------------------------------------

    @staticmethod
    def _estimate_entry_price(event: SignalEvent) -> Decimal:
        if "entry_price" in event.metadata:
            return Decimal(str(event.metadata["entry_price"]))
        if event.stop_loss is not None:
            return event.stop_loss
        return Decimal(0)

    @staticmethod
    def _stop_distance(event: SignalEvent, entry_price: Decimal) -> Decimal:
        if event.stop_loss is None or entry_price <= Decimal(0):
            return Decimal(0)
        return abs(entry_price - event.stop_loss)
