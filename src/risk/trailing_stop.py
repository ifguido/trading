"""Trailing stop manager.

Sigue el precio de cada posicion abierta: sube el stop para los longs (baja
para los shorts) a medida que el precio se mueve a favor. Cuando el precio
retrocede el porcentaje configurado desde el pico, emite una senal CLOSE.

Importante: la posicion NO se deja de vigilar al emitir el CLOSE. Solo se
deja de seguir cuando el portfolio confirma que la posicion se cerro (lo
decide el engine al procesar fills / el reconciliador). Antes, si la venta
fallaba, el bot se olvidaba de la posicion y quedaba sin proteccion.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal

from src.core.event_bus import EventBus
from src.core.events import SignalDirection, SignalEvent, TickEvent

logger = logging.getLogger(__name__)


@dataclass
class TrailingState:
    """Pico de precio y nivel de trailing stop de una posicion."""
    symbol: str
    side: str  # "buy" (long) o "sell" (short)
    entry_price: Decimal
    peak_price: Decimal  # mejor precio desde la entrada (max para longs, min para shorts)
    trailing_stop: Decimal  # nivel de stop actual
    trailing_pct: Decimal  # distancia como fraccion (0.03 = 3%)
    closing: bool = False  # ya se pidio el cierre; esperando confirmacion


class TrailingStopManager:
    """Gestiona los trailing stops de todas las posiciones abiertas."""

    def __init__(
        self,
        event_bus: EventBus,
        trailing_pct: Decimal = Decimal("0.03"),
        pair_overrides: dict[str, Decimal] | None = None,
    ) -> None:
        self._bus = event_bus
        self._trailing_pct = trailing_pct
        self._pair_overrides = pair_overrides or {}
        self._positions: dict[str, TrailingState] = {}

        self._bus.subscribe(TickEvent, self._on_tick, name="TrailingStop.tick")

    def track(self, symbol: str, side: str, entry_price: Decimal) -> None:
        """Empieza a seguir una posicion. Si ya se sigue en el mismo lado, no la reinicia."""
        side = side.lower()  # normalizar: "BUY"/"SELL" -> "buy"/"sell"
        existing = self._positions.get(symbol)
        if existing is not None and existing.side == side:
            return
        pct = self._pair_overrides.get(symbol, self._trailing_pct)
        if pct <= 0:
            return  # trailing_pct 0 = trailing apagado (la estrategia maneja las salidas)
        if side == "buy":
            stop = entry_price * (Decimal(1) - pct)
        else:
            stop = entry_price * (Decimal(1) + pct)

        self._positions[symbol] = TrailingState(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            peak_price=entry_price,
            trailing_stop=stop,
            trailing_pct=pct,
        )
        logger.info(
            "Trailing stop started for %s (%s): entry=%s stop=%s (%.1f%%)",
            symbol, "long" if side == "buy" else "short", entry_price, stop, float(pct * 100),
        )

    def untrack(self, symbol: str) -> None:
        """Deja de seguir una posicion (ya cerrada)."""
        if self._positions.pop(symbol, None) is not None:
            logger.info("Trailing stop removed for %s", symbol)

    def is_tracking(self, symbol: str) -> bool:
        return symbol in self._positions

    @property
    def states(self) -> dict[str, TrailingState]:
        return dict(self._positions)

    async def _on_tick(self, event: TickEvent) -> None:
        """Actualiza el trailing stop en cada tick."""
        state = self._positions.get(event.symbol)
        if state is None or state.closing:
            return

        price = event.last
        if price <= 0:
            return

        if state.side == "buy":
            # Long: el stop sube con el precio
            if price > state.peak_price:
                state.peak_price = price
                state.trailing_stop = price * (Decimal(1) - state.trailing_pct)
            hit = price <= state.trailing_stop
        else:
            # Short: el stop baja con el precio
            if price < state.peak_price:
                state.peak_price = price
                state.trailing_stop = price * (Decimal(1) + state.trailing_pct)
            hit = price >= state.trailing_stop

        if hit:
            logger.info(
                "TRAILING STOP HIT %s (%s): price=%s stop=%s peak=%s",
                state.symbol, "long" if state.side == "buy" else "short",
                price, state.trailing_stop, state.peak_price,
            )
            await self._close_position(state)

    async def _close_position(self, state: TrailingState) -> None:
        """Emite el CLOSE. El reintento si falla lo maneja el RiskManager."""
        state.closing = True
        await self._bus.publish(SignalEvent(
            symbol=state.symbol,
            direction=SignalDirection.CLOSE,
            strategy_name="trailing_stop",
            confidence=1.0,
        ))
