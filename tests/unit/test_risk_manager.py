"""Unit tests for RiskManager.

Covers:
1. HOLD signal is ignored (no OrderEvent published)
2. LONG signal with stop_loss produces OrderEvent
3. Signal rejected when circuit breaker is tripped
4. Signal rejected when stop_loss missing (mandatory_stop_loss=True)
5. Signal rejected when max concurrent positions reached
6. Signal rejected when total exposure exceeds limit
7. CLOSE signal produces closing order for existing position
8. CLOSE signal ignored when no open position
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest
import pytest_asyncio

from src.core.config_loader import RiskConfig
from src.core.event_bus import EventBus
from src.core.events import (
    OrderEvent,
    OrderType,
    Side,
    SignalDirection,
    SignalEvent,
)
from src.risk.circuit_breaker import CircuitBreaker
from src.risk.portfolio_tracker import PortfolioTracker, Position
from src.risk.position_sizer import PositionSizer, SizingMode
from src.risk.risk_manager import RiskManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class OrderCapture:
    """Subscribe to OrderEvent and collect all published orders."""

    def __init__(self) -> None:
        self.orders: list[OrderEvent] = []

    async def handler(self, event: OrderEvent) -> None:
        self.orders.append(event)


def _make_signal(
    symbol: str = "BTC/USDT",
    direction: SignalDirection = SignalDirection.LONG,
    stop_loss: Decimal | None = Decimal("29000"),
    take_profit: Decimal | None = Decimal("32000"),
    entry_price: Decimal | None = Decimal("30000"),
    strategy_name: str = "test_strategy",
    confidence: float = 0.8,
) -> SignalEvent:
    """Build a SignalEvent with sensible defaults."""
    metadata: dict = {}
    if entry_price is not None:
        metadata["entry_price"] = str(entry_price)
    return SignalEvent(
        symbol=symbol,
        direction=direction,
        strategy_name=strategy_name,
        confidence=confidence,
        stop_loss=stop_loss,
        take_profit=take_profit,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def bus() -> EventBus:
    return EventBus()


@pytest_asyncio.fixture
async def risk_config() -> RiskConfig:
    return RiskConfig(
        max_position_pct=Decimal("0.10"),
        max_total_exposure_pct=Decimal("0.50"),
        max_concurrent_positions=3,
        max_daily_loss_pct=Decimal("0.02"),
        max_drawdown_pct=Decimal("0.10"),
        mandatory_stop_loss=True,
    )


@pytest_asyncio.fixture
async def portfolio(bus: EventBus) -> PortfolioTracker:
    return PortfolioTracker(bus, initial_equity=Decimal("100000"))


@pytest_asyncio.fixture
async def sizer() -> PositionSizer:
    return PositionSizer(
        mode=SizingMode.FIXED_FRACTION,
        max_position_pct=Decimal("0.10"),
        min_order_size=Decimal("0.00001"),
    )


@pytest_asyncio.fixture
async def circuit_breaker(bus: EventBus, risk_config: RiskConfig) -> CircuitBreaker:
    return CircuitBreaker(bus, risk_config, initial_equity=Decimal("100000"))


@pytest_asyncio.fixture
async def capture(bus: EventBus) -> OrderCapture:
    """Register an OrderEvent listener *before* the RiskManager subscribes."""
    cap = OrderCapture()
    bus.subscribe(OrderEvent, cap.handler, name="test_capture")
    return cap


@pytest_asyncio.fixture
async def risk_manager(
    bus: EventBus,
    risk_config: RiskConfig,
    portfolio: PortfolioTracker,
    sizer: PositionSizer,
    circuit_breaker: CircuitBreaker,
    capture: OrderCapture,  # ensure capture is subscribed first
) -> RiskManager:
    return RiskManager(
        event_bus=bus,
        config=risk_config,
        portfolio=portfolio,
        sizer=sizer,
        circuit_breaker=circuit_breaker,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hold_signal_ignored(
    bus: EventBus,
    risk_manager: RiskManager,
    capture: OrderCapture,
) -> None:
    """A HOLD signal must not produce any OrderEvent."""
    signal = _make_signal(direction=SignalDirection.HOLD)
    await bus.publish(signal)

    assert len(capture.orders) == 0, (
        "Expected no OrderEvent for a HOLD signal"
    )


@pytest.mark.asyncio
async def test_long_signal_produces_order(
    bus: EventBus,
    risk_manager: RiskManager,
    capture: OrderCapture,
) -> None:
    """A valid LONG signal with stop_loss should produce a BUY OrderEvent."""
    signal = _make_signal(
        direction=SignalDirection.LONG,
        stop_loss=Decimal("29000"),
        take_profit=Decimal("32000"),
        entry_price=Decimal("30000"),
    )
    await bus.publish(signal)

    assert len(capture.orders) == 1, (
        f"Expected exactly 1 OrderEvent, got {len(capture.orders)}"
    )

    order = capture.orders[0]
    assert order.symbol == "BTC/USDT"
    assert order.side == Side.BUY
    assert order.order_type == OrderType.MARKET
    assert order.quantity > Decimal(0)
    assert order.stop_loss == Decimal("29000")
    assert order.take_profit == Decimal("32000")
    assert order.strategy_name == "test_strategy"


@pytest.mark.asyncio
async def test_short_signal_spot_without_position_is_ignored(
    bus: EventBus,
    risk_manager: RiskManager,
    capture: OrderCapture,
) -> None:
    """Spot (shorts deshabilitados): un SHORT sin posicion no genera ordenes."""
    signal = _make_signal(
        direction=SignalDirection.SHORT,
        stop_loss=Decimal("31000"),
        take_profit=Decimal("28000"),
        entry_price=Decimal("30000"),
    )
    await bus.publish(signal)
    assert capture.orders == []


@pytest.mark.asyncio
async def test_short_signal_spot_closes_existing_long(
    bus: EventBus,
    risk_manager: RiskManager,
    portfolio: PortfolioTracker,
    capture: OrderCapture,
) -> None:
    """Spot: un SHORT con un long abierto cierra el long (reduce_only SELL)."""
    portfolio.add_position("BTC/USDT", Side.BUY, Decimal("0.5"), Decimal("30000"))
    await bus.publish(_make_signal(direction=SignalDirection.SHORT, stop_loss=Decimal("31000")))
    assert len(capture.orders) == 1
    assert capture.orders[0].side == Side.SELL
    assert capture.orders[0].reduce_only is True
    assert capture.orders[0].quantity == Decimal("0.5")


@pytest.mark.asyncio
async def test_signal_rejected_circuit_breaker_tripped(
    bus: EventBus,
    risk_manager: RiskManager,
    circuit_breaker: CircuitBreaker,
    capture: OrderCapture,
) -> None:
    """When the circuit breaker is tripped, all new entry signals must be blocked."""
    # Trip the circuit breaker by recording a huge realized loss
    circuit_breaker.record_realized_pnl(Decimal("-50000"))  # 50% loss > 3% limit

    signal = _make_signal(direction=SignalDirection.LONG)
    await bus.publish(signal)

    assert len(capture.orders) == 0, (
        "Expected no OrderEvent when circuit breaker is tripped"
    )


@pytest.mark.asyncio
async def test_signal_rejected_missing_stop_loss(
    bus: EventBus,
    risk_manager: RiskManager,
    capture: OrderCapture,
) -> None:
    """With mandatory_stop_loss=True, a signal without stop_loss must be rejected."""
    signal = _make_signal(
        direction=SignalDirection.LONG,
        stop_loss=None,
        entry_price=Decimal("30000"),
    )
    await bus.publish(signal)

    assert len(capture.orders) == 0, (
        "Expected no OrderEvent when stop_loss is missing and mandatory"
    )


@pytest.mark.asyncio
async def test_signal_rejected_max_concurrent_positions(
    bus: EventBus,
    risk_manager: RiskManager,
    portfolio: PortfolioTracker,
    capture: OrderCapture,
) -> None:
    """Signal must be rejected when open_position_count >= max_concurrent_positions (3)."""
    # Fill up 3 positions (the configured max)
    portfolio.add_position("ETH/USDT", Side.BUY, Decimal("10"), Decimal("2000"))
    portfolio.add_position("SOL/USDT", Side.BUY, Decimal("100"), Decimal("100"))
    portfolio.add_position("DOGE/USDT", Side.BUY, Decimal("50000"), Decimal("0.10"))

    assert portfolio.open_position_count == 3

    # Try to open a 4th position on a new symbol
    signal = _make_signal(
        symbol="BTC/USDT",
        direction=SignalDirection.LONG,
    )
    await bus.publish(signal)

    assert len(capture.orders) == 0, (
        "Expected no OrderEvent when max concurrent positions reached"
    )


@pytest.mark.asyncio
async def test_same_direction_signal_for_held_symbol_is_ignored(
    bus: EventBus,
    risk_manager: RiskManager,
    portfolio: PortfolioTracker,
    capture: OrderCapture,
) -> None:
    """Una senal en la misma direccion de una posicion abierta no agranda la posicion."""
    portfolio.add_position("BTC/USDT", Side.BUY, Decimal("0.1"), Decimal("30000"))
    await bus.publish(_make_signal(symbol="BTC/USDT", direction=SignalDirection.LONG))
    assert capture.orders == []


@pytest.mark.asyncio
async def test_signal_rejected_total_exposure_exceeded(
    bus: EventBus,
    risk_manager: RiskManager,
    portfolio: PortfolioTracker,
    capture: OrderCapture,
) -> None:
    """Signal must be rejected when total exposure / equity >= max_total_exposure_pct (50%)."""
    # Create a position with huge exposure relative to the 100k equity
    # 10 BTC at 30000 = 300000 exposure, which is 300% of 100k equity
    portfolio.add_position("ETH/USDT", Side.BUY, Decimal("100"), Decimal("2000"))
    portfolio.update_prices("ETH/USDT", Decimal("2000"))
    # Exposure = 100 * 2000 = 200,000. Equity = 100,000. Ratio = 200%.

    signal = _make_signal(
        symbol="BTC/USDT",
        direction=SignalDirection.LONG,
    )
    await bus.publish(signal)

    assert len(capture.orders) == 0, (
        "Expected no OrderEvent when total exposure exceeds limit"
    )


@pytest.mark.asyncio
async def test_close_signal_produces_closing_order(
    bus: EventBus,
    risk_manager: RiskManager,
    portfolio: PortfolioTracker,
    capture: OrderCapture,
) -> None:
    """A CLOSE signal for an open BUY position should produce a SELL order with matching qty."""
    position_qty = Decimal("2.5")
    portfolio.add_position("BTC/USDT", Side.BUY, position_qty, Decimal("30000"))

    signal = _make_signal(
        symbol="BTC/USDT",
        direction=SignalDirection.CLOSE,
    )
    await bus.publish(signal)

    assert len(capture.orders) == 1, (
        f"Expected 1 closing OrderEvent, got {len(capture.orders)}"
    )

    order = capture.orders[0]
    assert order.symbol == "BTC/USDT"
    assert order.side == Side.SELL, "Close of BUY position should be SELL"
    assert order.quantity == position_qty
    assert order.order_type == OrderType.MARKET


@pytest.mark.asyncio
async def test_close_signal_for_short_produces_buy(
    bus: EventBus,
    risk_manager: RiskManager,
    portfolio: PortfolioTracker,
    capture: OrderCapture,
) -> None:
    """A CLOSE signal for an open SELL (short) position should produce a BUY order."""
    position_qty = Decimal("5")
    portfolio.add_position("BTC/USDT", Side.SELL, position_qty, Decimal("30000"))

    signal = _make_signal(
        symbol="BTC/USDT",
        direction=SignalDirection.CLOSE,
    )
    await bus.publish(signal)

    assert len(capture.orders) == 1
    order = capture.orders[0]
    assert order.side == Side.BUY, "Close of SELL position should be BUY"
    assert order.quantity == position_qty


@pytest.mark.asyncio
async def test_close_signal_ignored_when_no_position(
    bus: EventBus,
    risk_manager: RiskManager,
    capture: OrderCapture,
) -> None:
    """A CLOSE signal when there is no open position should be silently dropped."""
    signal = _make_signal(
        symbol="BTC/USDT",
        direction=SignalDirection.CLOSE,
    )
    await bus.publish(signal)

    assert len(capture.orders) == 0, (
        "Expected no OrderEvent for CLOSE signal with no open position"
    )


# ---------------------------------------------------------------------------
# Futuros: shorts, flips y cierres garantizados
# ---------------------------------------------------------------------------


class AutoFill:
    """Ejecutor falso: convierte cada OrderEvent en un FillEvent al precio dado."""

    def __init__(self, bus: EventBus, price: Decimal, fail_closes: bool = False) -> None:
        self.bus = bus
        self.price = price
        self.fail_closes = fail_closes
        bus.subscribe(OrderEvent, self.handler, name="autofill")

    async def handler(self, event: OrderEvent) -> None:
        from src.core.events import FillEvent, OrderFailedEvent

        if event.reduce_only and self.fail_closes:
            await self.bus.publish(OrderFailedEvent(
                symbol=event.symbol, side=event.side, quantity=event.quantity,
                reduce_only=True, reason="insufficient balance", client_order_id=event.client_order_id,
            ))
            return
        await self.bus.publish(FillEvent(
            symbol=event.symbol, side=event.side, quantity=event.quantity, price=self.price,
            client_order_id=event.client_order_id, strategy_name=event.strategy_name,
        ))


@pytest_asyncio.fixture
async def futures_rm(
    bus: EventBus,
    risk_config: RiskConfig,
    portfolio: PortfolioTracker,
    sizer: PositionSizer,
    circuit_breaker: CircuitBreaker,
    capture: OrderCapture,
) -> RiskManager:
    return RiskManager(
        event_bus=bus, config=risk_config, portfolio=portfolio, sizer=sizer,
        circuit_breaker=circuit_breaker, allow_short=True, leverage=3,
    )


@pytest.mark.asyncio
async def test_futures_short_signal_produces_sell_order(
    bus: EventBus, futures_rm: RiskManager, capture: OrderCapture,
) -> None:
    signal = _make_signal(direction=SignalDirection.SHORT, stop_loss=Decimal("31000"),
                          entry_price=Decimal("30000"))
    await bus.publish(signal)
    assert len(capture.orders) == 1
    order = capture.orders[0]
    assert order.side == Side.SELL
    assert order.reduce_only is False
    assert order.stop_loss == Decimal("31000")


@pytest.mark.asyncio
async def test_futures_short_rejected_when_stop_below_entry(
    bus: EventBus, futures_rm: RiskManager, capture: OrderCapture,
) -> None:
    signal = _make_signal(direction=SignalDirection.SHORT, stop_loss=Decimal("29000"),
                          entry_price=Decimal("30000"))
    await bus.publish(signal)
    assert capture.orders == []


@pytest.mark.asyncio
async def test_futures_leverage_scales_position_cap(
    bus: EventBus, futures_rm: RiskManager, capture: OrderCapture,
) -> None:
    """Con 3x el tope de nocional es margen (10%) x 3 = 30% del equity."""
    signal = _make_signal(direction=SignalDirection.LONG, stop_loss=Decimal("29999"),
                          entry_price=Decimal("30000"))
    await bus.publish(signal)
    order = capture.orders[0]
    notional = order.quantity * Decimal("30000")
    assert Decimal("29000") <= notional <= Decimal("30000")


@pytest.mark.asyncio
async def test_futures_flip_closes_long_then_opens_short(
    bus: EventBus, futures_rm: RiskManager, portfolio: PortfolioTracker, capture: OrderCapture,
) -> None:
    AutoFill(bus, Decimal("30000"))
    portfolio.add_position("BTC/USDT", Side.BUY, Decimal("0.2"), Decimal("29000"))
    await bus.publish(_make_signal(direction=SignalDirection.SHORT, stop_loss=Decimal("31000"),
                                   entry_price=Decimal("30000")))
    assert len(capture.orders) == 2
    close, open_ = capture.orders
    assert close.reduce_only is True and close.side == Side.SELL and close.quantity == Decimal("0.2")
    assert open_.reduce_only is False and open_.side == Side.SELL
    position = portfolio.get_position("BTC/USDT")
    assert position is not None and position.side == Side.SELL


@pytest.mark.asyncio
async def test_failed_close_is_retried_until_position_is_gone(
    bus: EventBus, futures_rm: RiskManager, portfolio: PortfolioTracker, capture: OrderCapture,
) -> None:
    filler = AutoFill(bus, Decimal("30000"), fail_closes=True)
    portfolio.add_position("BTC/USDT", Side.BUY, Decimal("0.2"), Decimal("29000"))

    await bus.publish(SignalEvent(symbol="BTC/USDT", direction=SignalDirection.CLOSE,
                                  strategy_name="trailing_stop"))
    assert "BTC/USDT" in futures_rm.pending_closes
    assert futures_rm.pending_closes["BTC/USDT"].last_error == "insufficient balance"

    # Todavia no vencio la espera: no reintenta
    await futures_rm.retry_due_closes()
    assert len(capture.orders) == 1

    # Vence la espera y ahora el exchange acepta: se cierra y se limpia
    futures_rm.pending_closes["BTC/USDT"].next_try = 0
    filler.fail_closes = False
    await futures_rm.retry_due_closes()
    assert len(capture.orders) == 2
    assert not portfolio.has_position("BTC/USDT")
    assert "BTC/USDT" not in futures_rm.pending_closes


@pytest.mark.asyncio
async def test_new_entry_rejected_while_close_pending(
    bus: EventBus, futures_rm: RiskManager, portfolio: PortfolioTracker, capture: OrderCapture,
) -> None:
    AutoFill(bus, Decimal("30000"), fail_closes=True)
    portfolio.add_position("BTC/USDT", Side.BUY, Decimal("0.2"), Decimal("29000"))
    await bus.publish(_make_signal(direction=SignalDirection.SHORT, stop_loss=Decimal("31000"),
                                   entry_price=Decimal("30000")))
    # Intento de flip: el cierre falla -> no abre el short
    assert len(capture.orders) == 1
    assert capture.orders[0].reduce_only is True
    assert portfolio.get_position("BTC/USDT").side == Side.BUY


@pytest_asyncio.fixture
async def roomy_rm(
    bus: EventBus, portfolio: PortfolioTracker, sizer: PositionSizer,
    circuit_breaker: CircuitBreaker, capture: OrderCapture,
) -> RiskManager:
    """Futuros con exposicion holgada, para probar solo el maximo de posiciones."""
    cfg = RiskConfig(max_position_pct=Decimal("0.10"), max_total_exposure_pct=Decimal("5"),
                     max_concurrent_positions=3, max_daily_loss_pct=Decimal("0.02"),
                     max_drawdown_pct=Decimal("0.10"), mandatory_stop_loss=True)
    return RiskManager(event_bus=bus, config=cfg, portfolio=portfolio, sizer=sizer,
                       circuit_breaker=circuit_breaker, allow_short=True, leverage=3)


@pytest.mark.asyncio
async def test_inflight_entries_count_toward_max_positions(
    bus: EventBus, roomy_rm: RiskManager, capture: OrderCapture,
) -> None:
    """Sin fills todavia (ordenes en camino), no se aprueban mas de max_concurrent_positions."""
    from src.core.events import OrderFailedEvent

    symbols = ["A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT"]
    for sym in symbols:
        await bus.publish(_make_signal(symbol=sym, direction=SignalDirection.LONG,
                                       stop_loss=Decimal("99"), entry_price=Decimal("100")))
    approved = [o.symbol for o in capture.orders]
    assert approved == symbols[:3]

    # Una entrada falla en el exchange: libera su lugar
    await bus.publish(OrderFailedEvent(symbol="B/USDT", side=Side.BUY, quantity=Decimal("1"),
                                       reduce_only=False, reason="Margin is insufficient."))
    await bus.publish(_make_signal(symbol="D/USDT", direction=SignalDirection.LONG,
                                   stop_loss=Decimal("99"), entry_price=Decimal("100")))
    assert [o.symbol for o in capture.orders][-1] == "D/USDT"
    assert len(capture.orders) == 4


@pytest.mark.asyncio
async def test_duplicate_signal_while_entry_in_flight_is_ignored(
    bus: EventBus, futures_rm: RiskManager, capture: OrderCapture,
) -> None:
    for _ in range(2):
        await bus.publish(_make_signal(symbol="A/USDT", direction=SignalDirection.LONG,
                                       stop_loss=Decimal("99"), entry_price=Decimal("100")))
    assert len(capture.orders) == 1


@pytest.mark.asyncio
async def test_inflight_entry_released_on_fill(
    bus: EventBus, roomy_rm: RiskManager, portfolio: PortfolioTracker, capture: OrderCapture,
) -> None:
    AutoFill(bus, Decimal("100"))
    for sym in ["A/USDT", "B/USDT", "C/USDT"]:
        await bus.publish(_make_signal(symbol=sym, direction=SignalDirection.LONG,
                                       stop_loss=Decimal("99"), entry_price=Decimal("100")))
    assert portfolio.open_position_count == 3
    assert roomy_rm._active_inflight() == {}


@pytest.mark.asyncio
async def test_opposite_signal_ignored_when_flip_disabled(
    bus: EventBus, portfolio: PortfolioTracker, sizer: PositionSizer,
    circuit_breaker: CircuitBreaker, capture: OrderCapture,
) -> None:
    cfg = RiskConfig(max_position_pct=Decimal("0.10"), max_total_exposure_pct=Decimal("5"),
                     max_concurrent_positions=3, mandatory_stop_loss=True, flip_on_opposite=False)
    RiskManager(event_bus=bus, config=cfg, portfolio=portfolio, sizer=sizer,
                circuit_breaker=circuit_breaker, allow_short=True, leverage=3)
    portfolio.add_position("BTC/USDT", Side.BUY, Decimal("0.2"), Decimal("29000"))
    await bus.publish(_make_signal(direction=SignalDirection.SHORT, stop_loss=Decimal("31000"),
                                   entry_price=Decimal("30000")))
    assert capture.orders == []
    assert portfolio.get_position("BTC/USDT").side == Side.BUY
