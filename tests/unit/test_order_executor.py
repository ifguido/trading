"""Tests del OrderExecutor contra un exchange falso que registra cada llamada."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import ccxt
import pytest

from src.core.config_loader import ExchangeConfig
from src.core.event_bus import EventBus
from src.core.events import FillEvent, OrderEvent, OrderFailedEvent, OrderType, Side
from src.execution import order_executor as oe
from src.execution.order_executor import OrderExecutor


class FakeExchange:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self.fail_stop = False
        self.fail_market_close = False
        self.first_status = "closed"
        self.base_fee: dict | None = None
        self.free: dict[str, float] = {}
        self.open_orders: list[dict] = []
        self.markets = {"BTC/USDC:USDC": {}, "BTC/USDC": {}}
        self._n = 0

    def amount_to_precision(self, symbol: str, amount: float) -> str:
        return f"{int(amount * 1000) / 1000:.3f}"

    async def create_order(self, symbol, type_, side, amount, price=None, params=None):
        params = params or {}
        self.calls.append(("create_order", (symbol, type_, side, amount, price), dict(params)))
        self._n += 1
        if "stopLossPrice" in params:
            if self.fail_stop:
                raise ccxt.InvalidOrder("stop rejected")
            return {"id": f"algo{self._n}", "status": "open"}
        if self.fail_market_close and (params.get("reduceOnly") or side == "sell"):
            raise ccxt.InsufficientFunds("insufficient balance")
        order = {"id": f"o{self._n}", "status": self.first_status, "filled": amount if self.first_status == "closed" else 0,
                 "average": 100.0 if self.first_status == "closed" else None, "amount": amount}
        if self.base_fee and side == "buy":
            order["fees"] = [self.base_fee]
        return order

    async def fetch_order(self, order_id, symbol, params=None):
        self.calls.append(("fetch_order", (order_id, symbol), dict(params or {})))
        return {"id": order_id, "status": "closed", "filled": 0.5, "average": 101.0}

    async def cancel_all_orders(self, symbol, params=None):
        self.calls.append(("cancel_all_orders", (symbol,), dict(params or {})))
        return []

    async def fetch_open_orders(self, symbol=None, since=None, limit=None, params=None):
        self.calls.append(("fetch_open_orders", (symbol,), dict(params or {})))
        return list(self.open_orders)

    async def cancel_order(self, order_id, symbol, params=None):
        self.calls.append(("cancel_order", (order_id, symbol), dict(params or {})))
        self.open_orders = [o for o in self.open_orders if o["id"] != order_id]
        return {"id": order_id}

    async def fetch_balance(self, params=None):
        return {k: {"free": v, "total": v} for k, v in self.free.items()}

    def names(self) -> list[str]:
        return [c[0] for c in self.calls]


@pytest.fixture(autouse=True)
def _fast_polling(monkeypatch):
    monkeypatch.setattr(oe, "_FILL_POLL_DELAY", 0)


def _executor(bus: EventBus, market: str, fake: FakeExchange) -> OrderExecutor:
    ex = OrderExecutor(bus, ExchangeConfig(), market=market, leverage=3, symbols=["BTC/USDC"])
    ex._exchange = fake
    ex._running = True
    return ex


class Capture:
    def __init__(self, bus: EventBus) -> None:
        self.fills: list[FillEvent] = []
        self.failures: list[OrderFailedEvent] = []
        bus.subscribe(FillEvent, self._fill)
        bus.subscribe(OrderFailedEvent, self._fail)

    async def _fill(self, e: FillEvent) -> None:
        self.fills.append(e)

    async def _fail(self, e: OrderFailedEvent) -> None:
        self.failures.append(e)


def _open(side: Side = Side.BUY, stop: Decimal | None = Decimal("98")) -> OrderEvent:
    return OrderEvent(symbol="BTC/USDC", side=side, order_type=OrderType.MARKET,
                      quantity=Decimal("0.5"), stop_loss=stop, strategy_name="t")


@pytest.mark.asyncio
async def test_futures_open_uses_perp_symbol_and_places_reduce_only_mark_stop() -> None:
    bus, fake = EventBus(), FakeExchange()
    cap = Capture(bus)
    ex = _executor(bus, "futures", fake)
    await ex._handle_order_event(_open())

    entry = fake.calls[0]
    assert entry[0] == "create_order"
    assert entry[1][:3] == ("BTC/USDC:USDC", "market", "buy")
    assert "reduceOnly" not in entry[2]
    stop = fake.calls[1]
    assert stop[1][:3] == ("BTC/USDC:USDC", "market", "sell")
    assert stop[2]["stopLossPrice"] == 98.0
    assert stop[2]["reduceOnly"] is True
    assert stop[2]["workingType"] == "MARK_PRICE"
    assert len(cap.fills) == 1 and cap.fills[0].price == Decimal("100.0")
    assert cap.failures == []


@pytest.mark.asyncio
async def test_futures_short_stop_is_a_buy() -> None:
    bus, fake = EventBus(), FakeExchange()
    ex = _executor(bus, "futures", fake)
    await ex._handle_order_event(_open(side=Side.SELL, stop=Decimal("102")))
    assert fake.calls[1][1][2] == "buy"


@pytest.mark.asyncio
async def test_futures_position_closed_if_stop_cannot_be_placed() -> None:
    bus, fake = EventBus(), FakeExchange()
    fake.fail_stop = True
    cap = Capture(bus)
    ex = _executor(bus, "futures", fake)
    await ex._handle_order_event(_open())

    closes = [c for c in fake.calls if c[0] == "create_order" and c[2].get("reduceOnly") and "stopLossPrice" not in c[2]]
    assert len(closes) == 1, "la posicion sin stop tiene que cerrarse"
    assert closes[0][1][2] == "sell"
    assert len(cap.fills) == 2  # apertura + cierre
    assert any("stop-loss not placed" in f.reason for f in cap.failures)


@pytest.mark.asyncio
async def test_futures_close_is_reduce_only_and_cancels_stops() -> None:
    bus, fake = EventBus(), FakeExchange()
    cap = Capture(bus)
    ex = _executor(bus, "futures", fake)
    close = OrderEvent(symbol="BTC/USDC", side=Side.SELL, order_type=OrderType.MARKET,
                       quantity=Decimal("0.5"), reduce_only=True)
    await ex._handle_order_event(close)
    assert fake.calls[0][2]["reduceOnly"] is True
    assert ("cancel_all_orders", ("BTC/USDC:USDC",), {"trigger": True}) in fake.calls
    assert len(cap.fills) == 1


@pytest.mark.asyncio
async def test_spot_close_cancels_stop_first_and_caps_to_free_balance() -> None:
    bus, fake = EventBus(), FakeExchange()
    fake.free = {"BTC": 0.4}  # menos que la cantidad del tracker (comision en BTC)
    fake.open_orders = [{"id": "sl1", "side": "sell", "triggerPrice": 98, "amount": 0.4, "remaining": 0.4}]
    cap = Capture(bus)
    ex = _executor(bus, "spot", fake)
    close = OrderEvent(symbol="BTC/USDC", side=Side.SELL, order_type=OrderType.MARKET,
                       quantity=Decimal("0.5"), reduce_only=True)
    await ex._handle_order_event(close)

    names = fake.names()
    assert names.index("cancel_order") < names.index("create_order")
    sell = [c for c in fake.calls if c[0] == "create_order"][0]
    assert sell[1][3] == 0.4
    # El fill informa la cantidad del tracker para que la posicion quede cerrada
    assert cap.fills[0].quantity == Decimal("0.5")


@pytest.mark.asyncio
async def test_spot_failed_close_replaces_the_stop() -> None:
    bus, fake = EventBus(), FakeExchange()
    fake.free = {"BTC": 0.5}
    fake.fail_market_close = True
    fake.open_orders = [{"id": "sl1", "side": "sell", "triggerPrice": 98, "amount": 0.5, "remaining": 0.5}]
    cap = Capture(bus)
    ex = _executor(bus, "spot", fake)
    close = OrderEvent(symbol="BTC/USDC", side=Side.SELL, order_type=OrderType.MARKET,
                       quantity=Decimal("0.5"), reduce_only=True)
    await ex._handle_order_event(close)

    restops = [c for c in fake.calls if c[0] == "create_order" and "stopLossPrice" in c[2]]
    assert len(restops) == 1 and restops[0][2]["stopLossPrice"] == 98.0
    assert len(cap.failures) == 1 and cap.failures[0].reduce_only is True
    assert cap.fills == []


@pytest.mark.asyncio
async def test_spot_buy_fill_is_net_of_base_currency_fee() -> None:
    bus, fake = EventBus(), FakeExchange()
    fake.base_fee = {"cost": 0.0005, "currency": "BTC"}
    cap = Capture(bus)
    ex = _executor(bus, "spot", fake)
    await ex._handle_order_event(_open(stop=None))
    assert cap.fills[0].quantity == Decimal("0.5") - Decimal("0.0005")


@pytest.mark.asyncio
async def test_fill_is_confirmed_by_polling_when_response_is_not_final() -> None:
    bus, fake = EventBus(), FakeExchange()
    fake.first_status = "open"
    cap = Capture(bus)
    ex = _executor(bus, "futures", fake)
    await ex._handle_order_event(_open(stop=None))
    assert "fetch_order" in fake.names()
    assert cap.fills[0].price == Decimal("101.0")
    assert cap.fills[0].quantity == Decimal("0.5")


@pytest.mark.asyncio
async def test_untradeable_symbol_publishes_failure() -> None:
    bus, fake = EventBus(), FakeExchange()
    cap = Capture(bus)
    ex = _executor(bus, "futures", fake)
    ex._tradeable = set()
    await ex._handle_order_event(_open())
    assert fake.calls == []
    assert len(cap.failures) == 1 and "not tradeable" in cap.failures[0].reason


class SetupExchange:
    """Exchange falso para _setup_futures: exige subType como el ccxt real."""

    def __init__(self, hedged: bool) -> None:
        self.hedged = hedged
        self.markets = {"BTC/USDC:USDC": {}}
        self.calls: list[str] = []

    async def fetch_position_mode(self, symbol=None, params=None):
        if symbol is None and not (params or {}).get("subType"):
            raise ccxt.BadRequest("fetchPositionMode requires either a symbol argument or params['subType']")
        return {"hedged": self.hedged}

    async def set_position_mode(self, hedged, symbol=None, params=None):
        self.calls.append(f"set_position_mode:{hedged}")
        self.hedged = hedged

    async def set_margin_mode(self, mode, symbol, params=None):
        self.calls.append(f"set_margin_mode:{mode}")

    async def set_leverage(self, leverage, symbol, params=None):
        self.calls.append(f"set_leverage:{leverage}")

    async def fetch_leverages(self, symbols=None, params=None):
        return dict(getattr(self, "current", {}))


@pytest.mark.asyncio
async def test_setup_futures_switches_hedge_account_to_one_way() -> None:
    fake = SetupExchange(hedged=True)
    ex = OrderExecutor(EventBus(), ExchangeConfig(), market="futures", leverage=3, symbols=["BTC/USDC"])
    ex._exchange = fake
    await ex._setup_futures()
    assert "set_position_mode:False" in fake.calls
    assert "set_margin_mode:isolated" in fake.calls and "set_leverage:3" in fake.calls
    assert ex.tradeable_symbols == {"BTC/USDC"}


@pytest.mark.asyncio
async def test_setup_futures_skips_changes_when_already_configured() -> None:
    """Con posicion abierta Binance rechaza cambiar el margen (-4067): si ya esta bien, no se toca."""
    fake = SetupExchange(hedged=False)
    fake.current = {"BTC/USDC:USDC": {"marginMode": "isolated", "longLeverage": 3}}

    async def reject(*args, **kwargs):
        raise ccxt.ExchangeError('binance {"code":-4067,"msg":"Position side cannot be changed if there exists open orders."}')

    fake.set_margin_mode = reject  # type: ignore[assignment]
    ex = OrderExecutor(EventBus(), ExchangeConfig(), market="futures", leverage=3, symbols=["BTC/USDC"])
    ex._exchange = fake
    await ex._setup_futures()
    assert ex.tradeable_symbols == {"BTC/USDC"}
    assert fake.calls == []
