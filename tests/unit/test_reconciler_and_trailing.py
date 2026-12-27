"""Tests del Reconciler, TrailingStopManager, TradingConfig y metricas del AutoTuner."""

from __future__ import annotations

import sqlite3
from datetime import date
from decimal import Decimal

import pytest

from src.core.config_loader import RiskConfig, TradingConfig
from src.core.event_bus import EventBus
from src.core.events import FillEvent, Side, SignalDirection, SignalEvent, TickEvent
from src.core.markets import exchange_symbol, internal_symbol
from src.risk.auto_tuner import _compute_metrics
from src.risk.circuit_breaker import CircuitBreaker
from src.risk.portfolio_tracker import PortfolioTracker
from src.risk.position_sizer import PositionSizer
from src.risk.reconciler import Reconciler
from src.risk.risk_manager import RiskManager
from src.risk.trailing_stop import TrailingStopManager


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeExchange:
    def __init__(self) -> None:
        self.positions: list[dict] = []
        self.balance: dict = {}
        self.tickers: dict[str, float] = {}
        self.min_cost = 5

    async def fetch_positions(self, symbols=None):
        return list(self.positions)

    async def fetch_balance(self, params=None):
        return self.balance

    async def fetch_ticker(self, symbol):
        return {"last": self.tickers[symbol]}

    def market(self, symbol):
        return {"limits": {"cost": {"min": self.min_cost}}}


class FakeExecutor:
    def __init__(self) -> None:
        self.exchange = FakeExchange()
        self.ensured: list[tuple] = []
        self.cancelled: list[str] = []
        self.has_stop = False

    async def ensure_protective_stop(self, symbol, side, qty, stop):
        self.ensured.append((symbol, side, qty, stop))
        return True

    async def has_protective_stop(self, symbol, side):
        return self.has_stop

    async def cancel_protective_stops(self, symbol):
        self.cancelled.append(symbol)


def _setup(market: str = "futures"):
    bus = EventBus()
    portfolio = PortfolioTracker(bus, initial_equity=Decimal("100"))
    cb = CircuitBreaker(bus, RiskConfig(max_daily_loss_pct=Decimal("0.5"), max_drawdown_pct=Decimal("0.5")),
                        initial_equity=Decimal("100"))
    risk = RiskManager(bus, RiskConfig(), portfolio, PositionSizer(), cb, allow_short=True, leverage=3)
    trailing = TrailingStopManager(bus, trailing_pct=Decimal("0.03"))

    async def after_fill(event: FillEvent) -> None:
        pos = portfolio.get_position(event.symbol)
        if pos is None:
            trailing.untrack(event.symbol)
        else:
            trailing.track(event.symbol, pos.side.value, pos.entry_price)

    bus.subscribe(FillEvent, after_fill)
    executor = FakeExecutor()
    rec = Reconciler(
        event_bus=bus, executor=executor, portfolio=portfolio, trailing=trailing,
        risk_manager=risk, circuit_breaker=cb, market=market,
        symbols=["BTC/USDC", "DOGE/USDC"], quote="USDC", stop_loss_pct=Decimal("0.02"),
    )
    return bus, portfolio, cb, risk, trailing, executor, rec


# ---------------------------------------------------------------------------
# Reconciler
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_futures_adopts_untracked_position_and_protects_it() -> None:
    bus, portfolio, cb, risk, trailing, executor, rec = _setup()
    executor.exchange.positions = [{
        "symbol": "BTC/USDC:USDC", "contracts": 0.01, "contractSize": 1, "side": "short",
        "entryPrice": 50000, "markPrice": 49900,
    }]
    executor.exchange.balance = {"USDC": {"total": 120}}
    await rec.reconcile_once()

    pos = portfolio.get_position("BTC/USDC")
    assert pos is not None and pos.side == Side.SELL and pos.qty == Decimal("0.01")
    assert trailing.is_tracking("BTC/USDC")
    assert executor.ensured and executor.ensured[0][3] == Decimal("50000") * Decimal("1.02")
    assert portfolio.get_total_equity() == Decimal("120")


@pytest.mark.asyncio
async def test_futures_drops_position_closed_on_exchange() -> None:
    bus, portfolio, cb, risk, trailing, executor, rec = _setup()
    portfolio.add_position("BTC/USDC", Side.BUY, Decimal("0.01"), Decimal("50000"))
    trailing.track("BTC/USDC", "buy", Decimal("50000"))
    executor.exchange.balance = {"USDC": {"total": 95}}
    await rec.reconcile_once()

    assert not portfolio.has_position("BTC/USDC")
    assert not trailing.is_tracking("BTC/USDC")
    assert executor.cancelled == ["BTC/USDC"]
    assert portfolio.get_total_equity() == Decimal("95")


@pytest.mark.asyncio
async def test_futures_breached_position_without_stop_gets_closed() -> None:
    bus, portfolio, cb, risk, trailing, executor, rec = _setup()
    closes: list[str] = []

    async def fake_close(symbol, reason):
        closes.append(symbol)

    risk.request_close = fake_close  # type: ignore[assignment]
    executor.exchange.positions = [{
        "symbol": "BTC/USDC:USDC", "contracts": 0.01, "side": "long",
        "entryPrice": 50000, "markPrice": 48000,  # -4%, mas alla del stop de 2%
    }]
    executor.exchange.balance = {"USDC": {"total": 100}}
    await rec.reconcile_once()
    assert closes == ["BTC/USDC"]
    assert executor.ensured == []


@pytest.mark.asyncio
async def test_spot_ignores_dust_and_values_equity() -> None:
    bus, portfolio, cb, risk, trailing, executor, rec = _setup(market="spot")
    executor.exchange.balance = {"USDC": {"total": 100}, "DOGE": {"total": 10}, "BTC": {"total": 0.001}}
    executor.exchange.tickers = {"DOGE/USDC": 0.05, "BTC/USDC": 50000}
    await rec.reconcile_once()

    assert not portfolio.has_position("DOGE/USDC")  # $0.50 = polvo
    btc = portfolio.get_position("BTC/USDC")
    assert btc is not None and btc.qty == Decimal("0.001")
    assert rec.exchange_equity == Decimal("150.5")


@pytest.mark.asyncio
async def test_new_utc_day_starts_new_circuit_breaker_day() -> None:
    bus, portfolio, cb, risk, trailing, executor, rec = _setup()
    executor.exchange.balance = {"USDC": {"total": 90}}
    rec._day = date(2000, 1, 1)
    await rec.reconcile_once()
    assert cb.snapshot["day_start_equity"] == 90.0


# ---------------------------------------------------------------------------
# Trailing stop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_trailing_stop_emits_single_close_and_keeps_tracking_until_closed() -> None:
    bus = EventBus()
    trailing = TrailingStopManager(bus, trailing_pct=Decimal("0.03"))
    signals: list[SignalEvent] = []

    async def on_signal(e: SignalEvent) -> None:
        signals.append(e)

    bus.subscribe(SignalEvent, on_signal)
    trailing.track("BTC/USDC", "buy", Decimal("100"))
    await bus.publish(TickEvent(symbol="BTC/USDC", last=Decimal("110")))  # pico 110 -> stop 106.7
    await bus.publish(TickEvent(symbol="BTC/USDC", last=Decimal("106")))
    await bus.publish(TickEvent(symbol="BTC/USDC", last=Decimal("105")))

    assert [s.direction for s in signals] == [SignalDirection.CLOSE]
    assert trailing.is_tracking("BTC/USDC"), "no se olvida la posicion hasta que se confirme el cierre"
    trailing.untrack("BTC/USDC")
    assert not trailing.is_tracking("BTC/USDC")


@pytest.mark.asyncio
async def test_trailing_stop_short_trails_down() -> None:
    bus = EventBus()
    trailing = TrailingStopManager(bus, trailing_pct=Decimal("0.03"))
    signals: list[SignalEvent] = []

    async def on_signal(e: SignalEvent) -> None:
        signals.append(e)

    bus.subscribe(SignalEvent, on_signal)
    trailing.track("BTC/USDC", "sell", Decimal("100"))
    await bus.publish(TickEvent(symbol="BTC/USDC", last=Decimal("90")))   # stop 92.7
    await bus.publish(TickEvent(symbol="BTC/USDC", last=Decimal("92")))
    assert signals == []
    await bus.publish(TickEvent(symbol="BTC/USDC", last=Decimal("93")))
    assert len(signals) == 1


def test_track_same_side_does_not_reset_peak() -> None:
    trailing = TrailingStopManager(EventBus(), trailing_pct=Decimal("0.03"))
    trailing.track("BTC/USDC", "buy", Decimal("100"))
    trailing.states["BTC/USDC"].peak_price = Decimal("120")
    trailing.track("BTC/USDC", "buy", Decimal("100"))
    assert trailing.states["BTC/USDC"].peak_price == Decimal("120")


# ---------------------------------------------------------------------------
# Config y simbolos
# ---------------------------------------------------------------------------


def test_spot_config_forces_no_leverage_no_shorts() -> None:
    cfg = TradingConfig(market="spot", leverage=5, allow_short=True)
    assert cfg.leverage == 1 and cfg.allow_short is False


def test_futures_config_rejects_absurd_leverage() -> None:
    with pytest.raises(ValueError):
        TradingConfig(market="futures", leverage=50)


def test_symbol_mapping() -> None:
    assert exchange_symbol("BTC/USDC", "futures") == "BTC/USDC:USDC"
    assert exchange_symbol("BTC/USDC", "spot") == "BTC/USDC"
    assert internal_symbol("BTC/USDC:USDC") == "BTC/USDC"


# ---------------------------------------------------------------------------
# AutoTuner con shorts
# ---------------------------------------------------------------------------


def test_auto_tuner_counts_short_rounds(tmp_path) -> None:
    db = tmp_path / "t.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE trades (symbol TEXT, side TEXT, quantity REAL, price REAL, executed_at TEXT)")
    rows = [
        ("BTC/USDC", "sell", 1, 100, "2026-01-01T00:00:00"),  # abre short
        ("BTC/USDC", "buy", 1, 90, "2026-01-01T01:00:00"),    # cierra short +10
        ("ETH/USDC", "buy", 2, 50, "2026-01-01T02:00:00"),    # abre long
        ("ETH/USDC", "sell", 2, 45, "2026-01-01T03:00:00"),   # cierra long -10
    ]
    conn.executemany("INSERT INTO trades VALUES (?,?,?,?,?)", rows)
    conn.commit()
    conn.close()
    m = _compute_metrics(str(db))
    assert m.completed_rounds == 2
    assert m.winning_rounds == 1 and m.losing_rounds == 1
    assert m.total_pnl == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_quote_currency_fees_reduce_realized_pnl() -> None:
    bus = EventBus()
    portfolio = PortfolioTracker(bus, initial_equity=Decimal("100"))
    await bus.publish(FillEvent(symbol="BTC/USDC", side=Side.BUY, quantity=Decimal("1"), price=Decimal("50"),
                                fee=Decimal("0.025"), fee_currency="USDC"))
    await bus.publish(FillEvent(symbol="BTC/USDC", side=Side.SELL, quantity=Decimal("1"), price=Decimal("51"),
                                fee=Decimal("0.0255"), fee_currency="USDC"))
    assert portfolio.realized_pnl == Decimal("1") - Decimal("0.0505")
    # Comision en moneda base (spot) no se descuenta del P&L: ya bajo la cantidad
    await bus.publish(FillEvent(symbol="ETH/USDC", side=Side.BUY, quantity=Decimal("1"), price=Decimal("10"),
                                fee=Decimal("0.001"), fee_currency="ETH"))
    assert portfolio.realized_pnl == Decimal("1") - Decimal("0.0505")
