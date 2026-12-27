"""Tests de la estrategia de tendencia diaria (src/strategy/trend)."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from src.core.config_loader import RiskConfig
from src.core.event_bus import EventBus
from src.core.events import FillEvent, SignalDirection, SignalEvent, TickEvent
from src.data.data_store import DataStore
from src.execution.paper_executor import PaperOrderExecutor
from src.risk.circuit_breaker import CircuitBreaker
from src.risk.portfolio_tracker import PortfolioTracker
from src.risk.position_sizer import PositionSizer, SizingMode
from src.risk.risk_manager import RiskManager
from src.risk.trailing_stop import TrailingStopManager
from src.strategy.trend.rules import TrendParams, donchian_state, select_targets
from src.strategy.trend.trend_strategy import TrendStrategy

DAY = 86_400_000
T0 = 1_700_006_400_000  # 00:00 UTC


def _walks(n_symbols: int, n_days: int, seed: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(n_symbols):
        drift = rng.normal(0, 0.002)
        close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.04, n_days)))
        spread = np.abs(rng.normal(0, 0.02, n_days))
        out[f"C{k}/USDC"] = pd.DataFrame({
            "timestamp": T0 + np.arange(n_days) * DAY,
            "open": close, "high": close * (1 + spread), "low": close * (1 - spread), "close": close,
            "volume": 1.0,
        })
    return out


def _reference_targets(daily: dict[str, pd.DataFrame], p: TrendParams) -> pd.DataFrame:
    """Copia vectorizada de scripts/research_trend.py (donchian + ranking top K)."""
    closes = pd.DataFrame({s: d["close"].to_numpy() for s, d in daily.items()})
    state = {}
    for s, d in daily.items():
        c, h, lo = d["close"], d["high"], d["low"]
        up_in = h.rolling(p.entry_days).max().shift(1)
        dn_out = lo.rolling(p.exit_days).min().shift(1)
        pos, out = 0, []
        for i in range(len(c)):
            if np.isnan(up_in.iloc[i]):
                pos = 0
            else:
                if pos == 1 and c.iloc[i] < dn_out.iloc[i]:
                    pos = 0
                if pos == 0 and c.iloc[i] > up_in.iloc[i]:
                    pos = 1
            out.append(pos)
        state[s] = out
    state = pd.DataFrame(state)
    mom = closes / closes.shift(p.momentum_days) - 1
    rank = mom.where(state > 0).rank(axis=1, ascending=False, method="first")
    return rank <= p.top_k


def test_rules_match_research_day_by_day() -> None:
    p = TrendParams(entry_days=20, exit_days=10, momentum_days=20, top_k=3)
    daily = _walks(8, 260, seed=3)
    ref = _reference_targets(daily, p)
    changes = 0
    for day in range(p.min_history, 260):
        window = {s: d.iloc[: day + 1].reset_index(drop=True) for s, d in daily.items()}
        got = set(select_targets(window, p).targets)
        want = {s for s in daily if ref.loc[day, s]}
        assert got == want, f"day {day}"
        changes += got != {s for s in daily if ref.loc[day - 1, s]}
    assert changes > 10  # la cartera efectivamente roto durante la prueba


def test_one_year_window_matches_full_history() -> None:
    p = TrendParams()
    daily = _walks(6, 900, seed=11)
    full = select_targets(daily, p)
    window = select_targets({s: d.tail(365).reset_index(drop=True) for s, d in daily.items()}, p)
    assert full.targets == window.targets


def test_donchian_enters_on_breakout_and_exits_on_breakdown() -> None:
    close = np.array([10.0] * 25 + [12.0, 12.5, 12.2, 9.0, 9.5])
    state = donchian_state(close, close, close, 20, 10)
    assert state[24] == 0 and state[25] == 1 and state[27] == 1
    assert state[28] == 0  # 9.0 < minimo de 10 dias (10.0)


def test_symbols_without_enough_history_are_skipped() -> None:
    p = TrendParams()
    daily = _walks(2, 30, seed=1)
    daily["NEW/USDC"] = daily["C0/USDC"].head(p.min_history - 1)
    decision = select_targets(daily, p)
    assert "NEW/USDC" not in decision.evaluated


# -- Estrategia ---------------------------------------------------------------


def _fetcher(daily: dict[str, pd.DataFrame], extra_open_candle: bool = True):
    async def fetch(symbol: str, limit: int) -> list[list[float]]:
        d = daily[symbol]
        rows = d[["timestamp", "open", "high", "low", "close", "volume"]].values.tolist()
        if extra_open_candle:  # Binance incluye la vela del dia en curso (abierta)
            last = rows[-1]
            rows.append([last[0] + DAY, last[4], last[4] * 5, last[4], last[4] * 5, 1.0])
        return rows[-limit:]
    return fetch


def _breakout_daily(winners: list[str], losers: list[str], n_days: int = 60) -> dict[str, pd.DataFrame]:
    """Ganadoras: planas y ultimo dia rompen hacia arriba (mas fuerte la primera)."""
    out = {}
    for k, s in enumerate(winners + losers):
        close = np.full(n_days, 100.0)
        if s in winners:
            close[-1] = 130.0 - 5 * winners.index(s)
        out[s] = pd.DataFrame({
            "timestamp": T0 + np.arange(n_days) * DAY, "open": close, "high": close,
            "low": close, "close": close, "volume": 1.0,
        })
    return out


@pytest.mark.asyncio
async def test_strategy_publishes_closes_then_longs_with_emergency_stop() -> None:
    bus = EventBus()
    signals: list[SignalEvent] = []

    async def cap(e: SignalEvent) -> None:
        signals.append(e)

    bus.subscribe(SignalEvent, cap, name="cap")
    daily = _breakout_daily(["A/USDC", "B/USDC", "C/USDC"], ["D/USDC", "E/USDC"])
    strat = TrendStrategy("trend", list(daily), bus, params={
        "top_k": 2, "emergency_stop_pct": 0.3, "schedule": False, "fetch_daily": _fetcher(daily),
    })
    await strat.initialize()
    now = int(daily["A/USDC"].timestamp.iloc[-1]) + DAY + 60_000  # 00:01 del dia siguiente
    decision = await strat.evaluate(now_ms=now)

    assert decision.targets == ["A/USDC", "B/USDC"]  # la vela abierta (x5) no se uso
    kinds = [(s.direction, s.symbol) for s in signals]
    n_close = sum(1 for d, _ in kinds if d == SignalDirection.CLOSE)
    assert n_close == 3 and all(d == SignalDirection.CLOSE for d, _ in kinds[:n_close])
    longs = [s for s in signals if s.direction == SignalDirection.LONG]
    assert [s.symbol for s in longs] == ["A/USDC", "B/USDC"]
    assert longs[0].stop_loss == Decimal("91.00000000")  # 130 * (1 - 0.3)
    assert longs[0].metadata["entry_price"] == "130.0"
    await strat.shutdown()


@pytest.mark.asyncio
async def test_rotation_closes_before_opening_with_real_risk_pipeline() -> None:
    """Dia 1 compra A y B; dia 2 C pasa a ser la mas fuerte: vende B (la mas debil) y compra C."""
    bus = EventBus()
    symbols = ["A/USDC", "B/USDC", "C/USDC"]
    risk = RiskConfig(
        max_position_pct=Decimal("0.45"), max_total_exposure_pct=Decimal("1.0"),
        max_concurrent_positions=2, max_daily_loss_pct=Decimal("0.5"), max_drawdown_pct=Decimal("0.9"),
        risk_per_trade_pct=Decimal("1.0"), mandatory_stop_loss=True, flip_on_opposite=False,
    )
    portfolio = PortfolioTracker(bus, initial_equity=Decimal("100"))
    sizer = PositionSizer(mode=SizingMode.FIXED_FRACTION, max_position_pct=risk.max_position_pct,
                          min_order_size=Decimal("0.00001"))
    RiskManager(bus, risk, portfolio, sizer, CircuitBreaker(bus, risk, initial_equity=Decimal("100")))
    ds = DataStore(event_bus=bus, symbols=symbols)
    await ds.start()
    executor = PaperOrderExecutor(event_bus=bus, data_store=ds)
    await executor.start()

    fills: list[FillEvent] = []

    async def cap(e: FillEvent) -> None:
        fills.append(e)

    bus.subscribe(FillEvent, cap, name="cap")

    def day(prices: dict[str, list[float]]) -> dict[str, pd.DataFrame]:
        return {s: pd.DataFrame({"timestamp": T0 + np.arange(len(v)) * DAY, "open": v, "high": v,
                                 "low": v, "close": v, "volume": 1.0}) for s, v in prices.items()}

    flat = [100.0] * 40
    day1 = day({"A/USDC": flat + [120], "B/USDC": flat + [110], "C/USDC": flat + [100]})
    day2 = day({"A/USDC": flat + [120, 121], "B/USDC": flat + [110, 115], "C/USDC": flat + [100, 150]})

    async def tick(prices: dict[str, float]) -> None:
        for s, px in prices.items():
            await bus.publish(TickEvent(symbol=s, bid=Decimal(str(px)), ask=Decimal(str(px)),
                                        last=Decimal(str(px))))

    strat = TrendStrategy("trend", symbols, bus, params={
        "top_k": 2, "schedule": False, "fetch_daily": _fetcher(day1, extra_open_candle=False),
    })
    await strat.initialize()

    await tick({"A/USDC": 120, "B/USDC": 110, "C/USDC": 100})
    await strat.evaluate(now_ms=T0 + 42 * DAY)
    assert {s for s in symbols if portfolio.get_position(s)} == {"A/USDC", "B/USDC"}

    strat._fetch_daily = _fetcher(day2, extra_open_candle=False)
    await tick({"A/USDC": 121, "B/USDC": 115, "C/USDC": 150})
    await strat.evaluate(now_ms=T0 + 43 * DAY)
    assert {s for s in symbols if portfolio.get_position(s)} == {"A/USDC", "C/USDC"}
    assert [f.symbol for f in fills] == ["A/USDC", "B/USDC", "B/USDC", "C/USDC"]  # venta antes que compra

    await strat.shutdown()
    await executor.stop()
    await ds.stop()


def test_next_run_is_just_after_daily_close() -> None:
    strat = TrendStrategy("trend", ["A/USDC"], EventBus(), params={"run_after_seconds": 60})
    midnight = T0 / 1000
    assert strat.seconds_until_next_run(midnight + 10) == 50
    assert strat.seconds_until_next_run(midnight + 61) == 86_400 - 1


def test_trailing_disabled_with_zero_pct() -> None:
    tsm = TrailingStopManager(event_bus=EventBus(), trailing_pct=Decimal("0"))
    tsm.track("A/USDC", "buy", Decimal("100"))
    assert not tsm.is_tracking("A/USDC")
