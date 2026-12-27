"""Casos armados a mano para el motor de backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import BacktestConfig, run_backtest, summarize, swing_signals

T0 = 1_699_999_980_000  # alineado al minuto, como los datos reales


def _df(closes: list[float], highs: list[float] | None = None, lows: list[float] | None = None) -> pd.DataFrame:
    n = len(closes)
    closes_a = np.array(closes, dtype=float)
    return pd.DataFrame({
        "timestamp": T0 + np.arange(n) * 60_000,
        "open": np.concatenate([[closes_a[0]], closes_a[:-1]]),  # abre en el cierre anterior
        "high": np.array(highs if highs else closes, dtype=float),
        "low": np.array(lows if lows else closes, dtype=float),
        "close": closes_a,
        "volume": np.ones(n),
    })


def _cfg(**kw) -> BacktestConfig:
    base = dict(equity=1000.0, fee=0.0, slippage=0.0, stop_slippage=0.0, min_notional={})
    base.update(kw)
    return BacktestConfig(**base)


def _sig(n: int, at: dict[int, int]) -> np.ndarray:
    s = np.zeros(n, dtype=int)
    for i, v in at.items():
        s[i] = v
    return s


def test_long_hits_fixed_stop() -> None:
    closes = [100, 100, 99, 97, 97]
    lows = [100, 100, 99, 97, 97]
    df = _df(closes, lows=lows)
    res = run_backtest({"X/USDC": df}, {"X/USDC": _sig(5, {1: 1})}, _cfg())
    (t,) = res["trades"]
    assert t.reason == "stop"
    assert t.exit == pytest.approx(98.0)
    # notional = min(1000*0.02/0.02, 1000*0.30*3) = 900 -> qty 9 -> -2% = -18
    assert t.pnl == pytest.approx(-18.0)
    assert res["final_equity"] == pytest.approx(982.0)


def test_long_trailing_locks_profit() -> None:
    closes = [100, 100, 105, 110, 106, 106]
    highs = [100, 100, 105, 110, 106, 106]
    lows = [100, 100, 105, 110, 106, 106]
    df = _df(closes, highs, lows)
    res = run_backtest({"X/USDC": df}, {"X/USDC": _sig(6, {1: 1})}, _cfg())
    (t,) = res["trades"]
    assert t.reason == "trailing"
    assert t.exit == pytest.approx(110 * 0.97)


def test_short_stop_and_fees() -> None:
    closes = [100, 100, 101, 103]
    highs = [100, 100, 101, 103]
    df = _df(closes, highs=highs)
    cfg = _cfg(fee=0.001)
    res = run_backtest({"X/USDC": df}, {"X/USDC": _sig(4, {1: -1})}, cfg)
    (t,) = res["trades"]
    assert t.side == -1 and t.reason == "stop"
    assert t.exit == pytest.approx(102.0)
    # qty 9: bruto -18, comisiones 0.9 (entrada) + 0.918 (salida)
    assert t.fees == pytest.approx(0.9 + 9 * 102 * 0.001)
    assert t.pnl == pytest.approx(-18 - t.fees)


def test_gap_through_stop_exits_at_open() -> None:
    df = _df([100, 100, 100, 100])
    df.loc[2, ["open", "high", "low", "close"]] = [95, 96, 95, 96]
    res = run_backtest({"X/USDC": df}, {"X/USDC": _sig(4, {1: 1})}, _cfg())
    (t,) = res["trades"]
    assert t.reason == "gap" and t.exit == pytest.approx(95.0)


def test_opposite_signal_flips() -> None:
    df = _df([100, 100, 100.5, 100.5, 100.5])
    res = run_backtest({"X/USDC": df}, {"X/USDC": _sig(5, {1: 1, 3: -1})}, _cfg())
    assert [t.reason for t in res["trades"]] == ["flip", "end"]
    assert res["trades"][1].side == -1


def test_max_positions_blocks_entries() -> None:
    data = {f"S{i}/USDC": _df([100] * 4) for i in range(4)}
    signals = {s: _sig(4, {1: 1}) for s in data}
    res = run_backtest(data, signals, _cfg(max_positions=3, max_position_pct=0.1))
    assert len(res["trades"]) == 3
    assert res["blocked"]["max_positions"] == 1


def test_signals_only_emit_on_direction_change() -> None:
    rng = np.random.default_rng(0)
    closes = list(100 * np.exp(np.cumsum(rng.normal(0, 0.003, 400))))
    emitted, conf = swing_signals(_df(closes), _cfg())
    nz = emitted[emitted != 0]
    assert len(nz) > 0
    assert all(nz[i] != nz[i + 1] for i in range(len(nz) - 1))


def test_summary_counts() -> None:
    df = _df([100, 100, 99, 97, 97], lows=[100, 100, 99, 97, 97])
    s = summarize(run_backtest({"X/USDC": df}, {"X/USDC": _sig(5, {1: 1})}, _cfg()))
    assert s["trades"] == 1 and s["win_rate_pct"] == 0.0 and s["exits"] == {"stop": 1}


def test_hold_mode_ignores_opposite_signal() -> None:
    df = _df([100, 100, 100.5, 100.5, 100.5])
    res = run_backtest({"X/USDC": df}, {"X/USDC": _sig(5, {1: 1, 3: -1})}, _cfg(exit_mode="hold"))
    assert [t.reason for t in res["trades"]] == ["end"]
    assert res["trades"][0].side == 1


def test_resampled_signals_land_on_bucket_close() -> None:
    rng = np.random.default_rng(1)
    closes = list(100 * np.exp(np.cumsum(rng.normal(0, 0.003, 3000))))
    emitted, _ = swing_signals(_df(closes), _cfg(signal_timeframe=15))
    idx = np.flatnonzero(emitted)
    assert len(idx) > 0
    ts = (T0 + idx * 60_000)
    assert all(((t + 60_000) % (15 * 60_000)) == 0 for t in ts)  # ultima vela de cada bloque de 15m
