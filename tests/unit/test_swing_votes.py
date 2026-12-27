"""La version vectorizada de los votos tiene que dar lo mismo que la logica original."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategy.swing.swing_strategy import SwingStrategy
from src.strategy.swing.votes import VoteParams, technical_votes


def _reference_votes(df: pd.DataFrame, p: VoteParams) -> tuple[float, float] | None:
    """Copia de la logica escalar original de SwingStrategy._evaluate (votos 1-4)."""
    close = df["close"]
    fast_ma = SwingStrategy._compute_sma(close, p.fast_ma)
    slow_ma = SwingStrategy._compute_sma(close, p.slow_ma)
    rsi = SwingStrategy._compute_rsi(close, p.rsi_period)
    fast_ema = SwingStrategy._compute_ema(close, p.macd_fast)
    slow_ema = SwingStrategy._compute_ema(close, p.macd_slow)
    macd_line = fast_ema - slow_ema
    macd_hist = macd_line - SwingStrategy._compute_ema(macd_line, p.macd_signal)
    middle = SwingStrategy._compute_sma(close, p.bb_period)
    std = close.rolling(window=p.bb_period).std()
    bb_upper, bb_lower = middle + p.bb_std * std, middle - p.bb_std * std
    if np.isnan(rsi.iloc[-1]) or np.isnan(macd_line.iloc[-1]) or np.isnan(bb_lower.iloc[-1]):
        return None
    cf, cs, pf, ps = fast_ma.iloc[-1], slow_ma.iloc[-1], fast_ma.iloc[-2], slow_ma.iloc[-2]
    r, c = rsi.iloc[-1], close.iloc[-1]
    m, h = macd_line.iloc[-1], macd_hist.iloc[-1]
    lo, up = bb_lower.iloc[-1], bb_upper.iloc[-1]
    bull = bear = 0.0
    if pf <= ps and cf > cs:
        bull += 1
    elif pf >= ps and cf < cs:
        bear += 1
    elif cf > cs:
        bull += 0.5
    elif cf < cs:
        bear += 0.5
    if r <= p.rsi_oversold:
        bull += 1
    elif r >= p.rsi_overbought:
        bear += 1
    elif r < 45:
        bull += 0.25
    elif r > 55:
        bear += 0.25
    if h > 0 and m > 0:
        bull += 1
    elif h < 0 and m < 0:
        bear += 1
    elif h > 0:
        bull += 0.5
    elif h < 0:
        bear += 0.5
    if c <= lo:
        bull += 1
    elif c >= up:
        bear += 1
    elif c < (lo + up) / 2:
        bull += 0.25
    elif c > (lo + up) / 2:
        bear += 0.25
    return bull, bear


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_vectorized_votes_match_original_logic(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 260
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    df = pd.DataFrame({"close": close, "volume": rng.uniform(1, 10, n)})
    p = VoteParams()
    votes = technical_votes(df, p)
    checked = 0
    for i in range(20, n):
        ref = _reference_votes(df.iloc[: i + 1].reset_index(drop=True), p)
        row = votes.iloc[i]
        if ref is None:
            assert not row["valid"]
            continue
        assert row["valid"]
        assert row["bull"] == pytest.approx(ref[0])
        assert row["bear"] == pytest.approx(ref[1])
        checked += 1
    assert checked > 200
