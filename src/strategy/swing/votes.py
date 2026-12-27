"""Votos tecnicos de la SwingStrategy, vectorizados.

Una sola implementacion para el bot en vivo (toma la ultima fila) y para el
backtest (toma todas las filas de una vez), asi lo que se prueba con historial
es exactamente lo que opera el bot.

Cada indicador vota alcista/bajista con peso 1, 0.5 o 0.25:
1. Cruce de medias (tendencia)       2. RSI (sobrecompra/sobreventa)
3. MACD (momentum)                    4. Bandas de Bollinger (reversion)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VoteParams:
    fast_ma: int = 7
    slow_ma: int = 21
    rsi_period: int = 14
    rsi_overbought: float = 70
    rsi_oversold: float = 30
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0

    @property
    def window(self) -> int:
        """Velas que conviene mantener para que los indicadores esten estables."""
        return max(self.slow_ma, self.macd_slow, self.bb_period) * 5


def rsi_series(close: pd.Series, period: int) -> pd.Series:
    """RSI con suavizado de Wilder (ewm alpha=1/period)."""
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _pick(conditions: list[np.ndarray], values: list[float]) -> np.ndarray:
    """Primer condicion verdadera gana (como un if/elif)."""
    return np.select(conditions, values, default=0.0)


def technical_votes(df: pd.DataFrame, p: VoteParams = VoteParams()) -> pd.DataFrame:
    """Calcula votos alcistas/bajistas por vela.

    Devuelve un DataFrame alineado con ``df`` con columnas ``bull``, ``bear``,
    ``valid`` (indicadores ya calculables) y los valores de cada indicador.
    """
    close = df["close"].astype(float)

    fast_ma = close.rolling(p.fast_ma).mean()
    slow_ma = close.rolling(p.slow_ma).mean()
    prev_fast, prev_slow = fast_ma.shift(1), slow_ma.shift(1)
    rsi = rsi_series(close, p.rsi_period)
    ema_fast = close.ewm(span=p.macd_fast, adjust=False).mean()
    ema_slow = close.ewm(span=p.macd_slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_hist = macd - macd.ewm(span=p.macd_signal, adjust=False).mean()
    bb_mid = close.rolling(p.bb_period).mean()
    bb_std = close.rolling(p.bb_period).std()
    bb_upper = bb_mid + p.bb_std * bb_std
    bb_lower = bb_mid - p.bb_std * bb_std
    bb_center = (bb_lower + bb_upper) / 2

    f, s, pf, ps = fast_ma.values, slow_ma.values, prev_fast.values, prev_slow.values
    cross_up = (pf <= ps) & (f > s)
    cross_down = (pf >= ps) & (f < s)
    r = rsi.values
    m, h = macd.values, macd_hist.values
    c, lo, up, mid = close.values, bb_lower.values, bb_upper.values, bb_center.values

    bull = (
        _pick([cross_up, cross_down, f > s, f < s], [1.0, 0.0, 0.5, 0.0])
        + _pick([r <= p.rsi_oversold, r >= p.rsi_overbought, r < 45, r > 55], [1.0, 0.0, 0.25, 0.0])
        + _pick([(h > 0) & (m > 0), (h < 0) & (m < 0), h > 0, h < 0], [1.0, 0.0, 0.5, 0.0])
        + _pick([c <= lo, c >= up, c < mid, c > mid], [1.0, 0.0, 0.25, 0.0])
    )
    bear = (
        _pick([cross_up, cross_down, f > s, f < s], [0.0, 1.0, 0.0, 0.5])
        + _pick([r <= p.rsi_oversold, r >= p.rsi_overbought, r < 45, r > 55], [0.0, 1.0, 0.0, 0.25])
        + _pick([(h > 0) & (m > 0), (h < 0) & (m < 0), h > 0, h < 0], [0.0, 1.0, 0.0, 0.5])
        + _pick([c <= lo, c >= up, c < mid, c > mid], [0.0, 1.0, 0.0, 0.25])
    )
    valid = rsi.notna().values & macd.notna().values & bb_lower.notna().values

    return pd.DataFrame(
        {
            "bull": bull,
            "bear": bear,
            "valid": valid,
            "close": c,
            "fast_ma": f,
            "slow_ma": s,
            "rsi": r,
            "macd": m,
            "macd_hist": h,
            "bb_lower": lo,
            "bb_upper": up,
        },
        index=df.index,
    )
