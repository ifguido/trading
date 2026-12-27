"""Reglas de la estrategia de tendencia diaria (Donchian, solo largo, concentrada).

Funciones puras: las usa el bot en vivo (TrendStrategy) y se verifican contra
scripts/research_trend.py en los tests, para que lo que corre en vivo sea lo
mismo que se probo con el historial.

Regla por moneda (sobre velas diarias cerradas):
- Entra en tendencia cuando el cierre supera el maximo de los ``entry_days`` dias anteriores.
- Sale de tendencia cuando el cierre cae debajo del minimo de los ``exit_days`` dias anteriores.
Cartera: de las monedas en tendencia, se compran las ``top_k`` que mas subieron en
``momentum_days`` dias. El resto queda en USDC.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TrendParams:
    entry_days: int = 20
    exit_days: int = 10
    momentum_days: int = 20
    top_k: int = 5

    @property
    def min_history(self) -> int:
        """Velas diarias minimas para que una moneda pueda entrar al ranking."""
        return max(self.entry_days, self.momentum_days) + 1


@dataclass(frozen=True)
class TrendDecision:
    targets: list[str]                              # monedas a tener compradas, mas fuerte primero
    in_trend: list[str]                             # todas las que estan en tendencia
    momentum: dict[str, float] = field(default_factory=dict)
    last_close: dict[str, float] = field(default_factory=dict)
    evaluated: list[str] = field(default_factory=list)  # monedas con datos suficientes


def donchian_state(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                   entry_days: int, exit_days: int) -> np.ndarray:
    """Estado por vela: 1 en tendencia, 0 afuera (mismo algoritmo que research_trend.donchian)."""
    c = pd.Series(close, dtype=float)
    up_in = pd.Series(high, dtype=float).rolling(entry_days).max().shift(1).to_numpy()
    dn_out = pd.Series(low, dtype=float).rolling(exit_days).min().shift(1).to_numpy()
    cl = c.to_numpy()
    out = np.zeros(len(cl))
    pos = 0
    for i in range(len(cl)):
        if np.isnan(cl[i]) or np.isnan(up_in[i]):
            pos = 0
        else:
            if pos == 1 and cl[i] < dn_out[i]:
                pos = 0
            if pos == 0 and cl[i] > up_in[i]:
                pos = 1
        out[i] = pos
    return out


def select_targets(daily: dict[str, pd.DataFrame], params: TrendParams) -> TrendDecision:
    """Decide la cartera con la ultima vela diaria cerrada de cada moneda.

    ``daily``: por simbolo, velas diarias cerradas ordenadas (columnas high, low, close).
    El estado depende del camino, asi que conviene pasar un historial largo (~1 ano).
    """
    in_trend: list[str] = []
    momentum: dict[str, float] = {}
    last_close: dict[str, float] = {}
    evaluated: list[str] = []
    for symbol, df in daily.items():
        if df is None or len(df) < params.min_history:
            continue
        close = df["close"].to_numpy(dtype=float)
        state = donchian_state(close, df["high"].to_numpy(dtype=float), df["low"].to_numpy(dtype=float),
                               params.entry_days, params.exit_days)
        evaluated.append(symbol)
        last_close[symbol] = float(close[-1])
        if state[-1] > 0:
            in_trend.append(symbol)
            momentum[symbol] = float(close[-1] / close[-1 - params.momentum_days] - 1)
    # Mayor suba primero; empate: orden alfabetico (determinista)
    ranked = sorted(in_trend, key=lambda s: (-momentum[s], s))
    return TrendDecision(
        targets=ranked[: params.top_k], in_trend=ranked, momentum=momentum,
        last_close=last_close, evaluated=evaluated,
    )
