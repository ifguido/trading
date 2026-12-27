"""Votos de IA vectorizados para el backtest (y para medir el modelo)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ai.feature_engineer import compute_features_dataframe, get_feature_names
from src.strategy.swing.votes import rsi_series

# Clases del modelo: 0=SELL, 1=HOLD, 2=BUY
_DIRECTION = np.array([-1, 0, 1])

OLD_FEATURES = [
    "return_1", "return_5", "return_15", "return_30", "rsi", "macd", "macd_signal",
    "macd_histogram", "bb_position", "volume_ratio", "volatility", "ma_ratio",
    "candle_range", "hour", "day_of_week",
]


def probas_to_votes(probas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(direccion +1/0/-1, confianza) a partir de predict_proba con clases [SELL, HOLD, BUY]."""
    best = probas.argmax(axis=1)
    return _DIRECTION[best], probas.max(axis=1)


def legacy_live_votes(df: pd.DataFrame, model, scaler) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce lo que recibia el modelo viejo en vivo.

    El FeaturePipeline solo calculaba rsi, macd (en precio), macd_signal,
    macd_histogram y volume_ratio; las otras 10 features llegaban en 0.
    (Ademas mezclaba velas de 1m y 5m: eso no se reproduce, seria aun peor.)
    """
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    prev_avg_vol = volume.shift(1).rolling(199, min_periods=1).mean()
    X = pd.DataFrame(0.0, index=df.index, columns=OLD_FEATURES)
    X["rsi"] = rsi_series(close, 14).fillna(0.0)
    X["macd"] = macd
    X["macd_signal"] = signal
    X["macd_histogram"] = macd - signal
    X["volume_ratio"] = (volume / prev_avg_vol.replace(0, np.nan)).fillna(1.0)
    values = X.to_numpy()
    if scaler is not None:
        values = scaler.transform(values)
    return probas_to_votes(model.predict_proba(values))


def model_votes(df: pd.DataFrame, model, feature_names: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Votos del modelo nuevo con las mismas features que usa el bot en vivo."""
    names = feature_names or get_feature_names()
    X = compute_features_dataframe(df)[names]
    direction, conf = probas_to_votes(model.predict_proba(X.to_numpy()))
    # Sin datos suficientes todavia: no vota
    missing = X.isna().any(axis=1).to_numpy()
    direction = np.where(missing, 0, direction)
    return direction, conf
