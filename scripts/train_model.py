"""Entrena el modelo de IA del bot con velas de 1 minuto de todos los pares.

- Datos: data/history/futures/1m (scripts/download_history.py).
- Features: src/ai/feature_engineer.py (las mismas que calcula el bot en vivo).
- Label: retorno a ``--horizon`` minutos: BUY si > +umbral, SELL si < -umbral, si no HOLD.
- Validacion temporal: entrena con lo anterior a ``--test-from`` y mide sobre lo posterior
  (datos que el modelo nunca vio). Con ``--final`` entrena con todo para produccion.

Metrica clave: cuando el modelo opina (confianza >= umbral), cuanto se mueve el precio
a favor en los ``horizon`` minutos siguientes, comparado con el costo de ida y vuelta.

Uso:
    python scripts/train_model.py --test-from 2026-11-27            # validar
    python scripts/train_model.py --final --out models               # produccion
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.download_history import load_history  # noqa: E402
from src.ai.feature_engineer import compute_features_dataframe, get_feature_names  # noqa: E402
from src.core.config_loader import load_config  # noqa: E402

ROUND_TRIP_COST = 2 * (0.0005 + 0.0002)  # comision taker + deslizamiento, ida y vuelta


def build_dataset(symbols: list[str], horizon: int, threshold: float, step: int) -> pd.DataFrame:
    frames = []
    names = get_feature_names()
    for symbol in symbols:
        df = load_history(symbol)
        if len(df) < 1000:
            continue
        feats = compute_features_dataframe(df)[names]
        future = df["close"].shift(-horizon) / df["close"] - 1.0
        label = np.where(future > threshold, 2, np.where(future < -threshold, 0, 1))
        out = feats.copy()
        out["future_return"] = future
        out["label"] = label
        out["timestamp"] = df["timestamp"].values
        out["symbol"] = symbol
        out = out.dropna()
        frames.append(out.iloc[::step])
    return pd.concat(frames, ignore_index=True)


def evaluate(model, data: pd.DataFrame, names: list[str], conf_threshold: float) -> dict:
    probas = model.predict_proba(data[names].to_numpy())
    pred = probas.argmax(axis=1)
    conf = probas.max(axis=1)
    y = data["label"].to_numpy()
    fut = data["future_return"].to_numpy()
    acc = float((pred == y).mean())
    baseline = float(np.bincount(y, minlength=3).max() / len(y))
    act = (pred != 1) & (conf >= conf_threshold)
    direction = np.where(pred == 2, 1.0, -1.0)
    edge = direction[act] * fut[act]
    return {
        "samples": int(len(y)),
        "accuracy": round(acc, 4),
        "baseline_majority": round(baseline, 4),
        "class_share": [round(float(x), 3) for x in np.bincount(y, minlength=3) / len(y)],
        "signals": int(act.sum()),
        "signal_share": round(float(act.mean()), 4),
        "hit_rate": round(float((edge > 0).mean()), 4) if act.any() else None,
        "avg_move_bps": round(float(edge.mean() * 1e4), 2) if act.any() else None,
        "cost_bps": round(ROUND_TRIP_COST * 1e4, 1),
        "long_avg_bps": round(float(fut[act & (pred == 2)].mean() * 1e4), 2) if (act & (pred == 2)).any() else None,
        "short_avg_bps": round(float(-fut[act & (pred == 0)].mean() * 1e4), 2) if (act & (pred == 0)).any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=240, help="minutos hacia adelante del label")
    parser.add_argument("--threshold", type=float, default=0.01, help="retorno minimo para BUY/SELL")
    parser.add_argument("--test-from", help="YYYY-MM-DD: entrena antes, evalua desde aca")
    parser.add_argument("--final", action="store_true", help="entrena con todo el historial")
    parser.add_argument("--step", type=int, default=5, help="usar 1 de cada N velas para entrenar")
    parser.add_argument("--min-leaf", type=int, default=20000)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--out", default="models")
    args = parser.parse_args()
    if not args.final and not args.test_from:
        sys.exit("Indica --test-from YYYY-MM-DD (validacion) o --final (produccion)")

    from sklearn.ensemble import HistGradientBoostingClassifier
    import joblib

    settings = load_config("config/settings.yaml")
    symbols = [p.symbol for p in settings.pairs]
    names = get_feature_names()
    t0 = time.time()
    data = build_dataset(symbols, args.horizon, args.threshold, args.step)
    print(f"Dataset: {len(data)} filas, {data['symbol'].nunique()} pares ({time.time() - t0:.0f}s)")

    if args.final:
        train, test = data, None
    else:
        split = int(datetime.strptime(args.test_from, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
        # Hueco de `horizon` minutos para que ningun label de train mire dentro de test
        train = data[data["timestamp"] < split - args.horizon * 60_000]
        test = data[data["timestamp"] >= split]
    print(f"Train: {len(train)}  Test: {0 if test is None else len(test)}")

    # Modelo chico y muy regularizado: con mas capacidad memoriza el periodo de
    # entrenamiento y falla en datos nuevos (verificado con validacion temporal).
    model = HistGradientBoostingClassifier(
        max_depth=3, min_samples_leaf=args.min_leaf, max_iter=args.iterations,
        learning_rate=0.05, l2_regularization=5.0, early_stopping=False, random_state=0,
    )
    model.fit(train[names].to_numpy(), train["label"].to_numpy())
    print(f"Entrenado en {time.time() - t0:.0f}s ({model.n_iter_} iteraciones)")

    metrics = {"train": evaluate(model, train, names, args.confidence)}
    if test is not None:
        metrics["test"] = evaluate(model, test, names, args.confidence)
    print(json.dumps(metrics, indent=2))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    meta = {
        "model_type": "HistGradientBoostingClassifier",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timeframe": "1m",
        "market": "futures",
        "symbols": symbols,
        "horizon_min": args.horizon,
        "threshold": args.threshold,
        "test_from": args.test_from,
        "final": args.final,
        "data_from": datetime.fromtimestamp(int(data["timestamp"].min()) / 1000, timezone.utc).isoformat(),
        "data_to": datetime.fromtimestamp(int(data["timestamp"].max()) / 1000, timezone.utc).isoformat(),
        "feature_names": names,
        "metrics": metrics,
    }
    (out / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Guardado en {out}/model.joblib (+ model_metadata.json)")


if __name__ == "__main__":
    main()
