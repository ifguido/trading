"""Backtest de la estrategia del bot con historial real de 1 minuto.

Compara variantes con las mismas reglas de riesgo del bot en vivo:
  tech     solo los 4 votos tecnicos
  legacy   tecnico + modelo viejo tal como llegaba en vivo (10 de 15 features en 0)
  model    tecnico + modelo nuevo (models/model.joblib entrenado por train_model.py)

Uso:
    python scripts/download_history.py --days 90
    python scripts/backtest.py --from 2026-11-27 --variants tech legacy model
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.download_history import load_history  # noqa: E402
from src.backtest.ai_votes import legacy_live_votes, model_votes  # noqa: E402
from src.backtest.engine import BacktestConfig, run_backtest, summarize, swing_signals  # noqa: E402
from src.core.config_loader import load_config  # noqa: E402


def _ts(date: str | None) -> int | None:
    if not date:
        return None
    return int(datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def config_from_settings(settings) -> BacktestConfig:
    r, t = settings.risk, settings.trading
    return BacktestConfig(
        leverage=t.leverage,
        allow_short=t.allow_short,
        risk_per_trade=float(r.risk_per_trade_pct or r.max_daily_loss_pct),
        stop_loss_pct=float(r.stop_loss_pct),
        trailing_pct=float(r.trailing_pct),
        max_position_pct=float(r.max_position_pct),
        max_positions=r.max_concurrent_positions,
        max_exposure=float(r.max_total_exposure_pct),
        max_daily_loss=float(r.max_daily_loss_pct),
        max_drawdown=float(r.max_drawdown_pct),
        min_confidence=min((p.min_confidence or 0.25) for p in settings.pairs),
        exit_mode="flip" if r.flip_on_opposite else "hold",
        ai_weight=float(settings.ai.config.get("ai_weight", 1.5)),
        ai_threshold=float(settings.ai.config.get("confidence_threshold", 0.4)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="date_from", help="YYYY-MM-DD inicio de la simulacion (UTC)")
    parser.add_argument("--to", dest="date_to", help="YYYY-MM-DD fin (UTC, exclusivo)")
    parser.add_argument("--variants", nargs="*", default=["tech", "legacy", "model"])
    parser.add_argument("--model", default="models/model.joblib")
    parser.add_argument("--legacy-model", default="models/legacy/model.joblib")
    parser.add_argument("--legacy-scaler", default="models/legacy/scaler.joblib")
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--equity", type=float, default=110.0)
    parser.add_argument("--exit-mode", choices=["flip", "hold"], default=None,
                        help="flip: la senal contraria da vuelta | hold: salir solo por stop/trailing")
    parser.add_argument("--signal-tf", type=int, default=1, help="minutos de las velas para decidir")
    parser.add_argument("--json", help="guardar resultados en este archivo")
    args = parser.parse_args()

    settings = load_config("config/settings.yaml")
    base_cfg = config_from_settings(settings)
    base_cfg.equity = args.equity
    if args.min_confidence is not None:
        base_cfg.min_confidence = args.min_confidence
    if args.exit_mode:
        base_cfg.exit_mode = args.exit_mode
    base_cfg.signal_timeframe = args.signal_tf

    start, end = _ts(args.date_from), _ts(args.date_to)
    warmup_ms = 300 * 60_000  # velas previas para que los indicadores esten listos
    data: dict[str, pd.DataFrame] = {}
    for pair in settings.pairs:
        df = load_history(pair.symbol)
        if df.empty:
            continue
        if start:
            df = df[df["timestamp"] >= start - warmup_ms]
        if end:
            df = df[df["timestamp"] < end]
        if len(df) > 500:
            data[pair.symbol] = df.reset_index(drop=True)
    if not data:
        sys.exit("No hay historial: corre scripts/download_history.py primero")

    import joblib

    results = {}
    for variant in args.variants:
        cfg = BacktestConfig(**{**base_cfg.__dict__})
        signals = {}
        for symbol, df in data.items():
            ai_dir = ai_conf = None
            if variant == "legacy":
                model = joblib.load(args.legacy_model)
                scaler = joblib.load(args.legacy_scaler) if Path(args.legacy_scaler).exists() else None
                ai_dir, ai_conf = legacy_live_votes(df, model, scaler)
            elif variant == "model":
                model = joblib.load(args.model)
                meta_path = Path(args.model).with_name("model_metadata.json")
                names = json.loads(meta_path.read_text()).get("feature_names") if meta_path.exists() else None
                ai_dir, ai_conf = model_votes(df, model, names)
            elif variant != "tech":
                sys.exit(f"variante desconocida: {variant}")
            emitted, _ = swing_signals(df, cfg, ai_dir, ai_conf)
            if start:
                emitted[df["timestamp"].to_numpy() < start] = 0  # sin operar en el precalentamiento
            signals[symbol] = emitted
        res = run_backtest(data, signals, cfg)
        summary = summarize(res)
        results[variant] = summary
        by_symbol: dict[str, float] = {}
        for t in res["trades"]:
            by_symbol[t.symbol] = by_symbol.get(t.symbol, 0.0) + t.pnl
        summary["pnl_by_symbol"] = {k: round(v, 2) for k, v in sorted(by_symbol.items(), key=lambda x: x[1])}

    days = next(iter(data.values()))
    first = datetime.fromtimestamp((start or int(days["timestamp"].iloc[0])) / 1000, timezone.utc)
    print(f"\nBacktest {len(data)} pares desde {first:%Y-%m-%d} · capital inicial {base_cfg.equity} USDC · "
          f"{base_cfg.leverage}x · min_conf {base_cfg.min_confidence} · salida {base_cfg.exit_mode} · "
          f"velas {base_cfg.signal_timeframe}m")
    keys = ["final_equity", "return_pct", "max_drawdown_pct", "trades", "trades_per_day", "win_rate_pct",
            "avg_win", "avg_loss", "profit_factor", "fees", "avg_hold_min", "dd_tripped"]
    print(f"{'':18}" + "".join(f"{v:>14}" for v in results))
    for k in keys:
        print(f"{k:18}" + "".join(f"{str(results[v][k]):>14}" for v in results))
    for v, s in results.items():
        print(f"\n[{v}] salidas: {s['exits']}  bloqueadas: {s['blocked']}")
        print(f"[{v}] PnL por par: {s['pnl_by_symbol']}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
