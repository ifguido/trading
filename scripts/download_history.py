"""Descarga velas historicas de Binance (API publica, sin key) para backtest y entrenamiento.

Guarda un CSV comprimido por simbolo en data/history/<mercado>/<timeframe>/.
Es incremental: si el archivo existe, solo baja lo que falta.

Uso:
    python scripts/download_history.py --days 90
    python scripts/download_history.py --days 365     # completa hacia atras lo que falta
    python scripts/download_history.py --days 30 --symbols BTC/USDC ETH/USDC --market spot
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core.config_loader import load_config  # noqa: E402
from src.core.markets import exchange_symbol, make_exchange  # noqa: E402

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
_BATCH = 1500  # maximo por request en futuros (en spot Binance devuelve hasta 1000)


def history_path(symbol: str, market: str = "futures", timeframe: str = "1m") -> Path:
    return Path("data/history") / market / timeframe / (symbol.replace("/", "_") + ".csv.gz")


def load_history(symbol: str, market: str = "futures", timeframe: str = "1m") -> pd.DataFrame:
    path = history_path(symbol, market, timeframe)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path)


async def _download_symbol(exchange, symbol: str, market: str, timeframe: str, days: int) -> int:
    path = history_path(symbol, market, timeframe)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_history(symbol, market, timeframe)
    start = int((time.time() - days * 86400) * 1000)
    now_ms = int(time.time() * 1000)
    tf_ms = int(exchange.parse_timeframe(timeframe) * 1000)  # duracion de una vela
    ex_sym = exchange_symbol(symbol, market)
    rows: list[list] = []

    async def fetch_range(since: int, until: int) -> None:
        while since < until:
            batch = await exchange.fetch_ohlcv(ex_sym, timeframe, since=since, limit=_BATCH)
            if not batch:
                break
            rows.extend(c for c in batch if c[0] < until)
            if batch[-1][0] >= until or len(batch) < 2:
                break
            since = batch[-1][0] + 1

    if existing.empty:
        await fetch_range(start, now_ms - tf_ms)
    else:
        first = int(existing["timestamp"].min())
        if first > start + tf_ms:
            # Completar hacia atras lo que falta (si el par existia en esa fecha)
            await fetch_range(start, first)
        await fetch_range(int(existing["timestamp"].max()) + 1, now_ms - tf_ms)
    new = pd.DataFrame(rows, columns=COLUMNS)
    df = pd.concat([existing, new], ignore_index=True) if not existing.empty else new
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    df = df[df["timestamp"] >= start]
    # La ultima vela puede estar abierta
    df = df[df["timestamp"] + tf_ms <= now_ms]
    df.to_csv(path, index=False, compression="gzip")
    return len(df)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--timeframe", default="1m")
    parser.add_argument("--market", default=None, help="spot | futures (por defecto el de settings)")
    parser.add_argument("--symbols", nargs="*", default=None)
    args = parser.parse_args()

    config = load_config("config/settings.yaml")
    market = args.market or config.trading.market
    exchange = make_exchange(config.exchange, market, authenticated=False)
    try:
        await exchange.load_markets()
        symbols = args.symbols or [p.symbol for p in config.pairs]
        symbols = [s for s in symbols if exchange_symbol(s, market) in exchange.markets]
        sem = asyncio.Semaphore(3)

        async def one(symbol: str) -> None:
            async with sem:
                t0 = time.time()
                try:
                    n = await _download_symbol(exchange, symbol, market, args.timeframe, args.days)
                    print(f"{symbol:12} {n:>8} velas  ({time.time() - t0:.0f}s)", flush=True)
                except Exception as exc:
                    print(f"{symbol:12} ERROR {type(exc).__name__}: {exc}", flush=True)

        await asyncio.gather(*(one(s) for s in symbols))
    finally:
        await exchange.close()


if __name__ == "__main__":
    asyncio.run(main())
