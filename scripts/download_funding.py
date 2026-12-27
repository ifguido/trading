"""Descarga el historial de funding de perpetuos de Binance (API publica, sin key).

Guarda un CSV comprimido por simbolo en data/history/funding/<QUOTE>/.

Uso:
    python scripts/download_funding.py --days 365                      # pares de settings (USDC)
    python scripts/download_funding.py --days 2600 --quote USDT        # mismas monedas, perpetuos USDT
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


def funding_path(symbol: str) -> Path:
    quote = symbol.split("/")[1]
    return Path("data/history/funding") / quote / (symbol.replace("/", "_") + ".csv.gz")


def load_funding(symbol: str) -> pd.DataFrame:
    path = funding_path(symbol)
    if not path.exists():
        return pd.DataFrame(columns=["timestamp", "rate"])
    return pd.read_csv(path)


async def _download(exchange, symbol: str, days: int) -> int:
    ex_sym = exchange_symbol(symbol, "futures")
    since = int((time.time() - days * 86400) * 1000)
    rows: list[dict] = []
    while True:
        batch = await exchange.fetch_funding_rate_history(ex_sym, since=since, limit=1000)
        if not batch:
            break
        rows += [{"timestamp": b["timestamp"], "rate": b["fundingRate"]} for b in batch]
        since = batch[-1]["timestamp"] + 1
        if len(batch) < 1000:
            break
    df = pd.DataFrame(rows, columns=["timestamp", "rate"]).drop_duplicates("timestamp").sort_values("timestamp")
    path = funding_path(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip")
    return len(df)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--quote", default=None, help="USDC, USDT... (por defecto el de cada par)")
    args = parser.parse_args()
    config = load_config("config/settings.yaml")
    exchange = make_exchange(config.exchange, "futures", authenticated=False)
    try:
        await exchange.load_markets()
        symbols = [p.symbol for p in config.pairs]
        if args.quote:
            symbols = [s.split("/")[0] + "/" + args.quote for s in symbols]
        for s in symbols:
            if exchange_symbol(s, "futures") not in exchange.markets:
                print(f"{s:12} sin perpetuo")
                continue
            print(f"{s:12} {await _download(exchange, s, args.days):>6} registros", flush=True)
    finally:
        await exchange.close()


if __name__ == "__main__":
    asyncio.run(main())
