"""Muestra el saldo completo: billetera spot, billetera de futuros USDⓈ-M y posiciones abiertas.

Uso (en el servidor):
    docker-compose exec cryptotrader python scripts/balance.py
"""

from __future__ import annotations

import asyncio

from src.core.config_loader import load_config
from src.core.markets import make_exchange

_STABLES = ("USDC", "USDT", "BUSD", "FDUSD")


async def _spot(config) -> None:
    exchange = make_exchange(config.exchange, "spot")
    try:
        await exchange.load_markets()
        balance = await exchange.fetch_balance()
        rows: list[tuple[str, float, float]] = []
        for asset, amount in (balance.get("total") or {}).items():
            amt = float(amount or 0)
            if amt <= 0:
                continue
            if asset in _STABLES:
                usd = amt
            else:
                try:
                    ticker = await exchange.fetch_ticker(f"{asset}/USDC")
                    usd = amt * float(ticker["last"])
                except Exception:
                    usd = 0.0
            rows.append((asset, amt, usd))

        print("\nBilletera SPOT")
        print("=" * 56)
        for asset, amt, usd in sorted(rows, key=lambda r: -r[2]):
            val = f"~${usd:,.2f}" if usd > 0 else "(sin par /USDC)"
            print(f"  {asset:8} {amt:<22} {val}")
        print(f"  Total: ~${sum(r[2] for r in rows):,.2f}")

        open_orders = await exchange.fetch_open_orders()
        if open_orders:
            print(f"\n  Ordenes abiertas en spot: {len(open_orders)}")
            for o in open_orders:
                print(f"    {o['symbol']:12} {o['type']:12} {o['side']:4} {o['amount']} trigger={o.get('triggerPrice')}")
    finally:
        await exchange.close()


async def _futures(config) -> None:
    exchange = make_exchange(config.exchange, "futures")
    try:
        await exchange.load_markets()
        balance = await exchange.fetch_balance()
        print("\nBilletera FUTUROS USDⓈ-M")
        print("=" * 56)
        any_balance = False
        for asset in ("USDC", "USDT"):
            info = balance.get(asset) or {}
            if info.get("total"):
                any_balance = True
                print(f"  {asset:6} total={info.get('total')}  libre={info.get('free')}  en uso={info.get('used')}")
        if not any_balance:
            print("  (vacia — transferi USDC desde spot para operar futuros)")

        positions = [p for p in await exchange.fetch_positions() if float(p.get("contracts") or 0) > 0]
        if positions:
            print("\n  Posiciones abiertas:")
            for p in positions:
                print(
                    f"    {p['symbol']:16} {p['side']:5} {p['contracts']} @ {p['entryPrice']} "
                    f"mark={p.get('markPrice')} pnl={p.get('unrealizedPnl')} "
                    f"lev={p.get('leverage')} liq={p.get('liquidationPrice')}"
                )
        else:
            print("  Sin posiciones abiertas")
    except Exception as exc:
        print(f"\nFUTUROS: no se pudo leer ({type(exc).__name__}: {exc})")
    finally:
        await exchange.close()


async def main() -> None:
    config = load_config("config/settings.yaml")
    await _spot(config)
    await _futures(config)
    print(f"\nModo del bot: {config.exchange.mode} · mercado: {config.trading.market}"
          + (f" · {config.trading.leverage}x" if config.trading.is_futures else ""))


if __name__ == "__main__":
    asyncio.run(main())
