"""Pasa todo a USDC: vende las monedas de spot y/o cierra las posiciones de futuros.

Frena el bot antes de usarlo (desde el panel), si no puede volver a abrir posiciones.

Uso (en el servidor):
    docker-compose exec cryptotrader python scripts/liquidate.py             # dry-run spot
    docker-compose exec cryptotrader python scripts/liquidate.py --confirm   # vende spot
    docker-compose exec cryptotrader python scripts/liquidate.py --futures --confirm  # cierra futuros

En spot cancela primero las ordenes abiertas (los stop-loss bloquean el saldo).
En futuros cancela los stops y cierra cada posicion con una orden reduceOnly.
"""

from __future__ import annotations

import asyncio
import sys
from decimal import Decimal

from src.core.config_loader import load_config
from src.core.markets import make_exchange


async def liquidate_spot(config, confirm: bool) -> None:
    exchange = make_exchange(config.exchange, "spot")
    try:
        await exchange.load_markets()
        print(f"\nSPOT — {'MODO REAL (vende de verdad)' if confirm else 'DRY-RUN (no vende nada)'}")
        print("=" * 60)

        open_orders = await exchange.fetch_open_orders()
        if open_orders:
            print(f"  {len(open_orders)} orden(es) abierta(s) bloquean saldo:")
            for o in open_orders:
                print(f"    {o['symbol']} {o['type']} {o['side']} {o['amount']}")
                if confirm:
                    await exchange.cancel_order(o["id"], o["symbol"])
                    print("      cancelada")

        balance = await exchange.fetch_balance()
        plan: list[tuple[str, str, Decimal, float]] = []
        for pair in config.pairs:
            base = pair.symbol.split("/")[0]
            free = Decimal(str((balance.get(base) or {}).get("free") or 0))
            if free <= 0:
                continue
            try:
                ticker = await exchange.fetch_ticker(pair.symbol)
                price = float(ticker["last"])
            except Exception as exc:
                print(f"  {pair.symbol:12} ERROR ticker: {exc}")
                continue
            notional = float(free) * price
            market = exchange.market(pair.symbol)
            min_notional = float(((market.get("limits") or {}).get("cost") or {}).get("min") or 0)
            if notional < max(min_notional, 1.0):
                print(f"  {pair.symbol:12} {free} {base} ~${notional:.2f} -> polvo (debajo del minimo)")
                continue
            print(f"  {pair.symbol:12} VENDER {free} {base} ~${notional:.2f}")
            plan.append((pair.symbol, base, free, notional))

        print("=" * 60)
        print(f"Total estimado: ~${sum(p[3] for p in plan):.2f} en {len(plan)} venta(s)")
        if not confirm or not plan:
            if not confirm and plan:
                print("DRY-RUN: no se vendio nada. Corre con --confirm para vender.")
            return
        for symbol, base, qty, _ in plan:
            amount = float(exchange.amount_to_precision(symbol, float(qty)))
            order = await exchange.create_market_sell_order(symbol, amount)
            print(f"  {symbol}: vendido {order.get('filled') or amount} @ {order.get('average') or order.get('price')}")
    finally:
        await exchange.close()


async def liquidate_futures(config, confirm: bool) -> None:
    exchange = make_exchange(config.exchange, "futures")
    try:
        await exchange.load_markets()
        print(f"\nFUTUROS — {'MODO REAL (cierra de verdad)' if confirm else 'DRY-RUN (no cierra nada)'}")
        print("=" * 60)
        positions = [p for p in await exchange.fetch_positions() if float(p.get("contracts") or 0) > 0]
        if not positions:
            print("  Sin posiciones abiertas")
        for p in positions:
            side = "sell" if p["side"] == "long" else "buy"
            print(f"  {p['symbol']:16} {p['side']} {p['contracts']} pnl={p.get('unrealizedPnl')} -> {side} reduceOnly")
            if confirm:
                order = await exchange.create_order(
                    p["symbol"], "market", side, float(p["contracts"]), None, {"reduceOnly": True},
                )
                print(f"    cerrada: id={order.get('id')} avg={order.get('average')}")
        # Stops/ordenes condicionales colgadas de los simbolos operados
        for pair in config.pairs:
            symbol = f"{pair.symbol}:{pair.symbol.split('/')[1]}"
            if symbol not in exchange.markets:
                continue
            algo = await exchange.fetch_open_orders(symbol, None, None, {"trigger": True})
            if algo:
                print(f"  {symbol}: {len(algo)} stop(s) abiertos" + (" -> cancelando" if confirm else ""))
                if confirm:
                    await exchange.cancel_all_orders(symbol, {"trigger": True})
    finally:
        await exchange.close()


async def main() -> None:
    config = load_config("config/settings.yaml")
    if config.exchange.mode != "live":
        print(f"Exchange mode = {config.exchange.mode}, no es 'live'. Abortando.")
        return
    confirm = "--confirm" in sys.argv
    if "--futures" in sys.argv:
        await liquidate_futures(config, confirm)
    else:
        await liquidate_spot(config, confirm)


if __name__ == "__main__":
    asyncio.run(main())
