"""Chequeo de futuros contra Binance real, usando el mismo OrderExecutor del bot.

Sin argumentos solo LEE: saldo de futuros, modo de posicion y si se puede
configurar apalancamiento. Con --trade hace una prueba completa con la
posicion minima (cuesta unos centavos de comision):

  1. abre un LONG minimo con stop-loss,
  2. verifica que el stop quedo puesto en Binance,
  3. cierra con reduceOnly,
  4. verifica que no quedo posicion ni stops colgados.

Uso (en el servidor, con el bot frenado):
    docker-compose exec cryptotrader python scripts/futures_check.py
    docker-compose exec cryptotrader python scripts/futures_check.py --trade [--symbol DOGE/USDC]
"""

from __future__ import annotations

import asyncio
import sys
from decimal import ROUND_UP, Decimal

from src.core.config_loader import load_config
from src.core.event_bus import EventBus
from src.core.events import FillEvent, OrderEvent, OrderFailedEvent, OrderType, Side
from src.core.markets import exchange_symbol
from src.execution.order_executor import OrderExecutor


def _arg(name: str, default: str) -> str:
    if name in sys.argv:
        idx = sys.argv.index(name)
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return default


async def main() -> None:
    config = load_config("config/settings.yaml")
    symbol = _arg("--symbol", "DOGE/USDC")
    trade = "--trade" in sys.argv
    leverage = config.trading.leverage if config.trading.is_futures else 3

    bus = EventBus()
    fills: list[FillEvent] = []
    failures: list[OrderFailedEvent] = []

    async def on_fill(e: FillEvent) -> None:
        fills.append(e)

    async def on_fail(e: OrderFailedEvent) -> None:
        failures.append(e)

    bus.subscribe(FillEvent, on_fill)
    bus.subscribe(OrderFailedEvent, on_fail)

    executor = OrderExecutor(
        event_bus=bus,
        exchange_config=config.exchange,
        market="futures",
        leverage=leverage,
        margin_mode=config.trading.margin_mode,
        symbols=[symbol],
    )
    print(f"1) Conectando a futuros y configurando {symbol} ({leverage}x {config.trading.margin_mode})...")
    await executor.start()
    ex = executor.exchange
    ex_sym = exchange_symbol(symbol, "futures")
    try:
        balance = await ex.fetch_balance()
        usdc = balance.get("USDC") or {}
        print(f"   OK. Saldo futuros USDC: total={usdc.get('total')} libre={usdc.get('free')}")
        mode = await ex.fetch_position_mode(ex_sym)
        print(f"   Modo de posicion: {'Hedge' if mode.get('hedged') else 'One-way'}")

        if not trade:
            print("\nSolo lectura OK. Corre con --trade para la prueba completa de ordenes.")
            return

        market = ex.market(ex_sym)
        ticker = await ex.fetch_ticker(ex_sym)
        price = Decimal(str(ticker["last"]))
        min_cost = Decimal(str(((market.get("limits") or {}).get("cost") or {}).get("min") or 5))
        step = Decimal(str(market["precision"]["amount"]))
        qty = ((min_cost * Decimal("1.2")) / price / step).to_integral_value(rounding=ROUND_UP) * step
        stop = (price * Decimal("0.95")).quantize(Decimal(str(market["precision"]["price"])))
        print(f"\n2) Abriendo LONG {qty} {symbol} (~${qty * price:.2f}) con stop-loss en {stop}...")
        await bus.publish(OrderEvent(
            symbol=symbol, side=Side.BUY, order_type=OrderType.MARKET, quantity=qty,
            stop_loss=stop, strategy_name="futures_check",
        ))
        if failures:
            print(f"   FALLO: {failures[-1].reason}")
            return
        print(f"   OK. Fill: {fills[-1].quantity} @ {fills[-1].price}")

        print("3) Verificando el stop-loss en Binance...")
        has_stop = await executor.has_protective_stop(symbol, Side.BUY)
        print(f"   {'OK, stop puesto' if has_stop else 'FALLO: no hay stop'}")

        print("4) Cerrando con reduceOnly...")
        await bus.publish(OrderEvent(
            symbol=symbol, side=Side.SELL, order_type=OrderType.MARKET, quantity=fills[-1].quantity,
            reduce_only=True, strategy_name="futures_check",
        ))
        if failures:
            print(f"   FALLO: {failures[-1].reason}")
        else:
            print(f"   OK. Fill: {fills[-1].quantity} @ {fills[-1].price}")

        print("5) Verificando que no quede nada abierto...")
        positions = [p for p in await ex.fetch_positions([ex_sym]) if float(p.get("contracts") or 0) > 0]
        stops_left = await ex.fetch_open_orders(ex_sym, None, None, {"trigger": True})
        print(f"   Posiciones: {len(positions)}  Stops abiertos: {len(stops_left)}")
        ok = has_stop and not failures and not positions and not stops_left
        print("\nRESULTADO:", "TODO OK ✅" if ok else "HAY PROBLEMAS ❌")
    finally:
        await executor.stop()


if __name__ == "__main__":
    asyncio.run(main())
