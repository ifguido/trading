"""Helpers de mercado: simbolos spot <-> futuros y creacion de clientes ccxt.

Internamente todo el sistema usa simbolos estilo spot ("BTC/USDC"). Solo en el
borde con el exchange se traducen al simbolo del perpetuo USDC-M de Binance
("BTC/USDC:USDC") cuando el bot opera futuros. Asi estrategias, data store,
portfolio y base de datos no cambian entre spot y futuros.
"""

from __future__ import annotations

from typing import Any

from .config_loader import ExchangeConfig


def exchange_symbol(symbol: str, market: str) -> str:
    """Traduce un simbolo interno al simbolo que usa ccxt para el mercado dado."""
    if market == "futures" and ":" not in symbol:
        base, quote = symbol.split("/")
        return f"{base}/{quote}:{quote}"
    return symbol


def internal_symbol(symbol: str) -> str:
    """Traduce un simbolo de ccxt ("BTC/USDC:USDC") al simbolo interno ("BTC/USDC")."""
    return symbol.split(":")[0]


def quote_currency(symbol: str) -> str:
    """Moneda de cotizacion de un simbolo interno ("BTC/USDC" -> "USDC")."""
    return internal_symbol(symbol).split("/")[1]


def ccxt_options(exchange_config: ExchangeConfig, market: str) -> dict[str, Any]:
    """Opciones de ccxt para el mercado: defaultType define a que API van balance/ordenes."""
    options = dict(exchange_config.options or {})
    options["defaultType"] = "future" if market == "futures" else "spot"
    # fetch_open_orders sin simbolo es valido para nosotros (lo usan los scripts).
    options.setdefault("warnOnFetchOpenOrdersWithoutSymbol", False)
    return options


def make_exchange(
    exchange_config: ExchangeConfig,
    market: str,
    *,
    pro: bool = False,
    authenticated: bool = True,
) -> Any:
    """Crea un cliente ccxt (REST async o WebSocket pro) configurado para el mercado."""
    if pro:
        import ccxt.pro as ccxt_mod
    else:
        import ccxt.async_support as ccxt_mod

    exchange_cls = getattr(ccxt_mod, exchange_config.name)
    config: dict[str, Any] = {
        "enableRateLimit": exchange_config.rate_limit,
        "options": ccxt_options(exchange_config, market),
    }
    if authenticated:
        config["apiKey"] = exchange_config.api_key or None
        config["secret"] = exchange_config.api_secret or None
    exchange = exchange_cls(config)
    if exchange_config.sandbox:
        exchange.set_sandbox_mode(True)
    return exchange
