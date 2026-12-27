"""Ejecutor de ordenes reales en Binance (spot o futuros USDC-M) via ccxt.

Se suscribe a OrderEvent, envia la orden al exchange, confirma la ejecucion y
publica un FillEvent. Si la orden falla publica un OrderFailedEvent (antes los
errores solo quedaban en el log y nadie se enteraba).

Reglas de seguridad:
- Toda posicion nueva recibe un stop-loss en el exchange. En futuros, si el
  stop no se puede colocar, la posicion se cierra inmediatamente: nunca queda
  una posicion apalancada sin proteccion.
- En spot, el stop-loss bloquea las monedas; por eso antes de una venta de
  cierre se cancela el stop (y se vuelve a poner si la venta falla).
- En spot, una venta nunca pide mas que el saldo libre (la comision de la
  compra se descuenta en la moneda base).
- En futuros, los cierres son reduceOnly: jamas pueden abrir una posicion al reves.
"""

from __future__ import annotations

import asyncio
import logging
import random
import uuid
from decimal import Decimal, InvalidOperation
from typing import Any

import ccxt

from src.core.config_loader import ExchangeConfig
from src.core.event_bus import EventBus
from src.core.events import FillEvent, OrderEvent, OrderFailedEvent, OrderType, Side
from src.core.exceptions import ConfigError, OrderError
from src.core.markets import exchange_symbol, make_exchange

logger = logging.getLogger(__name__)

_MAX_RETRIES = 4
_INITIAL_DELAY = 0.5      # segundos antes del primer reintento
_MAX_DELAY = 8.0          # tope de espera entre reintentos
_FILL_POLL_ATTEMPTS = 10  # consultas para confirmar un fill de mercado
_FILL_POLL_DELAY = 0.5

_RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    ccxt.NetworkError,
    ccxt.RequestTimeout,
    ccxt.ExchangeNotAvailable,
    ccxt.DDoSProtection,
    ccxt.RateLimitExceeded,
)


def _to_decimal(value: Any) -> Decimal:
    if value is None:
        return Decimal(0)
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return Decimal(0)


def _short_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:16]}"


class OrderExecutor:
    """Envia ordenes al exchange real y gestiona los stop-loss de proteccion.

    Parametros
    ----------
    event_bus : EventBus
        Bus central de eventos.
    exchange_config : ExchangeConfig
        Credenciales y opciones del exchange.
    market : str
        "spot" o "futures".
    leverage : int
        Apalancamiento a configurar por simbolo (solo futures).
    margin_mode : str
        "isolated" o "cross" (solo futures).
    symbols : list[str]
        Simbolos internos que se van a operar (para configurar apalancamiento).
    """

    def __init__(
        self,
        event_bus: EventBus,
        exchange_config: ExchangeConfig,
        *,
        market: str = "spot",
        leverage: int = 1,
        margin_mode: str = "isolated",
        symbols: list[str] | None = None,
        max_retries: int = _MAX_RETRIES,
    ) -> None:
        self._event_bus = event_bus
        self._exchange_config = exchange_config
        self._market = market
        self._leverage = leverage
        self._margin_mode = margin_mode
        self._symbols = list(symbols or [])
        self._max_retries = max_retries

        self._exchange: Any = None
        self._running = False
        # Simbolos que se pueden operar (en futuros, los que se configuraron bien).
        self._tradeable: set[str] = set(self._symbols)
        # Stop-loss de proteccion conocido por simbolo interno: {"id", "client_id"}
        self._stops: dict[str, dict[str, str]] = {}
        # Un lock por simbolo para que abrir/cerrar/proteger no se pisen.
        self._locks: dict[str, asyncio.Lock] = {}

    # -- Ciclo de vida ------------------------------------------------------

    async def start(self) -> None:
        if self._running:
            return
        self._exchange = make_exchange(self._exchange_config, self._market)
        await self._exchange.load_markets()
        if self._market == "futures":
            await self._setup_futures()
        self._event_bus.subscribe(OrderEvent, self._handle_order_event, name="OrderExecutor")
        self._running = True
        logger.info(
            "OrderExecutor started (market=%s leverage=%sx margin=%s tradeable=%d)",
            self._market, self._leverage, self._margin_mode, len(self._tradeable),
        )

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._event_bus.unsubscribe(OrderEvent, self._handle_order_event)
        if self._exchange is not None:
            try:
                await self._exchange.close()
            except Exception:
                logger.exception("Error closing CCXT exchange")
            self._exchange = None
        logger.info("OrderExecutor stopped")

    @property
    def exchange(self) -> Any:
        """Cliente ccxt autenticado (lo reutiliza el reconciliador)."""
        return self._exchange

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def tradeable_symbols(self) -> set[str]:
        return set(self._tradeable)

    def _lock(self, symbol: str) -> asyncio.Lock:
        if symbol not in self._locks:
            self._locks[symbol] = asyncio.Lock()
        return self._locks[symbol]

    def _ex_symbol(self, symbol: str) -> str:
        return exchange_symbol(symbol, self._market)

    # -- Configuracion de futuros -------------------------------------------

    async def _setup_futures(self) -> None:
        """Modo one-way, margen y apalancamiento por simbolo.

        Si la cuenta esta en modo hedge y no se puede cambiar, se aborta: el
        bot asume una sola posicion neta por simbolo.
        """
        ex = self._exchange
        try:
            mode = await ex.fetch_position_mode(None, {"subType": "linear"})
            hedged = bool(mode.get("hedged"))
        except Exception as exc:
            logger.warning("Could not read futures position mode: %s", exc)
            hedged = False
        if hedged:
            try:
                await ex.set_position_mode(False)
                logger.info("Futures position mode switched to one-way")
            except Exception as exc:
                raise ConfigError(
                    "La cuenta de futuros esta en modo Hedge y no se pudo pasar a "
                    f"One-way (cerra posiciones/ordenes abiertas primero): {exc}"
                ) from exc

        # Configuracion actual de todos los simbolos en una llamada: solo se cambia lo
        # que difiere. Binance rechaza cambiar el margen si hay ordenes/posiciones
        # abiertas (-4067) aunque ya este en el modo pedido.
        current: dict[str, dict] = {}
        try:
            current = await ex.fetch_leverages(None, {"subType": "linear"})
        except Exception as exc:
            logger.warning("Could not read current futures leverage/margin config: %s", exc)

        tradeable: set[str] = set()
        for symbol in self._symbols:
            ex_sym = self._ex_symbol(symbol)
            if ex_sym not in ex.markets:
                logger.warning("No futures market for %s; it will not be traded", symbol)
                continue
            info = current.get(ex_sym) or {}
            if info.get("marginMode") != self._margin_mode:
                try:
                    await ex.set_margin_mode(self._margin_mode, ex_sym)
                except Exception as exc:
                    # -4046: "No need to change margin type" (ya estaba configurado)
                    if "4046" not in str(exc) and "No need to change" not in str(exc):
                        logger.error("set_margin_mode failed for %s: %s — not opening new positions",
                                     symbol, exc)
                        continue
            if info.get("longLeverage") != self._leverage:
                try:
                    await ex.set_leverage(self._leverage, ex_sym)
                except Exception as exc:
                    logger.error("set_leverage(%s) failed for %s: %s — not opening new positions",
                                 self._leverage, symbol, exc)
                    continue
            tradeable.add(symbol)
        self._tradeable = tradeable
        if not tradeable:
            raise ConfigError("Futures: ningun simbolo quedo configurado para operar")
        logger.info("Futures configured for %d symbols: %s", len(tradeable), ", ".join(sorted(tradeable)))

    # -- Manejo de OrderEvent -----------------------------------------------

    async def _handle_order_event(self, event: OrderEvent) -> None:
        if not self._running:
            await self._publish_failure(event, "executor not running")
            return
        logger.info(
            "Processing OrderEvent: %s %s %s qty=%s reduce_only=%s client_id=%s",
            event.order_type.value, event.side.value, event.symbol,
            event.quantity, event.reduce_only, event.client_order_id,
        )
        try:
            async with self._lock(event.symbol):
                if event.reduce_only:
                    await self._close(event)
                else:
                    await self._open(event)
        except Exception as exc:
            logger.error("Order %s %s %s FAILED: %s", event.side.value, event.symbol,
                         event.client_order_id, exc)
            await self._publish_failure(event, str(exc))

    async def _publish_failure(self, event: OrderEvent, reason: str) -> None:
        await self._event_bus.publish(OrderFailedEvent(
            symbol=event.symbol,
            side=event.side,
            quantity=event.quantity,
            reduce_only=event.reduce_only,
            reason=reason[:500],
            client_order_id=event.client_order_id,
            strategy_name=event.strategy_name,
        ))

    # -- Apertura -----------------------------------------------------------

    async def _open(self, event: OrderEvent) -> None:
        if event.symbol not in self._tradeable:
            raise OrderError(f"{event.symbol} is not tradeable on {self._market}")
        if event.order_type != OrderType.MARKET:
            raise OrderError(f"Unsupported order type for entries: {event.order_type}")

        ex_sym = self._ex_symbol(event.symbol)
        amount = self._amount(ex_sym, event.quantity)
        result = await self._create_with_retry(
            ex_sym, "market", event.side.value, amount, None,
            {"clientOrderId": event.client_order_id},
        )
        result = await self._confirm_fill(result, ex_sym)
        fill = self._build_fill_event(event, result, net_of_base_fee=(self._market == "spot"))
        await self._event_bus.publish(fill)
        logger.info("Opened %s %s qty=%s @ %s (exchange_id=%s)", event.side.value, event.symbol,
                    fill.quantity, fill.price, fill.exchange_order_id)

        if event.stop_loss is not None:
            position_side = event.side
            ok = await self._place_protective_stop(event.symbol, position_side, fill.quantity, event.stop_loss)
            if not ok and self._market == "futures":
                # Nunca dejar una posicion apalancada sin stop: cerrar ya.
                logger.critical("Stop-loss could not be placed for %s — closing position", event.symbol)
                close = OrderEvent(
                    symbol=event.symbol,
                    side=Side.SELL if event.side == Side.BUY else Side.BUY,
                    order_type=OrderType.MARKET,
                    quantity=fill.quantity,
                    reduce_only=True,
                    strategy_name="stop_loss_guard",
                )
                await self._close(close)

    # -- Cierre -------------------------------------------------------------

    async def _close(self, event: OrderEvent) -> None:
        ex_sym = self._ex_symbol(event.symbol)
        if self._market == "futures":
            amount = self._amount(ex_sym, event.quantity)
            result = await self._create_with_retry(
                ex_sym, "market", event.side.value, amount, None,
                {"clientOrderId": event.client_order_id, "reduceOnly": True},
            )
            result = await self._confirm_fill(result, ex_sym)
            fill = self._build_fill_event(event, result, net_of_base_fee=False)
            await self._event_bus.publish(fill)
            # La posicion se cerro: limpiar los stops que quedaron colgados.
            await self.cancel_protective_stops(event.symbol)
        else:
            # Spot: el stop bloquea el saldo. Cancelarlo antes de vender.
            previous_stop = await self._spot_cancel_stops(event.symbol)
            try:
                amount = await self._spot_sell_amount(event.symbol, event.quantity)
                result = await self._create_with_retry(
                    ex_sym, "market", event.side.value, amount, None,
                    {"clientOrderId": event.client_order_id},
                )
                result = await self._confirm_fill(result, ex_sym)
            except Exception:
                # La venta fallo: volver a proteger la posicion.
                if previous_stop is not None:
                    await self._place_protective_stop(
                        event.symbol, Side.BUY, previous_stop["amount"], previous_stop["price"],
                    )
                raise
            fill = self._build_fill_event(event, result, net_of_base_fee=False)
            # El tracker conoce la cantidad pedida; si vendimos menos por la comision,
            # informar la cantidad pedida para que la posicion quede cerrada.
            if fill.quantity < event.quantity:
                fill = FillEvent(
                    symbol=fill.symbol, side=fill.side, quantity=event.quantity,
                    price=fill.price, fee=fill.fee, fee_currency=fill.fee_currency,
                    exchange_order_id=fill.exchange_order_id,
                    client_order_id=fill.client_order_id, strategy_name=fill.strategy_name,
                )
            await self._event_bus.publish(fill)
        logger.info("Closed %s %s qty=%s @ %s", event.symbol, event.side.value,
                    fill.quantity, fill.price)

    async def _spot_sell_amount(self, symbol: str, requested: Decimal) -> float:
        """Cantidad a vender en spot: nunca mas que el saldo libre."""
        base = symbol.split("/")[0]
        balance = await self._exchange.fetch_balance()
        free = _to_decimal((balance.get(base) or {}).get("free"))
        qty = min(requested, free)
        if qty <= 0:
            raise OrderError(f"No free {base} balance to sell")
        return self._amount(symbol, qty)

    # -- Stop-loss de proteccion --------------------------------------------

    async def _place_protective_stop(
        self, symbol: str, position_side: Side, qty: Decimal, stop_price: Decimal,
    ) -> bool:
        """Coloca un stop-loss a mercado que cierra la posicion. True si quedo puesto."""
        ex_sym = self._ex_symbol(symbol)
        close_side = "sell" if position_side == Side.BUY else "buy"
        client_id = _short_id("sl-")
        params: dict[str, Any] = {"stopLossPrice": float(stop_price), "clientOrderId": client_id}
        if self._market == "futures":
            # reduceOnly: solo puede cerrar. MARK_PRICE: evita saltar por mechas del last price.
            params["reduceOnly"] = True
            params["workingType"] = "MARK_PRICE"
        try:
            amount = self._amount(ex_sym, qty)
            result = await self._retry(
                self._exchange.create_order, ex_sym, "market", close_side, amount, None, params,
            )
        except Exception as exc:
            logger.error("Failed to place stop-loss for %s @ %s: %s", symbol, stop_price, exc)
            await self._event_bus.publish(OrderFailedEvent(
                symbol=symbol, side=Side(close_side), quantity=qty, reduce_only=True,
                reason=f"stop-loss not placed: {exc}"[:500], client_order_id=client_id,
                strategy_name="stop_loss",
            ))
            return False
        self._stops[symbol] = {"id": str(result.get("id") or ""), "client_id": client_id,
                               "price": str(stop_price), "amount": str(amount)}
        logger.info("Stop-loss placed for %s: %s %s @ %s (id=%s)", symbol, close_side,
                    amount, stop_price, result.get("id"))
        return True

    async def cancel_protective_stops(self, symbol: str) -> None:
        """Cancela todos los stops del simbolo (futuros: ordenes algo/condicionales)."""
        ex_sym = self._ex_symbol(symbol)
        try:
            if self._market == "futures":
                await self._retry(self._exchange.cancel_all_orders, ex_sym, {"trigger": True})
            else:
                await self._spot_cancel_stops(symbol)
        except Exception as exc:
            if "No need" not in str(exc) and "-2011" not in str(exc):
                logger.warning("Could not cancel stops for %s: %s", symbol, exc)
        self._stops.pop(symbol, None)

    async def _spot_cancel_stops(self, symbol: str) -> dict[str, Any] | None:
        """Cancela las ordenes abiertas del simbolo en spot. Devuelve el stop cancelado."""
        cancelled: dict[str, Any] | None = None
        open_orders = await self._retry(self._exchange.fetch_open_orders, symbol)
        for order in open_orders:
            try:
                await self._retry(self._exchange.cancel_order, order["id"], symbol)
            except ccxt.OrderNotFound:
                continue
            trigger = order.get("triggerPrice") or order.get("stopPrice")
            if trigger and order.get("side") == "sell":
                cancelled = {"price": _to_decimal(trigger), "amount": _to_decimal(order.get("remaining") or order.get("amount"))}
            logger.info("Cancelled open order %s on %s before closing", order["id"], symbol)
        self._stops.pop(symbol, None)
        return cancelled

    async def has_protective_stop(self, symbol: str, position_side: Side) -> bool:
        """True si hay un stop de cierre abierto en el exchange para la posicion."""
        ex_sym = self._ex_symbol(symbol)
        close_side = "sell" if position_side == Side.BUY else "buy"
        params = {"trigger": True} if self._market == "futures" else {}
        orders = await self._retry(self._exchange.fetch_open_orders, ex_sym, None, None, params)
        return any(o.get("side") == close_side for o in orders)

    async def ensure_protective_stop(
        self, symbol: str, position_side: Side, qty: Decimal, stop_price: Decimal,
    ) -> bool:
        """Coloca el stop si la posicion no tiene uno. Usado por el reconciliador."""
        async with self._lock(symbol):
            if await self.has_protective_stop(symbol, position_side):
                return True
            logger.warning("Position %s %s had no stop-loss on the exchange — placing one @ %s",
                           symbol, position_side.value, stop_price)
            return await self._place_protective_stop(symbol, position_side, qty, stop_price)

    # -- Helpers de ordenes ---------------------------------------------------

    def _amount(self, ex_sym: str, qty: Decimal) -> float:
        """Redondea la cantidad al step del mercado. Falla si queda en cero."""
        amount = float(self._exchange.amount_to_precision(ex_sym, float(qty)))
        if amount <= 0:
            raise OrderError(f"Quantity {qty} is below the minimum step for {ex_sym}")
        return amount

    async def _create_with_retry(
        self, ex_sym: str, type_: str, side: str, amount: float, price: float | None,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """create_order con reintentos; antes de reintentar busca si la orden ya entro."""
        delay = _INITIAL_DELAY
        client_id = params.get("clientOrderId")
        for attempt in range(1, self._max_retries + 1):
            try:
                return await self._exchange.create_order(ex_sym, type_, side, amount, price, dict(params))
            except ccxt.InvalidOrder as exc:
                raise OrderError(str(exc)) from exc
            except _RETRYABLE_ERRORS as exc:
                if client_id:
                    existing = await self._find_by_client_id(ex_sym, client_id)
                    if existing is not None:
                        return existing
                if attempt == self._max_retries:
                    raise OrderError(f"Order failed after {attempt} attempts: {exc}") from exc
                sleep = delay + random.uniform(0, 0.5)
                logger.warning("Transient error placing order (%d/%d): %s — retry in %.1fs",
                               attempt, self._max_retries, exc, sleep)
                await asyncio.sleep(sleep)
                delay = min(delay * 2, _MAX_DELAY)
        raise OrderError("unreachable")

    async def _find_by_client_id(self, ex_sym: str, client_id: str) -> dict[str, Any] | None:
        try:
            return await self._exchange.fetch_order(None, ex_sym, {"clientOrderId": client_id})
        except Exception:
            return None

    async def _retry(self, func, *args, **kwargs) -> Any:
        delay = _INITIAL_DELAY
        for attempt in range(1, self._max_retries + 1):
            try:
                return await func(*args, **kwargs)
            except ccxt.InvalidOrder as exc:
                raise OrderError(str(exc)) from exc
            except _RETRYABLE_ERRORS as exc:
                if attempt == self._max_retries:
                    raise OrderError(f"Failed after {attempt} attempts: {exc}") from exc
                await asyncio.sleep(delay + random.uniform(0, 0.5))
                delay = min(delay * 2, _MAX_DELAY)
        raise OrderError("unreachable")

    async def _confirm_fill(self, order: dict[str, Any], ex_sym: str) -> dict[str, Any]:
        """Espera a que una orden de mercado figure ejecutada con precio promedio."""
        for _ in range(_FILL_POLL_ATTEMPTS):
            filled = _to_decimal(order.get("filled"))
            avg = _to_decimal(order.get("average"))
            if order.get("status") == "closed" and filled > 0 and avg > 0:
                return order
            if order.get("status") in ("canceled", "rejected", "expired") and filled <= 0:
                raise OrderError(f"Order {order.get('id')} ended as {order.get('status')}")
            await asyncio.sleep(_FILL_POLL_DELAY)
            try:
                order = await self._exchange.fetch_order(order["id"], ex_sym)
            except Exception as exc:
                logger.warning("fetch_order while confirming fill failed: %s", exc)
        filled = _to_decimal(order.get("filled"))
        if filled > 0 and (_to_decimal(order.get("average")) > 0 or _to_decimal(order.get("cost")) > 0):
            return order  # parcial/sin status final pero con datos utiles
        raise OrderError(f"Order {order.get('id')} not confirmed as filled (status={order.get('status')})")

    def _build_fill_event(
        self, order_event: OrderEvent, result: dict[str, Any], *, net_of_base_fee: bool,
    ) -> FillEvent:
        filled = _to_decimal(result.get("filled"))
        avg = _to_decimal(result.get("average"))
        if avg <= 0 and filled > 0:
            avg = _to_decimal(result.get("cost")) / filled
        fees = result.get("fees") or ([result["fee"]] if result.get("fee") else [])
        base = order_event.symbol.split("/")[0]
        fee_total = Decimal(0)
        fee_currency = ""
        base_fee = Decimal(0)
        for fee in fees:
            if not fee:
                continue
            cost = _to_decimal(fee.get("cost"))
            fee_total += cost
            fee_currency = fee.get("currency") or fee_currency
            if fee.get("currency") == base:
                base_fee += cost
        qty = filled if filled > 0 else order_event.quantity
        if net_of_base_fee and order_event.side == Side.BUY and base_fee > 0:
            # En spot la comision en moneda base reduce lo que realmente tenemos.
            qty -= base_fee
        return FillEvent(
            symbol=order_event.symbol,
            side=order_event.side,
            quantity=qty,
            price=avg,
            fee=fee_total,
            fee_currency=fee_currency,
            exchange_order_id=str(result.get("id") or ""),
            client_order_id=order_event.client_order_id,
            strategy_name=order_event.strategy_name,
        )

    # -- API usada por OrderManager -----------------------------------------

    async def cancel_order(self, exchange_order_id: str, symbol: str) -> dict[str, Any]:
        ex_sym = self._ex_symbol(symbol)
        try:
            return await self._retry(self._exchange.cancel_order, exchange_order_id, ex_sym)
        except ccxt.OrderNotFound:
            return {"id": exchange_order_id, "status": "not_found"}

    async def fetch_order_status(self, exchange_order_id: str, symbol: str) -> dict[str, Any]:
        return await self._retry(self._exchange.fetch_order, exchange_order_id, self._ex_symbol(symbol))
