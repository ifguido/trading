"""Notificaciones por Telegram (fills, ordenes fallidas, circuit breaker, alertas).

Usa la API HTTP de Telegram directamente con aiohttp (ya viene con ccxt), sin
depender de python-telegram-bot. Se activa solo si estan TELEGRAM_BOT_TOKEN y
TELEGRAM_CHAT_ID en el .env.

Los fills llegan via FillHandler.notify_fill; el resto por suscripcion al bus.
Las ordenes fallidas se agrupan para no inundar el chat (una por simbolo cada
10 minutos).
"""

from __future__ import annotations

import html
import logging
import time
from decimal import Decimal
from typing import Any

from src.core.event_bus import EventBus
from src.core.events import AlertEvent, FillEvent, OrderFailedEvent

logger = logging.getLogger(__name__)

_FAILURE_THROTTLE_S = 600


class TelegramNotifier:
    def __init__(self, event_bus: EventBus, bot_token: str = "", chat_id: str = "") -> None:
        self._event_bus = event_bus
        self._bot_token = bot_token
        self._chat_id = chat_id
        self._enabled = bool(bot_token and chat_id)
        self._session: Any = None
        self._last_failure: dict[str, float] = {}

        if self._enabled:
            from src.risk.circuit_breaker import RiskAlertEvent

            event_bus.subscribe(OrderFailedEvent, self._on_failed, name="TelegramNotifier.failed")
            event_bus.subscribe(AlertEvent, self._on_alert, name="TelegramNotifier.alert")
            event_bus.subscribe(RiskAlertEvent, self._on_risk, name="TelegramNotifier.risk")
            logger.info("TelegramNotifier enabled")
        else:
            logger.info("TelegramNotifier disabled (token or chat_id not configured)")

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def start(self) -> None:
        if not self._enabled:
            return
        import aiohttp

        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        await self.send_message("🤖 <b>CryptoTrader</b> arrancó.")

    async def stop(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def send_message(self, text: str) -> None:
        if not self._enabled or self._session is None:
            return
        url = f"https://api.telegram.org/bot{self._bot_token}/sendMessage"
        try:
            async with self._session.post(url, json={
                "chat_id": self._chat_id, "text": text, "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }) as resp:
                if resp.status != 200:
                    logger.warning("Telegram send failed: HTTP %s", resp.status)
        except Exception as exc:
            logger.warning("Telegram send failed: %s", exc)

    async def notify_fill(self, fill: FillEvent) -> None:
        if not self._enabled:
            return
        side = "COMPRA" if fill.side.value == "buy" else "VENTA"
        await self.send_message(
            f"<b>{side}</b> {html.escape(fill.symbol)}\n"
            f"{_fmt(fill.quantity)} @ {_fmt(fill.price)}\n"
            f"Motivo: {html.escape(fill.strategy_name or 'n/a')}"
        )

    async def notify_circuit_breaker(self, reason: str) -> None:
        await self.send_message(f"🛑 <b>CIRCUIT BREAKER</b>\n{html.escape(reason)}")

    async def notify_health(self, report: dict[str, Any]) -> None:
        if not self._enabled:
            return
        lines = ["<b>Health Check</b>"]
        for component, status in report.items():
            lines.append(f"  {html.escape(component)}: {'OK' if status is True else html.escape(f'FAIL ({status})')}")
        await self.send_message("\n".join(lines))

    async def _on_failed(self, event: OrderFailedEvent) -> None:
        key = f"{event.symbol}:{event.reduce_only}"
        now = time.time()
        if now - self._last_failure.get(key, 0) < _FAILURE_THROTTLE_S:
            return
        self._last_failure[key] = now
        kind = "CIERRE" if event.reduce_only else "apertura"
        await self.send_message(
            f"⚠️ <b>Orden de {kind} fallida</b> {html.escape(event.symbol)}\n{html.escape(event.reason[:400])}"
        )

    async def _on_alert(self, event: AlertEvent) -> None:
        icon = {"critical": "🛑", "warning": "⚠️"}.get(event.severity, "ℹ️")
        await self.send_message(f"{icon} <b>{html.escape(event.title)}</b>\n{html.escape(event.message)}")

    async def _on_risk(self, event: Any) -> None:
        await self.notify_circuit_breaker(event.message)


def _fmt(value: Decimal) -> str:
    text = f"{value:f}"
    return text.rstrip("0").rstrip(".") if "." in text else text
