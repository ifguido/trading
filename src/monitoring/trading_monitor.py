"""Monitor operativo: junta errores y avisos para el dashboard.

Antes el bot podia estar "RUNNING" durante meses con todas las ordenes
rebotando y no habia forma de verlo sin leer los logs del servidor. Este
monitor guarda los ultimos errores de ordenes, alertas y estado del circuit
breaker para mostrarlos en el panel y en /live.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from src.core.event_bus import EventBus
from src.core.events import AlertEvent, FillEvent, OrderFailedEvent
from src.risk.circuit_breaker import RiskAlertEvent

_MAX_ITEMS = 50
_DAY = 86400


class TradingMonitor:
    def __init__(self, event_bus: EventBus) -> None:
        self._alerts: deque[dict[str, Any]] = deque(maxlen=_MAX_ITEMS)
        self._failure_times: deque[float] = deque(maxlen=1000)
        self._fill_times: deque[float] = deque(maxlen=1000)
        self.last_fill_ts: float = 0.0
        event_bus.subscribe(OrderFailedEvent, self._on_failed, name="TradingMonitor.failed")
        event_bus.subscribe(AlertEvent, self._on_alert, name="TradingMonitor.alert")
        event_bus.subscribe(RiskAlertEvent, self._on_risk, name="TradingMonitor.risk")
        event_bus.subscribe(FillEvent, self._on_fill, name="TradingMonitor.fill")

    def _add(self, severity: str, title: str, message: str, symbol: str = "") -> None:
        self._alerts.appendleft({
            "ts": time.time(), "severity": severity, "title": title,
            "message": message[:300], "symbol": symbol,
        })

    async def _on_failed(self, event: OrderFailedEvent) -> None:
        self._failure_times.append(time.time())
        kind = "cierre" if event.reduce_only else "apertura"
        self._add("error", f"Orden de {kind} fallida", event.reason, event.symbol)

    async def _on_alert(self, event: AlertEvent) -> None:
        self._add(event.severity, event.title, event.message, event.symbol)

    async def _on_risk(self, event: RiskAlertEvent) -> None:
        self._add("critical", "Circuit breaker", event.message)

    async def _on_fill(self, event: FillEvent) -> None:
        now = time.time()
        self._fill_times.append(now)
        self.last_fill_ts = now

    @staticmethod
    def _count_since(times: deque[float], seconds: float) -> int:
        cutoff = time.time() - seconds
        return sum(1 for t in times if t >= cutoff)

    def snapshot(self) -> dict[str, Any]:
        last_error = next((a for a in self._alerts if a["severity"] in ("error", "critical")), None)
        return {
            "failed_orders_24h": self._count_since(self._failure_times, _DAY),
            "fills_24h": self._count_since(self._fill_times, _DAY),
            "last_fill_age_s": round(time.time() - self.last_fill_ts) if self.last_fill_ts else None,
            "last_error": last_error,
            "alerts": list(self._alerts)[:20],
        }
