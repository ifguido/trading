"""Public read-only API — no authentication required."""

from __future__ import annotations

from fastapi import APIRouter

from src.web.dependencies import get_engine_manager
from src.web.engine_manager import EngineState
from src.web.schemas import PortfolioResponse, TradeRow

router = APIRouter(prefix="/api/public", tags=["public"])


@router.get("/status")
async def public_status() -> dict:
    mgr = get_engine_manager()
    result: dict = {
        "state": mgr.state.value,
        "uptime_seconds": mgr.uptime,
        "error": mgr.last_error,
    }
    if mgr.engine is not None and hasattr(mgr.engine, "status"):
        try:
            health = mgr.engine.status()
        except Exception:
            health = {}
        # Version publica: sin lista de pares ni detalles internos de mas.
        result["health"] = {
            k: health.get(k) for k in (
                "mode", "market", "leverage", "allow_short", "circuit_breaker",
                "pending_closes", "failed_orders_24h", "fills_24h", "last_fill_age_s",
                "last_error", "reconciler",
            )
        }
        result["health"]["alerts"] = (health.get("alerts") or [])[:10]
    return result


@router.get("/portfolio", response_model=PortfolioResponse)
async def public_portfolio() -> PortfolioResponse:
    mgr = get_engine_manager()
    if mgr.state != EngineState.RUNNING or mgr.engine is None:
        return PortfolioResponse()

    tracker = mgr.engine._portfolio_tracker
    if tracker is None:
        return PortfolioResponse()

    positions = []
    for symbol, pos in tracker.positions.items():
        positions.append({
            "symbol": pos.symbol,
            "side": pos.side.value,
            "qty": float(pos.qty),
            "entry_price": float(pos.entry_price),
            "current_price": float(pos.current_price),
            "unrealized_pnl": float(pos.unrealized_pnl),
        })

    total_unrealized = sum(
        float(pos.unrealized_pnl) for pos in tracker.positions.values()
    )

    return PortfolioResponse(
        equity=float(tracker.get_total_equity()),
        realized_pnl=float(tracker.realized_pnl),
        unrealized_pnl=total_unrealized,
        exposure=float(tracker.get_total_exposure()),
        positions=positions,
    )


@router.get("/trades", response_model=list[TradeRow])
async def public_trades() -> list[TradeRow]:
    mgr = get_engine_manager()
    if mgr.state != EngineState.RUNNING or mgr.engine is None:
        return []

    repo = mgr.engine._repository
    if repo is None:
        return []

    trades = await repo.get_all_trades(limit=10)
    return [
        TradeRow(
            id=t.id,
            symbol=t.symbol,
            side=t.side,
            quantity=float(t.quantity),
            price=float(t.price),
            fee=float(t.fee),
            strategy=t.strategy_name,
            executed_at=t.executed_at.isoformat() if t.executed_at else "",
        )
        for t in trades
    ]
