"""Backtest de la SwingStrategy con las reglas de riesgo del bot en vivo.

Simula minuto a minuto, con velas de 1m, lo mismo que hace el bot:

- Senales: votos tecnicos (``technical_votes``, la misma funcion que usa el bot)
  + voto opcional de IA. Se emite cuando la confianza supera el minimo y la
  direccion cambia (como ``_last_signal`` en la estrategia).
- Entradas al cierre de la vela de la senal, con deslizamiento y comision taker.
- Tamano por riesgo (``risk_per_trade`` / distancia al stop), tope de margen por
  posicion x apalancamiento, maximo de posiciones, exposicion total y margen libre.
- Salidas: stop-loss fijo, trailing stop desde el mejor precio, o senal contraria
  (flip). Si en una vela se tocan ambos niveles, gana el mas cercano al precio.
- Circuit breaker: perdida diaria (incluye no realizado) y drawdown desde el pico.

Limitaciones conocidas: no simula funding (pagos cada 8h), ni el voto de
sentiment (no hay historico de ballenas), ni la diferencia mark price vs last.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.strategy.swing.votes import VoteParams, technical_votes


@dataclass
class BacktestConfig:
    equity: float = 110.0
    leverage: int = 3
    allow_short: bool = True
    risk_per_trade: float = 0.02
    stop_loss_pct: float = 0.02
    trailing_pct: float = 0.03
    max_position_pct: float = 0.30
    max_positions: int = 3
    max_exposure: float = 3.0
    max_daily_loss: float = 0.06
    max_drawdown: float = 0.18
    fee: float = 0.0005            # taker por lado
    slippage: float = 0.0002       # ordenes de mercado
    stop_slippage: float = 0.0005  # stops (salen a mercado al tocarse)
    min_confidence: float = 0.2
    ai_weight: float = 1.5
    ai_threshold: float = 0.4      # confianza minima del modelo para votar
    min_notional: dict[str, float] = field(default_factory=lambda: {"BTC/USDC": 50.0, "ETH/USDC": 20.0})
    signal_timeframe: int = 1      # minutos de las velas con las que se decide (1 = como hoy)
    exit_mode: str = "flip"        # flip: la senal contraria da vuelta | hold: salir solo por stop/trailing
    vote_params: VoteParams = field(default_factory=VoteParams)


@dataclass
class Trade:
    symbol: str
    side: int          # +1 long, -1 short
    entry_ts: int
    exit_ts: int
    entry: float
    exit: float
    qty: float
    pnl: float         # neto de comisiones
    fees: float
    reason: str


def swing_signals(
    df: pd.DataFrame,
    cfg: BacktestConfig,
    ai_direction: np.ndarray | None = None,
    ai_confidence: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Senales emitidas por vela (+1 long, -1 short/close, 0 nada) y su confianza.

    ``ai_direction``: +1/-1/0 por vela (0 = HOLD); ``ai_confidence``: prob. de la clase.
    """
    if cfg.signal_timeframe > 1:
        return _resampled_signals(df, cfg)
    votes = technical_votes(df, cfg.vote_params)
    bull = votes["bull"].to_numpy().copy()
    bear = votes["bear"].to_numpy().copy()
    total = np.full(len(df), 4.0)
    if ai_direction is not None and ai_confidence is not None and cfg.ai_weight > 0:
        active = (ai_direction != 0) & (ai_confidence >= cfg.ai_threshold)
        total = total + np.where(active, cfg.ai_weight, 0.0)
        bull = bull + np.where(active & (ai_direction > 0), cfg.ai_weight * ai_confidence, 0.0)
        bear = bear + np.where(active & (ai_direction < 0), cfg.ai_weight * ai_confidence, 0.0)
    net = bull - bear
    conf = np.abs(net) / total
    raw = np.where(votes["valid"].to_numpy() & (conf >= cfg.min_confidence), np.sign(net), 0.0).astype(int)

    # Solo se emite cuando cambia la direccion (la estrategia recuerda la ultima)
    emitted = np.zeros(len(df), dtype=int)
    last = 0
    for i in np.flatnonzero(raw):
        if raw[i] != last:
            emitted[i] = raw[i]
            last = raw[i]
    return emitted, conf


def _resampled_signals(df: pd.DataFrame, cfg: BacktestConfig) -> tuple[np.ndarray, np.ndarray]:
    """Senales con velas de N minutos, ubicadas en la vela de 1m que cierra cada bloque."""
    tf_ms = cfg.signal_timeframe * 60_000
    bucket = (df["timestamp"].to_numpy(dtype=np.int64) // tf_ms) * tf_ms
    g = df.assign(bucket=bucket).groupby("bucket", sort=True)
    agg = pd.DataFrame({
        "timestamp": g["timestamp"].first(),
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
        "last_idx": g.apply(lambda x: x.index[-1], include_groups=False),
        "complete": g.size() == cfg.signal_timeframe,
    }).reset_index(drop=True)
    sub = BacktestConfig(**{**cfg.__dict__, "signal_timeframe": 1})
    emitted_tf, conf_tf = swing_signals(agg, sub)
    emitted = np.zeros(len(df), dtype=int)
    conf = np.zeros(len(df))
    ok = agg["complete"].to_numpy()
    idx = agg["last_idx"].to_numpy(dtype=int)
    emitted[idx[ok]] = emitted_tf[ok]
    conf[idx[ok]] = conf_tf[ok]
    return emitted, conf


@dataclass
class _Position:
    side: int
    qty: float
    entry: float
    stop: float
    best: float
    entry_ts: int
    fees: float


def run_backtest(
    data: dict[str, pd.DataFrame],
    signals: dict[str, np.ndarray],
    cfg: BacktestConfig,
) -> dict:
    """Corre la simulacion de cartera sobre velas 1m alineadas por timestamp."""
    symbols = sorted(data)
    start = min(int(df["timestamp"].iloc[0]) for df in data.values())
    end = max(int(df["timestamp"].iloc[-1]) for df in data.values())
    index = np.arange(start, end + 60_000, 60_000, dtype=np.int64)
    T = len(index)

    def aligned(df: pd.DataFrame, values: np.ndarray, fill: float = np.nan) -> np.ndarray:
        out = np.full(T, fill)
        pos = ((df["timestamp"].to_numpy(dtype=np.int64) - start) // 60_000).astype(int)
        out[pos] = values
        return out

    o = {s: aligned(data[s], data[s]["open"].to_numpy(float)) for s in symbols}
    h = {s: aligned(data[s], data[s]["high"].to_numpy(float)) for s in symbols}
    lo = {s: aligned(data[s], data[s]["low"].to_numpy(float)) for s in symbols}
    c = {s: aligned(data[s], data[s]["close"].to_numpy(float)) for s in symbols}
    sig = {s: aligned(data[s], signals[s].astype(float), fill=0.0) for s in symbols}
    events = sorted((t, s) for s in symbols for t in np.flatnonzero(sig[s]))
    ev_i = 0

    balance = cfg.equity  # realizado neto de comisiones
    positions: dict[str, _Position] = {}
    last_close: dict[str, float] = {}
    trades: list[Trade] = []
    peak = cfg.equity
    day = -1
    day_start = cfg.equity
    daily_tripped = False
    dd_tripped = False
    dd_trip_ts: int | None = None
    min_equity = cfg.equity
    max_dd = 0.0
    equity_curve: list[tuple[int, float]] = []
    blocked = {"max_positions": 0, "exposure": 0, "margin": 0, "circuit_breaker": 0, "min_notional": 0}

    def close_position(s: str, price: float, ts: int, reason: str) -> None:
        nonlocal balance
        p = positions.pop(s)
        fee = p.qty * price * cfg.fee
        gross = (price - p.entry) * p.qty * p.side
        balance += gross - fee
        trades.append(Trade(s, p.side, p.entry_ts, ts, p.entry, price, p.qty,
                            gross - fee - p.fees, p.fees + fee, reason))

    def unrealized() -> float:
        return sum((last_close.get(s, p.entry) - p.entry) * p.qty * p.side for s, p in positions.items())

    for t in range(T):
        ts = int(index[t])
        # -- Stops y trailing sobre la vela t --
        for s in list(positions):
            bo, bh, bl = o[s][t], h[s][t], lo[s][t]
            if np.isnan(bo):
                continue
            p = positions[s]
            if p.side > 0:
                trail = p.best * (1 - cfg.trailing_pct)
                level = max(p.stop, trail)
                if bo <= level:
                    close_position(s, bo * (1 - cfg.stop_slippage), ts, "gap")
                    continue
                if bl <= level:
                    close_position(s, level * (1 - cfg.stop_slippage), ts,
                                   "stop" if level == p.stop else "trailing")
                    continue
                p.best = max(p.best, bh)
            else:
                trail = p.best * (1 + cfg.trailing_pct)
                level = min(p.stop, trail)
                if bo >= level:
                    close_position(s, bo * (1 + cfg.stop_slippage), ts, "gap")
                    continue
                if bh >= level:
                    close_position(s, level * (1 + cfg.stop_slippage), ts,
                                   "stop" if level == p.stop else "trailing")
                    continue
                p.best = min(p.best, bl)

        for s in symbols:
            if not np.isnan(c[s][t]):
                last_close[s] = c[s][t]

        # -- Equity, dia UTC y circuit breaker --
        equity = balance + unrealized()
        cur_day = ts // 86_400_000
        if cur_day != day:
            day, day_start, daily_tripped = cur_day, equity, False
        peak = max(peak, equity)
        dd = (peak - equity) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, dd)
        min_equity = min(min_equity, equity)
        if day_start > 0 and (day_start - equity) / day_start >= cfg.max_daily_loss:
            daily_tripped = True
        if dd >= cfg.max_drawdown and not dd_tripped:
            dd_tripped = True
            dd_trip_ts = ts
        if t % 60 == 0:
            equity_curve.append((ts, equity))

        # -- Senales al cierre de la vela t --
        while ev_i < len(events) and events[ev_i][0] == t:
            _, s = events[ev_i]
            ev_i += 1
            direction = int(sig[s][t])
            price = c[s][t]
            if np.isnan(price):
                continue
            p = positions.get(s)
            if p is not None and p.side == direction:
                continue
            if p is not None and cfg.exit_mode == "hold":
                continue
            if p is not None:
                close_position(s, price * (1 - cfg.slippage * p.side), ts, "flip")
            if direction < 0 and not cfg.allow_short:
                continue
            if daily_tripped or dd_tripped:
                blocked["circuit_breaker"] += 1
                continue
            if len(positions) >= cfg.max_positions:
                blocked["max_positions"] += 1
                continue
            equity = balance + unrealized()
            if equity <= 0:
                continue
            exposure = sum(last_close.get(x, q.entry) * q.qty for x, q in positions.items())
            if exposure / equity >= cfg.max_exposure:
                blocked["exposure"] += 1
                continue
            notional = min(equity * cfg.risk_per_trade / cfg.stop_loss_pct,
                           equity * cfg.max_position_pct * cfg.leverage)
            if notional < cfg.min_notional.get(s, 5.0):
                blocked["min_notional"] += 1
                continue
            used_margin = sum(q.entry * q.qty for q in positions.values()) / cfg.leverage
            if used_margin + notional / cfg.leverage > equity:
                blocked["margin"] += 1
                continue
            entry = price * (1 + cfg.slippage * direction)
            qty = notional / entry
            fee = notional * cfg.fee
            balance -= fee
            stop = price * (1 - cfg.stop_loss_pct * direction)
            positions[s] = _Position(direction, qty, entry, stop, entry, ts, fee)

    for s in list(positions):
        close_position(s, last_close[s], int(index[-1]), "end")
    final = balance
    return {
        "trades": trades,
        "final_equity": final,
        "return_pct": (final / cfg.equity - 1) * 100,
        "max_drawdown_pct": max_dd * 100,
        "min_equity": min_equity,
        "equity_curve": equity_curve,
        "blocked": blocked,
        "days": (end - start) / 86_400_000,
        "dd_tripped": dd_tripped,
        # Dias en que el bot pudo operar (hasta que salto el corte por drawdown)
        "active_days": ((dd_trip_ts or end) - start) / 86_400_000,
    }


def summarize(result: dict) -> dict:
    trades: list[Trade] = result["trades"]
    pnl = np.array([t.pnl for t in trades]) if trades else np.array([])
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    gross_win, gross_loss = wins.sum(), -losses.sum()
    reasons: dict[str, int] = {}
    for t in trades:
        reasons[t.reason] = reasons.get(t.reason, 0) + 1
    hold_min = np.mean([(t.exit_ts - t.entry_ts) / 60_000 for t in trades]) if trades else 0.0
    return {
        "final_equity": round(result["final_equity"], 2),
        "return_pct": round(result["return_pct"], 1),
        "max_drawdown_pct": round(result["max_drawdown_pct"], 1),
        "trades": len(trades),
        "trades_per_day": round(len(trades) / max(result["active_days"], 1e-9), 1),
        "active_days": round(result["active_days"], 1),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 1) if trades else 0.0,
        "avg_win": round(float(wins.mean()), 3) if len(wins) else 0.0,
        "avg_loss": round(float(losses.mean()), 3) if len(losses) else 0.0,
        "profit_factor": round(float(gross_win / gross_loss), 2) if gross_loss > 0 else float("inf"),
        "fees": round(sum(t.fees for t in trades), 2),
        "avg_hold_min": round(float(hold_min), 1),
        "exits": reasons,
        "blocked": result["blocked"],
        "dd_tripped": result["dd_tripped"],
    }
