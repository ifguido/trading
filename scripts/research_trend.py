"""Seguimiento de tendencia y cobro de funding, 2020-2026, con costos y funding reales.

Reglas de libro, sin ajustar parametros:
  D20/10   Donchian diario: entra al romper el maximo/minimo de 20 dias, sale al romper el de 10
  SMA20/100 diario: largo si la media de 20 dias esta sobre la de 100, corto si esta abajo
  4h20/10  Donchian en velas de 4h (mas rapido, ~3 dias)
Cartera: las monedas disponibles en partes iguales, exposicion total 1x, rebalanceo continuo.
Costos: 0.05% comision + 0.02% deslizamiento por lado. Funding: largos pagan, cortos cobran.

Datos (API publica):
    python scripts/download_history.py --market spot --timeframe 4h --days 2700 --symbols BTC/USDT ETH/USDT ...
    python scripts/download_funding.py --days 2700 --quote USDT
Uso:
    python scripts/research_trend.py
Ojo: las 15 monedas son las que sobrevivieron hasta 2026 (sesgo de supervivencia: optimista).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from scripts.download_history import load_history
from scripts.download_funding import load_funding

COINS = ["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "AVAX", "DOGE", "LINK", "LTC", "TRX", "NEAR", "SUI", "ARB", "TIA"]
COST = 0.0005 + 0.0002
H4 = 4 * 3600 * 1000
START = pd.Timestamp("2020-01-01", tz="UTC")

C, H, L, F, avail = {}, {}, {}, {}, {}
for c in COINS:
    df = load_history(f"{c}/USDT", market="spot", timeframe="4h")
    idx = pd.to_datetime(df.timestamp, unit="ms", utc=True)
    C[c] = pd.Series(df.close.values, idx); H[c] = pd.Series(df.high.values, idx); L[c] = pd.Series(df.low.values, idx)
    f = load_funding(f"{c}/USDT")
    bar = ((f.timestamp.astype("int64") - 60_000) // H4) * H4
    F[c] = f.groupby(bar).rate.sum().rename(index=lambda t: pd.Timestamp(t, unit="ms", tz="UTC"))
C = pd.DataFrame(C).sort_index(); H = pd.DataFrame(H).reindex(C.index); L = pd.DataFrame(L).reindex(C.index)
F = pd.DataFrame(F).reindex(C.index).fillna(0.0)
first_funding = {c: load_funding(f"{c}/USDT").timestamp.min() for c in COINS}
AV = pd.DataFrame({c: C[c].notna() & (C.index >= pd.Timestamp(first_funding[c], unit="ms", tz="UTC")) for c in COINS})
R = C.pct_change(fill_method=None).fillna(0.0)

def donchian(close, high, low, n_in, n_out, short=True):
    up_in = high.rolling(n_in).max().shift(1); dn_in = low.rolling(n_in).min().shift(1)
    dn_out = low.rolling(n_out).min().shift(1); up_out = high.rolling(n_out).max().shift(1)
    pos, out = 0, np.zeros(len(close))
    cl, ui, di, do, uo = (x.to_numpy() for x in (close, up_in, dn_in, dn_out, up_out))
    for i in range(len(cl)):
        if np.isnan(cl[i]) or np.isnan(ui[i]):
            pos = 0
        else:
            if pos == 1 and cl[i] < do[i]: pos = 0
            if pos == -1 and cl[i] > uo[i]: pos = 0
            if pos == 0:
                if cl[i] > ui[i]: pos = 1
                elif short and cl[i] < di[i]: pos = -1
        out[i] = pos
    return pd.Series(out, close.index)

def daily(df, how):
    return getattr(df.resample("1D"), how)()

def to4h(sig_daily):
    # la senal del dia d se conoce al cierre (00:00 del dia d+1) y se aplica desde ahi
    return sig_daily.shift(1, freq="1D").reindex(C.index, method="ffill").fillna(0.0)

Dc, Dh, Dl = daily(C, "last"), daily(H, "max"), daily(L, "min")
def strat_d20(short):
    return to4h(pd.DataFrame({c: donchian(Dc[c], Dh[c], Dl[c], 20, 10, short) for c in COINS}))
def strat_sma(short):
    s = np.sign(Dc.rolling(20).mean() - Dc.rolling(100).mean())
    s = s if short else s.clip(lower=0)
    return to4h(s.fillna(0.0))
def strat_4h(short):
    return pd.DataFrame({c: donchian(C[c], H[c], L[c], 20, 10, short) for c in COINS}).shift(1).fillna(0.0)

def run(P, lev=1.0, cost_side=COST, funding=True):
    P = P.where(AV, 0.0)
    n = AV.sum(axis=1).replace(0, np.nan)
    w = AV.div(n, axis=0).fillna(0.0) * lev
    gross = w * P * R
    cost = w * (P - P.shift(1).fillna(0.0)).abs() * cost_side
    fund = w * P * F * (1.0 if funding else 0.0)
    pnl = (gross - cost - fund).sum(axis=1)
    pnl = pnl[pnl.index >= START]
    eq = (1 + pnl).cumprod()
    dd = (1 - eq / eq.cummax()).max()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    yearly = eq.resample("YE").last().pct_change()
    yearly.iloc[0] = eq.resample("YE").last().iloc[0] - 1
    g = gross[gross.index >= START]; Pp = P[P.index >= START]
    trades = int(((P != P.shift(1)) & (P != 0)).where(AV, False)[P.index >= START].sum().sum())
    return {
        "eq": eq, "yearly": yearly, "cagr": eq.iloc[-1] ** (1 / years) - 1, "dd": dd,
        "long": g.where(Pp > 0, 0).sum(axis=1).sum(), "short": g.where(Pp < 0, 0).sum(axis=1).sum(),
        "fund": -fund[fund.index >= START].sum(axis=1).sum(), "costs": cost[cost.index >= START].sum(axis=1).sum(),
        "trades": trades, "in_mkt": float((Pp.where(AV, 0) != 0).sum().sum() / AV[AV.index >= START].sum().sum()),
    }

ones = AV.astype(float)
variants = {
    "Comprar y mantener": ones,
    "Siempre vendido": -ones,
    "D20/10 largo+corto": strat_d20(True), "D20/10 solo largo": strat_d20(False),
    "SMA20/100 largo+corto": strat_sma(True), "SMA20/100 solo largo": strat_sma(False),
    "4h20/10 largo+corto": strat_4h(True), "4h20/10 solo largo": strat_4h(False),
}
res = {k: run(v) for k, v in variants.items()}
SPOT = 0.001 + 0.0002  # comision spot 0.1% + deslizamiento
res["D20/10 solo largo SPOT"] = run(variants["D20/10 solo largo"], cost_side=SPOT, funding=False)
res["SMA20/100 solo largo SPOT"] = run(variants["SMA20/100 solo largo"], cost_side=SPOT, funding=False)
res["4h20/10 solo largo SPOT"] = run(variants["4h20/10 solo largo"], cost_side=SPOT, funding=False)
res["Comprar y mantener SPOT"] = run(ones, cost_side=SPOT, funding=False)
yrs = sorted({y.year for r in res.values() for y in r["yearly"].index})
print(f"Periodo {START.date()} .. {C.index[-1].date()} · exposicion 1x · costos y funding incluidos\n")
hdr = f"{'':24}" + "".join(f"{y:>8}" for y in yrs) + f"{'anual':>8}{'maxDD':>8}{'oper':>7}{'en mkt':>8}"
print(hdr)
for k, r in res.items():
    ys = {y.year: v for y, v in r["yearly"].items()}
    print(f"{k:24}" + "".join(f"{100 * ys.get(y, np.nan):7.0f}%" for y in yrs)
          + f"{100 * r['cagr']:7.1f}%{100 * r['dd']:7.0f}%{r['trades']:7}{100 * r['in_mkt']:7.0f}%")
print("\nAporte (suma simple, en % del capital): largos / cortos / funding / costos")
for k in [k for k in res if k not in ("Comprar y mantener", "Siempre vendido", "Comprar y mantener SPOT")]:
    r = res[k]
    print(f"  {k:24} {100 * r['long']:7.0f}% {100 * r['short']:7.0f}% {100 * r['fund']:6.0f}% {-100 * r['costs']:6.0f}%")

print("\n== Cobrar funding: comprado en spot + vendido en perpetuo, siempre puesto ==")
fy = F[F.index >= START].where(AV).resample("YE").sum(min_count=1)
basket = fy.mean(axis=1)
print("funding anual promedio de la canasta (USDT):", " ".join(f"{y.year}:{100 * v:.1f}%" for y, v in basket.items()))
print("rendimiento sobre tu capital (1x: mitad spot, mitad garantia):", " ".join(f"{y.year}:{50 * v:.1f}%" for y, v in basket.items()))
last = F[F.index >= C.index[-1] - pd.Timedelta(days=365)].sum()
print("ultimos 12 meses por moneda (USDT):", " ".join(f"{c}:{100 * v:.1f}%" for c, v in last.sort_values(ascending=False).items()))

print("\n== Que tendria hoy D20/10 solo largo ==")
P = variants["D20/10 solo largo"].where(AV, 0.0)
print("posiciones al", P.index[-1].date(), ":", [c for c in COINS if P[c].iloc[-1] > 0] or "ninguna (todo en USDC)")
inmkt = (P[P.index >= pd.Timestamp("2026-01-01", tz="UTC")] > 0).sum(axis=1)
print("monedas compradas en 2026: promedio", round(float(inmkt.mean()), 1), "de", len(COINS), "· dias sin ninguna:", int((inmkt.resample("1D").max() == 0).sum()))
