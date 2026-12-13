"""Event study: what happened after each chart signal, entered at the next open."""
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jarvis.train import _prepare
from jarvis import technicals as t
HERE = Path(__file__).parent
DATA = HERE / "data"
as_of = sys.argv[1] if len(sys.argv) > 1 else None
t0 = time.time()
session, store, _, macro, cal, rows, _ = _prepare(DATA, pd.Timestamp(as_of) if as_of else None, None)
rows.to_parquet(HERE / "rows.parquet")
elig = rows[rows["eligible_pit"].astype(bool)][["date", "ticker"]]
print("session", session.date(), "tickers", rows.ticker.nunique(), "eligible rows", len(elig), f"{time.time()-t0:.0f}s", flush=True)

def signals(d):
    c = d["Close"]; out = {}
    def crosses(close, tag):
        e = {n: t.ema(close, n) for n in (5, 8, 9, 13, 21)}
        return {f"{tag} EMA5>EMA8": t.crossed_up(e[5], e[8]), f"{tag} EMA5>EMA13": t.crossed_up(e[5], e[13]),
                f"{tag} EMA9>EMA21": t.crossed_up(e[9], e[21])}
    out.update(crosses(c, "D"))
    st = t.supertrend(d); out["D Supertrend flips up"] = (st > 0) & (st.shift(1) < 0)
    out["D Supertrend up (state)"] = st > 0
    cl = t.cloud_position(d); out["D breaks above cloud"] = (cl > 0) & (cl.shift(1) <= 0) & cl.shift(1).notna()
    out["D above cloud (state)"] = cl > 0
    b = t.bollinger_position(c); out["D closes above upper BB"] = b > 1; out["D closes below lower BB"] = b < 0
    av = t.anchored_vwap(d); out["D crosses above AVWAP"] = t.crossed_up(c, av); out["D below AVWAP (state)"] = c < av
    for tf, tag in (("weekly", "W"), ("monthly", "M")):
        w = t.resample(d, tf)
        s = crosses(w["Close"], tag) if tag == "W" else {}
        k, m = t.kama(w["Close"]), t.sma(w["Close"], 50)
        gap = k / m - 1
        s[f"{tag} KAMA10 nears SMA50 from below"] = (gap < 0) & (gap > -0.05) & (gap > gap.shift(1))
        s[f"{tag} KAMA10 nears SMA50 from above"] = (gap > 0) & (gap < 0.05) & (gap < gap.shift(1))
        s[f"{tag} KAMA10>SMA50 cross"] = t.crossed_up(k, m)
        s[f"{tag} KAMA10 above SMA50 (state)"] = gap > 0
        r = t.rsi(w["Close"]); mv = t.macd_v(w)
        s[f"{tag} RSI>50 (state)"] = r > 50
        s[f"{tag} MACD-V>0 (state)"] = mv > 0
        closed = pd.Series(True, index=w.index); closed.iloc[-1] = False
        for n, v in s.items():
            v = v & closed
            out[n] = v.reindex(d.index, fill_value=False) if "state" not in n else v.reindex(d.index).ffill().fillna(False).astype(bool)
    return pd.DataFrame(out)

frames = []
for ticker in sorted(elig.ticker.unique()):
    d = store.read_prices(ticker); d = d[d.index <= session]
    if len(d) < 60: continue
    s = signals(d)
    entry = d["Open"].shift(-1)
    for h in (5, 10, 20):
        s[f"fwd{h}"] = (d["Close"].shift(-h) / entry - 1).clip(-.9, 3)
    s["ticker"] = ticker; s["date"] = d.index
    frames.append(s)
panel = pd.concat(frames, ignore_index=True).merge(elig, on=["date", "ticker"])
panel.to_parquet(HERE / "panel.parquet")
idx = macro["BIST100"]
print("panel", panel.shape, panel.date.min().date(), panel.date.max().date(), f"{time.time()-t0:.0f}s", flush=True)

def nw_t(x, lag):
    x = np.asarray(x, float); n = len(x); u = x - x.mean(); v = (u @ u) / n
    for k in range(1, min(lag, n - 1) + 1): v += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    return x.mean() / np.sqrt(max(v, 1e-12) / n)
names = [c for c in panel if not c.startswith("fwd") and c not in ("ticker", "date")]
print(f"{'signal':36s} {'n':>6s} | " + " | ".join(f"{h}d: gain  rise%  vs avg  (t)" for h in (5, 10, 20)))
def line(label, p):
    parts = []
    for h in (5, 10, 20):
        q = p.dropna(subset=[f"fwd{h}"]); base = all_means[h]
        day = q.groupby("date")[f"fwd{h}"].mean() - base; day = day.dropna()
        ex = (q[f"fwd{h}"] - q["date"].map(base)).mean()
        parts.append(f"{q[f'fwd{h}'].mean()*100:+5.2f}% {(q[f'fwd{h}']>0).mean():4.0%} {ex*100:+5.2f}% ({nw_t(day, h*2) if len(day)>20 else np.nan:+.1f})")
    print(f"{label:36s} {len(p):6d} | " + " | ".join(parts), flush=True)
all_means = {h: panel.groupby("date")[f"fwd{h}"].mean() for h in (5, 10, 20)}
line("ALL eligible", panel)
for n in names: line(n, panel[panel[n].astype(bool)])
half = panel.date.sort_values().iloc[len(panel)//2]
print("\n-- stability: first half vs second half, 10d vs avg --", half.date())
for n in names:
    p = panel[panel[n].astype(bool)].dropna(subset=["fwd10"]); ex = p["fwd10"] - p["date"].map(all_means[10])
    print(f"{n:36s} {ex[p.date<half].mean()*100:+.2f}%  {ex[p.date>=half].mean()*100:+.2f}%")
