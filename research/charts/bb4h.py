"""4-hour Bollinger: what followed closes outside the bands / band touches, eligible stocks only."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jarvis import technicals as t
HERE = Path(__file__).parent
panel = pd.read_parquet(HERE / "panel.parquet", columns=["date", "ticker", "fwd5", "fwd10", "D closes above upper BB"])
panel = panel[panel.date >= "2024-06-01"]; tk = panel.ticker.value_counts(); tk = sorted(tk[tk > 100].index)
print("tickers", len(tk), flush=True); out = []
for i in range(0, len(tk), 40):
    raw = yf.download([x + ".IS" for x in tk[i:i+40]], period="730d", interval="1h", auto_adjust=True, group_by="ticker", progress=False)
    for x in tk[i:i+40]:
        try: h = raw[x + ".IS"].dropna(subset=["Close"])
        except KeyError: continue
        if len(h) < 300: continue
        h.index = h.index.tz_convert("Europe/Istanbul").tz_localize(None)
        b = t.four_hour(h); p = t.bollinger_position(b["Close"]); last = p.groupby(p.index.normalize()).last()
        out.append(pd.DataFrame({"ticker": x, "date": last.index, "bb": last.values, "prev": last.shift(1).values}))
f = pd.concat(out); f.to_parquet(HERE / "bb4h.parquet"); m = panel.merge(f, on=["ticker", "date"])
print("rows", len(m), m.date.min().date())
for h in (5, 10):
    base = m.groupby("date")[f"fwd{h}"].transform("mean")
    for n, k in {"above upper": m.bb > 1, "below lower": m.bb < 0, "back inside from below": (m.prev < 0) & (m.bb >= 0), "upper half": (m.bb > .5) & (m.bb <= 1), "lower half": (m.bb <= .5) & (m.bb >= 0)}.items():
        q = m[k]; d = (q[f"fwd{h}"] - base[k]); day = d.groupby(q.date).mean().dropna(); ind = day.iloc[::h]
        print(f"{h}d 4h-BB {n:24s} n={k.sum():6d} gain {q[f'fwd{h}'].mean()*100:+.2f}% vs avg {d.mean()*100:+.2f}% (t {ind.mean()/ind.std()*np.sqrt(len(ind)):+.1f})")
