"""Do the chart indicators improve the model? Same walk-forward, with and without them."""
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jarvis import technicals as t
from jarvis.compare import periods
from jarvis.config import SIM_SESSIONS
from jarvis.features import FEATURES_V4
from jarvis.gate import compare_recipes
from jarvis.metrics import daily_scores, summarize
from jarvis.model import DEFAULT_RECIPE, Recipe
from jarvis.store import Store
from jarvis.walkforward import walk_forward
HERE = Path(__file__).parent
rows = pd.read_parquet(HERE / "rows.parquet"); store = Store(HERE / "data")
cal = pd.DatetimeIndex(sorted(rows["date"].unique()))
def feats(d):
    c = d["Close"]; f = pd.DataFrame(index=d.index)
    f["T_AVWAP"] = c / t.anchored_vwap(d) - 1
    f["T_EMA5_13"] = t.ema(c, 5) / t.ema(c, 13) - 1
    f["T_EMA5_8"] = t.ema(c, 5) / t.ema(c, 8) - 1
    f["T_EMA9_21"] = t.ema(c, 9) / t.ema(c, 21) - 1
    f["T_BB"] = t.bollinger_position(c)
    f["T_SMA50"] = c / t.sma(c, 50) - 1
    f["T_ST"] = t.supertrend(d); f["T_Cloud"] = t.cloud_position(d)
    w = t.resample(d, "weekly").iloc[:-1]          # closed weeks only
    if len(w):
        g = pd.DataFrame({"T_W_KAMA": t.kama(w["Close"]) / t.sma(w["Close"], 50) - 1, "T_W_RSI": t.rsi(w["Close"]),
                          "T_W_MACDV": t.macd_v(w), "T_W_EMA9_21": t.ema(w["Close"], 9) / t.ema(w["Close"], 21) - 1})
        f = f.join(g.reindex(d.index).ffill())
    return f
parts = []
for tk in rows.ticker.unique():
    f = feats(store.read_prices(tk)); f["ticker"] = tk; f["date"] = f.index; parts.append(f.reset_index(drop=True))
F = pd.concat(parts, ignore_index=True); names = [c for c in F if c.startswith("T_")]
rows = rows.merge(F, on=["ticker", "date"], how="left")
ok = rows["eligible_pit"].astype(bool)
rk = rows[names].where(ok).groupby(rows["date"]).rank(pct=True).add_suffix("_Rank"); rows = rows.join(rk)
raw, ranked = tuple(names), tuple(rk.columns); P = DEFAULT_RECIPE.params
recipes = {"champion": DEFAULT_RECIPE,
  "champion+chart": Recipe(params=P, features=DEFAULT_RECIPE.features + raw, target=DEFAULT_RECIPE.target),
  "v4_cs": Recipe(params=P, features=FEATURES_V4, target="cs_median"),
  "v4+chart": Recipe(params=P, features=FEATURES_V4 + ranked, target="cs_median"),
  "chart_only": Recipe(params=P, features=ranked, target="cs_median")}
sc, t0 = {}, time.time()
for n, r in recipes.items():
    wf = walk_forward(rows, r, cal, cal[-SIM_SESSIONS], cal[-1]).dropna(subset=["fwd_excess"])
    wf.to_parquet(HERE / f"wf_{n}.parquet"); sc[n] = daily_scores(wf); s = summarize(sc[n])
    print(f"{n:15s} top5 net {s['mean_top_excess']*100:+.2f}%  ic {s['mean_rank_ic']:.4f}  spread {s['mean_quintile_spread']*100:.2f}%  bottom5 {sc[n]['bottom_excess'].mean()*100:+.2f}%  hit {s['hit_rate']:.2f} ({time.time()-t0:.0f}s)", flush=True)
for a, b in (("champion", "champion+chart"), ("v4_cs", "v4+chart"), ("champion", "v4+chart")):
    v = compare_recipes(sc[a], sc[b]); d = sc[a].index[::5]
    x = lambda col: (sc[b][col] - sc[a][col]).loc[d].dropna()
    ts = {c: x(c).mean() / x(c).std() * np.sqrt(len(x(c))) for c in ("quintile_spread", "rank_ic", "top_excess", "bottom_excess")}
    per = {p: compare_recipes(periods(sc[a], cal)[p], periods(sc[b], cal)[p]) for p in ("earlier", "selection", "exam")}
    print(f"{b} vs {a}: spread {v['pick_diff']*100:+.2f}pp ic {v['rank_ic_diff']:+.4f} promote={v['promote']} | independent-day t:", {k: round(z, 2) for k, z in ts.items()},
          "|", " ".join(f"{p}:{q['pick_diff']*100:+.2f}pp/{q['rank_ic_diff']:+.3f}" for p, q in per.items()), flush=True)
