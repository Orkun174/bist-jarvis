"""Does KAP disclosure data improve the model? Factor ICs, then walk-forward A/B tests."""
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, r"C:\Users\orkun\bist-jarvis"); sys.path.insert(0, str(HERE))
from jarvis.compare import periods
from jarvis.config import SIM_SESSIONS
from jarvis.features import FEATURES_V4
from jarvis.gate import compare_recipes
from jarvis.metrics import daily_scores, summarize
from jarvis.model import DEFAULT_RECIPE, Recipe
from jarvis.walkforward import walk_forward
from kap import KAP_FEATURES, add_kap, load_events

FUND = HERE.parent / "fund"
cache = HERE / "rows_kap.parquet"
rows = pd.read_parquet(FUND / "rows.parquet")
cal = pd.DatetimeIndex(sorted(rows["date"].unique()))
if cache.exists():
    rows = pd.read_parquet(cache)
else:
    events = load_events(HERE / "raw")
    print("events", len(events), events["event"].value_counts().to_dict(), flush=True)
    rows = add_kap(rows, events, cal)
    rows.to_parquet(cache)
KAP = tuple(KAP_FEATURES)

# 1) factor ICs on non-overlapping days (every 5th session), eligible stocks only
e = rows[rows["eligible_pit"].astype(bool) & rows["fwd_excess"].notna()]
e = e[e["date"].isin(sorted(e["date"].unique())[::5])]
print(f"{'feature':16s} {'share>0':>8s} {'IC':>8s} {'t':>6s} {'ex_on':>8s} {'ex_off':>8s} {'diff t':>7s}")
for c in KAP:
    def ic(g):
        return g[c].corr(g["fwd_excess"], method="spearman") if g[c].nunique() > 1 else np.nan
    s = e.groupby("date").apply(ic).dropna()
    on = e[e[c] > 0].groupby("date")["fwd_excess"].mean()
    off = e[e[c] == 0].groupby("date")["fwd_excess"].mean()
    d = (on - off).dropna()
    print(f"{c:16s} {float((e[c] > 0).mean()):8.3f} {s.mean():8.4f} {s.mean() / s.std() * np.sqrt(len(s)):6.2f} "
          f"{on.mean():8.4f} {off.mean():8.4f} {d.mean() / d.std() * np.sqrt(len(d)):7.2f}", flush=True)
if "ic" in sys.argv:
    sys.exit()

# 2) walk-forward A/B on the last SIM_SESSIONS sessions
start = cal[len(cal) - SIM_SESSIONS]
P = DEFAULT_RECIPE.params
recipes = {
    "champion": DEFAULT_RECIPE,
    "champion+kap": Recipe(params=P, features=DEFAULT_RECIPE.features + KAP, target=DEFAULT_RECIPE.target),
    "v4_cs": Recipe(params=P, features=FEATURES_V4, target="cs_median"),
    "v4kap_cs": Recipe(params=P, features=FEATURES_V4 + KAP, target="cs_median"),
}
scores, t0 = {}, time.time()
for name, r in recipes.items():
    path = HERE / f"wf_{name}.parquet"
    reuse = FUND / f"wf_{name}.parquet"
    if path.exists():
        wf = pd.read_parquet(path)
    elif reuse.exists():
        wf = pd.read_parquet(reuse)
    else:
        wf = walk_forward(rows, r, cal, start, cal[-1])
        wf.to_parquet(path)
    wf = wf.dropna(subset=["fwd_excess"])
    scores[name] = daily_scores(wf)  # top 10 (config TOP_N)
    s, s5 = summarize(scores[name]), summarize(daily_scores(wf, top_n=5))
    print(f"{name:13s} ({time.time() - t0:.0f}s) top10={s['mean_top_excess']:+.5f} hit10={s['hit_rate']:.3f} "
          f"top5={s5['mean_top_excess']:+.5f} ic={s['mean_rank_ic']:.4f} spread={s.get('mean_quintile_spread'):.5f}",
          flush=True)


def verdict(a, b):
    v = compare_recipes(scores[a], scores[b])
    pa, pb = periods(scores[a], cal), periods(scores[b], cal)
    per = {p: compare_recipes(pa[p], pb[p]) for p in ("earlier", "selection", "exam")}
    # non-overlapping days only (every 5th), so the bootstrap is not fooled by overlapping labels
    days = scores[a].index[::5]
    nv = compare_recipes(scores[a].loc[days], scores[b].loc[days])
    top = (scores[b]["top_excess"] - scores[a]["top_excess"]).loc[days]
    print(f"{b} vs {a}: pick({v['pick_metric']})={v['pick_diff']:+.5f} p={v['p_pick']:.3f} "
          f"ic_diff={v['rank_ic_diff']:+.4f} p_ic={v['p_rank_ic']:.3f} promote={v['promote']} | "
          + " ".join(f"{p}:{per[p]['pick_diff']:+.4f}/{per[p]['rank_ic_diff']:+.3f}" for p in per)
          + f" | non-overlap p_pick={nv['p_pick']:.2f} p_ic={nv['p_rank_ic']:.2f} top10 diff={top.mean():+.4f}"
          f" (t={top.mean() / top.std() * np.sqrt(len(top)):.2f})", flush=True)


verdict("champion", "champion+kap")
verdict("v4_cs", "v4kap_cs")
verdict("champion", "v4kap_cs")
