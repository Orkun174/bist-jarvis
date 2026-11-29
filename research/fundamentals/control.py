"""Is the gain from the fundamentals or from v4 + cs_median? Walk both forward and compare."""
import sys, warnings, time; warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd
sys.path.insert(0, r"C:\Users\orkun\bist-jarvis"); sys.path.insert(0, str(Path(__file__).parent))
from jarvis.config import SIM_SESSIONS
from jarvis.features import FEATURES_V4
from jarvis.gate import compare_recipes
from jarvis.metrics import daily_scores, summarize
from jarvis.model import DEFAULT_RECIPE, Recipe
from jarvis.walkforward import walk_forward
from jarvis.compare import periods
from fundamentals import FUND_FEATURES, RANK

HERE = Path(__file__).parent
rows = pd.read_parquet(HERE / "rows.parquet")
cal = pd.DatetimeIndex(sorted(rows["date"].unique()))
start = cal[len(cal) - SIM_SESSIONS]
fund = tuple(n + RANK for n in FUND_FEATURES)
P = DEFAULT_RECIPE.params
recipes = {
    "v4_cs": Recipe(params=P, features=FEATURES_V4, target="cs_median"),
    "v4fund_cs": Recipe(params=P, features=FEATURES_V4 + fund, target="cs_median"),
    "fund_only_cs": Recipe(params=P, features=fund, target="cs_median"),
}
scores = {}
t0 = time.time()
for name, r in recipes.items():
    wf = walk_forward(rows, r, cal, start, cal[-1])
    wf.to_parquet(HERE / f"wf_{name}.parquet")
    scores[name] = daily_scores(wf.dropna(subset=["fwd_excess"]))
    s = summarize(scores[name])
    print(f"{name:13s} ({time.time()-t0:.0f}s) top_excess={s['mean_top_excess']:.5f} rank_ic={s['mean_rank_ic']:.4f} spread={s.get('mean_quintile_spread'):.5f} hit={s['hit_rate']:.3f}", flush=True)
def verdict(a, b):
    v = compare_recipes(scores[a], scores[b])
    pa, pb = periods(scores[a], cal), periods(scores[b], cal)
    per = {p: compare_recipes(pa[p], pb[p]) for p in ("earlier", "selection", "exam")}
    print(f"{b} vs {a}: pick_diff={v['pick_diff']:+.5f} p={v['p_pick']:.3f} ic_diff={v['rank_ic_diff']:+.4f} p_ic={v['p_rank_ic']:.3f} promote={v['promote']} | " +
          " ".join(f"{p}:{per[p]['pick_diff']:+.4f}/{per[p]['rank_ic_diff']:+.3f}" for p in per), flush=True)
verdict("v4_cs", "v4fund_cs")
