"""Equal-weight multi-factor ranking vs the champion, factors chosen before the test window."""
import json, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, r"C:\Users\orkun\bist-jarvis"); sys.path.insert(0, str(Path(__file__).parent))
from jarvis.config import HORIZON, SIM_SESSIONS, EMBARGO_SESSIONS
from jarvis.features import RANKED_FEATURES
from jarvis.gate import compare_recipes
from jarvis.metrics import daily_scores, summarize
from jarvis.model import DEFAULT_RECIPE
from jarvis.walkforward import walk_forward
from jarvis.compare import periods
from fundamentals import FUND_FEATURES, RANK

HERE = Path(__file__).parent
rows = pd.read_parquet(HERE / "rows.parquet")
cal = pd.DatetimeIndex(sorted(rows["date"].unique()))
start = cal[len(cal) - SIM_SESSIONS]
# Selection data: labels final before the test window starts (embargoed).
cut = cal[cal.searchsorted(start) - HORIZON - EMBARGO_SESSIONS]
e = rows[rows["eligible_pit"].astype(bool) & rows["fwd_excess"].notna() & (rows["date"] <= cut)]
days = sorted(e["date"].unique())[::5]
e = e[e["date"].isin(days)]
cands = [n + RANK for n in FUND_FEATURES] + list(RANKED_FEATURES)
chosen = {}
for c in cands:
    s = e.groupby("date").apply(lambda g: g[c].corr(g["fwd_excess"], method="spearman") if g[c].notna().sum() > 20 else np.nan).dropna()
    t = s.mean() / s.std() * np.sqrt(len(s))
    if abs(t) >= 2.5:
        chosen[c] = float(np.sign(s.mean()))
print("selection until", cut.date(), "chosen:", chosen, flush=True)

def composite(frame, factors):
    signed = sum((frame[c] if sgn > 0 else 1 - frame[c]).fillna(0.5) for c, sgn in factors.items())
    return signed / len(factors)

elig = rows[rows["eligible_pit"].astype(bool) & (rows["date"] >= start)]
base = elig[["date", "ticker", "fwd_excess", "fwd_excess_open", "VIX_Percentile"]].copy()
results = {}
variants = {
    "composite_all": chosen,
    "composite_fund": {c: s for c, s in chosen.items() if c.startswith("F_")},
    "composite_tech": {c: s for c, s in chosen.items() if not c.startswith("F_")},
}
scores = {}
for name, factors in variants.items():
    if not factors:
        continue
    pred = base.copy(); pred["prob"] = composite(elig, factors).to_numpy()
    scores[name] = daily_scores(pred.dropna(subset=["fwd_excess"]))
champ = walk_forward(rows, DEFAULT_RECIPE, cal, start, cal[-1])
scores["champion"] = daily_scores(champ.dropna(subset=["fwd_excess"]))
for name, sc in scores.items():
    s = summarize(sc)
    print(f"{name:15s} top_excess={s['mean_top_excess']:.5f} rank_ic={s['mean_rank_ic']:.4f} spread={s.get('mean_quintile_spread'):.5f} hit={s['hit_rate']:.3f} days={s['days']}", flush=True)
for name in variants:
    if name not in scores: continue
    v = compare_recipes(scores["champion"], scores[name])
    split_c, split_x = periods(scores["champion"], cal), periods(scores[name], cal)
    per = {p: compare_recipes(split_c[p], split_x[p]) for p in ("earlier", "selection", "exam")}
    print(f"verdict {name}: overall pick_diff={v['pick_diff']:.5f} p={v['p_pick']:.3f} ic_diff={v['rank_ic_diff']:.4f} p_ic={v['p_rank_ic']:.3f} promote={v['promote']} | " +
          " ".join(f"{p}:{per[p]['pick_diff']:+.4f}/{per[p]['rank_ic_diff']:+.3f}/{per[p]['promote']}" for p in per), flush=True)
