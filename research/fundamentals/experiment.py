"""Champion vs champion + fundamentals, same walk-forward and verdicts as jarvis.compare."""
import json, logging, sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, r"C:\Users\orkun\bist-jarvis")
sys.path.insert(0, str(Path(__file__).parent))
from jarvis.compare import compare
from jarvis.features import FEATURES_V4
from jarvis.model import Recipe
from jarvis.train import _clean, _prepare, load_recipe
from fundamentals import FUND_FEATURES, RANK, add_fundamentals, statement_table

logging.basicConfig(level=logging.WARNING)
HERE = Path(__file__).parent
data = HERE / "data"
t0 = time.time()
_, _, _, _, calendar, rows, _ = _prepare(data, None, None)
table = statement_table(HERE / "raw")
rows = add_fundamentals(rows, table)
ranked = tuple(name + RANK for name in FUND_FEATURES)
eligible = rows[rows["eligible_pit"].astype(bool) & (rows["date"] >= calendar[-250])]
coverage = {name: round(float(eligible[name].notna().mean()), 3) for name in ranked}
print("rows", len(rows), "statements", len(table), "coverage last 250:", coverage, flush=True)

champion = load_recipe(data)
variants = {
    "champion+fund": Recipe(params=champion.params, features=champion.features + ranked,
                            train_years=champion.train_years, target=champion.target),
    "v4+fund_cs": Recipe(params=champion.params, features=FEATURES_V4 + ranked,
                         train_years=champion.train_years, target="cs_median"),
}
which = sys.argv[1:] or list(variants)
results = {}
for name in which:
    result = compare(rows, calendar, champion, variants[name])
    results[name] = _clean(result)
    o = result["overall"]
    print(f"== {name} ({time.time() - t0:.0f}s)", flush=True)
    for k in ("champion", "challenger", "challenger_shuffled"):
        s = o[k]
        print(f"  {k:20s} top_excess={s.get('mean_top_excess')} rank_ic={s.get('mean_rank_ic')} "
              f"spread={s.get('mean_quintile_spread')} hit={s.get('hit_rate')}", flush=True)
    print("  overall verdict", {k: result["overall_verdict"].get(k) for k in ("pick_metric", "pick_diff", "p_pick", "rank_ic_diff", "p_rank_ic", "promote")}, flush=True)
    for period, p in result["periods"].items():
        v = p["verdict"]
        print(f"  {period:9s} days={p['challenger'].get('days')} pick_diff={v.get('pick_diff')} rank_ic_diff={v.get('rank_ic_diff')} promote={v.get('promote')}", flush=True)
(HERE / "result.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
