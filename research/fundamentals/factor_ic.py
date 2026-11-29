import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, r"C:\Users\orkun\bist-jarvis"); sys.path.insert(0, str(Path(__file__).parent))
from jarvis.train import _prepare
from jarvis.features import RANKED_FEATURES
from fundamentals import FUND_FEATURES, RANK, add_fundamentals, statement_table
HERE = Path(__file__).parent
cache = HERE / "rows.parquet"
if cache.exists():
    rows = pd.read_parquet(cache); cal = pd.DatetimeIndex(sorted(rows["date"].unique()))
else:
    _, _, _, _, cal, rows, _ = _prepare(HERE / "data", None, None)
    rows = add_fundamentals(rows, statement_table(HERE / "raw"))
    rows.to_parquet(cache)
e = rows[rows["eligible_pit"].astype(bool) & rows["fwd_excess"].notna()]
# non-overlapping: every 5th session, so t-stats are not inflated by overlapping labels
days = sorted(e["date"].unique())[::5]
e = e[e["date"].isin(days)]
def ic(col, frame):
    s = frame.groupby("date").apply(lambda g: g[col].corr(g["fwd_excess"], method="spearman") if g[col].notna().sum() > 20 else np.nan).dropna()
    return s.mean(), s.mean() / s.std() * np.sqrt(len(s)), len(s)
recent = e[e["date"] >= cal[-250]]
cols = [n + RANK for n in FUND_FEATURES] + [c for c in RANKED_FEATURES]
print(f"{'feature':28s} {'IC all':>8s} {'t':>6s} {'n':>4s} | {'IC 250':>8s} {'t':>6s}")
for c in cols:
    a = ic(c, e); r = ic(c, recent)
    print(f"{c:28s} {a[0]:8.4f} {a[1]:6.2f} {a[2]:4d} | {r[0]:8.4f} {r[1]:6.2f}")
