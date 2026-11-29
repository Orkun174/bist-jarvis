"""Point-in-time fundamental features from İş Yatırım quarterly statements.

Income items (3C sales, 3Z net profit to parent) are cumulative within the
year; they are turned into trailing-twelve-month (TTM) sums. A statement is
treated as known only AVAILABLE_DAYS after its period end (KAP deadlines are
60-70 days; this errs late), so no row sees a statement before it was public.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

AVAILABLE_DAYS = 76
FUND_FEATURES = ("F_EP", "F_BP", "F_ROE", "F_NP_Growth", "F_Sales_Growth", "F_Net_Margin",
                 "F_Leverage", "F_Current_Ratio", "F_ROA")
RANK = "_Rank"


def _quarterly(raw: dict) -> pd.DataFrame:
    items = raw["items"]
    if raw["group"] == "UFRS" and "2OA" not in items:   # insurers: different layout, skip
        return pd.DataFrame()
    periods = sorted({k for series in items.values() for k in series},
                     key=lambda k: (int(k.split("/")[0]), int(k.split("/")[1])))
    frame = pd.DataFrame(index=periods)
    for code, series in items.items():
        frame[code] = pd.Series(series)
    frame["year"] = [int(k.split("/")[0]) for k in frame.index]
    frame["month"] = [int(k.split("/")[1]) for k in frame.index]
    frame["bank"] = raw["group"] == "UFRS"
    return frame.reset_index(drop=True)


def _ttm(frame: pd.DataFrame, code: str) -> pd.Series:
    if code not in frame:
        return pd.Series(np.nan, index=frame.index)
    ytd = frame.set_index(["year", "month"])[code]
    out = []
    for y, m in ytd.index:
        if m == 12:
            out.append(ytd.get((y, 12), np.nan))
        else:
            out.append(ytd.get((y, m), np.nan) + ytd.get((y - 1, 12), np.nan) - ytd.get((y - 1, m), np.nan))
    return pd.Series(out, index=frame.index)


def statement_table(raw_dir: Path) -> pd.DataFrame:
    """One row per (ticker, statement) with ratios that need no price, plus availability date."""
    pieces = []
    for path in sorted(Path(raw_dir).glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not raw.get("group"):
            continue
        q = _quarterly(raw)
        if q.empty:
            continue
        get = lambda c: q[c] if c in q else pd.Series(np.nan, index=q.index)
        np_ttm = _ttm(q, "3Z")
        sales_ttm = _ttm(q, "3C")
        equity = get("2O").where(get("2O") > 0)
        assets = get("2ODB").where(~q["bank"], get("1Z"))
        prev = lambda s: s.shift(4).where((q["year"].shift(4) == q["year"] - 1) & (q["month"].shift(4) == q["month"]))
        np_prev, sales_prev = prev(np_ttm), prev(sales_ttm)
        out = pd.DataFrame({
            "ticker": path.stem,
            "available": pd.to_datetime([f"{y}-{m:02d}-01" for y, m in zip(q["year"], q["month"])])
                         + pd.offsets.MonthEnd(0) + pd.Timedelta(days=AVAILABLE_DAYS),
            "np_ttm": np_ttm,
            "equity": equity,
            "capital": get("2OA"),
            "F_ROE": np_ttm / equity,
            "F_ROA": np_ttm / assets,
            "F_NP_Growth": (np_ttm - np_prev) / np_prev.abs().where(np_prev.abs() > 0),
            "F_Sales_Growth": (sales_ttm / sales_prev.where(sales_prev > 0) - 1).where(~q["bank"]),
            "F_Net_Margin": (np_ttm / sales_ttm.where(sales_ttm > 0)).where(~q["bank"]),
            "F_Leverage": ((get("2AA").fillna(0) + get("2BA").fillna(0)) / equity).where(~q["bank"]),
            "F_Current_Ratio": (get("1A") / get("2A").where(get("2A") > 0)).where(~q["bank"]),
        })
        pieces.append(out.dropna(subset=["np_ttm", "equity"], how="all"))
    table = pd.concat(pieces, ignore_index=True)
    return table.replace([np.inf, -np.inf], np.nan).sort_values("available", ignore_index=True)


def add_fundamentals(rows: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest public statement to each (ticker, date) row, then rank among eligible."""
    latest_capital = table[table["capital"] > 0].groupby("ticker")["capital"].last()
    left = rows[["ticker", "date", "close", "eligible_pit"]].reset_index().sort_values("date")
    merged = pd.merge_asof(left, table.drop(columns=["capital"]), left_on="date", right_on="available",
                           by="ticker", direction="backward")
    # Adjusted close x today's share count = the market value at that date (bonus
    # issues rescale both sides); dividends make it a few percent off at most.
    mcap = merged["close"] * merged["ticker"].map(latest_capital)
    stale = (merged["date"] - merged["available"]) > pd.Timedelta(days=200)
    merged["F_EP"] = merged["np_ttm"] / mcap
    merged["F_BP"] = merged["equity"] / mcap
    merged.loc[stale, list(FUND_FEATURES)] = np.nan
    merged = merged.set_index("index").sort_index()
    result = rows.copy()
    for name in FUND_FEATURES:
        values = merged[name].replace([np.inf, -np.inf], np.nan)
        result[name] = values
        result[name + RANK] = values.where(rows["eligible_pit"].astype(bool)).groupby(rows["date"]).rank(pct=True)
    return result
