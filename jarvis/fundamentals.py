"""Point-in-time fundamental features from İş Yatırım quarterly statements.

Raw statements are kept per ticker under `fundamentals/<TICKER>.json`:
{"group": "XI_29" | "UFRS" | null, "items": {item code: {"YYYY/M": value}}}.

Income items (3C sales, 3Z net profit to the parent) are cumulative within the
year; they are turned into trailing-twelve-month (TTM) sums. A statement counts
as known only AVAILABLE_DAYS after its period end (KAP deadlines are 60-70
days, so this errs late): no row sees a statement before it was public.

Each feature is also ranked among that day's eligible stocks (0-1), which is
what recipes use: a ratio's level drifts with inflation accounting and the
market's mood, its rank on the day much less.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from jarvis.http import USER_AGENT

LOG = logging.getLogger("jarvis.fundamentals")

URL = "https://www.isyatirim.com.tr/_layouts/15/IsYatirim.Website/Common/Data.aspx/MaliTablo"
TIMEOUT = (5, 25)
# Item codes kept. Non-financial (XI_29) and bank (UFRS) layouts share 2O
# equity, 2OA paid-in capital and 3Z net profit to the parent.
KEEP = ("1A", "2A", "2AA", "2BA", "2O", "2OA", "2ODB", "1Z", "3C", "3Z")
GROUPS = ("XI_29", "UFRS")
FIRST_YEAR = 2019
AVAILABLE_DAYS = 76
STALE_DAYS = 200           # a statement older than this (missed filings) is not used

SOURCES = (
    "F_EP", "F_BP", "F_ROE", "F_ROA", "F_NP_Growth",
    "F_Sales_Growth", "F_Net_Margin", "F_Leverage", "F_Current_Ratio",
)
RANK_SUFFIX = "_Rank"
FUNDAMENTAL_FEATURES = tuple(name + RANK_SUFFIX for name in SOURCES)

Fetcher = Callable[[str, str, list[tuple[int, int]]], "list[dict] | None"]


# -- download ------------------------------------------------------------------

def periods_until(today: pd.Timestamp, first_year: int = FIRST_YEAR) -> list[tuple[int, int]]:
    """Quarter ends (year, month) from `first_year` up to the last one before `today`."""
    today = pd.Timestamp(today)
    return [
        (year, month)
        for year in range(first_year, today.year + 1)
        for month in (3, 6, 9, 12)
        if pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0) < today
    ]


def isyatirim_statements(ticker: str, group: str, periods: list[tuple[int, int]]) -> list[dict] | None:
    """Rows of one statement request (exactly four periods), [] when empty, None on failure."""
    import requests

    params = {"companyCode": ticker, "exchange": "TRY", "financialGroup": group}
    for index, (year, month) in enumerate(periods, 1):
        params[f"year{index}"], params[f"period{index}"] = year, month
    for attempt in range(3):
        try:
            response = requests.get(URL, params=params, headers={"User-Agent": USER_AGENT},
                                    timeout=TIMEOUT)
            if response.ok:
                return response.json().get("value") or []
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (attempt + 1))
    return None


def _chunks(periods: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Groups of exactly four periods (the endpoint answers nothing else); the last may overlap."""
    if len(periods) < 4:
        return []
    chunks = [periods[k:k + 4] for k in range(0, len(periods), 4)]
    chunks[-1] = periods[-4:]
    return chunks


def fetch_statements(
    ticker: str,
    periods: list[tuple[int, int]],
    group: str | None = None,
    fetch: Fetcher = isyatirim_statements,
    pause: float = 0.25,
) -> dict | None:
    """{"group", "items"} for `periods`; tries both layouts unless `group` is known."""
    for candidate in (group,) if group else GROUPS:
        items: dict[str, dict[str, float]] = {}
        found = False
        for chunk in _chunks(periods):
            rows = fetch(ticker, candidate, chunk)
            if pause:
                time.sleep(pause)
            if rows is None:
                return None
            for row in rows:
                if row.get("itemCode") not in KEEP:
                    continue
                for index, (year, month) in enumerate(chunk, 1):
                    value = row.get(f"value{index}")
                    if value not in (None, ""):
                        found = True
                        items.setdefault(row["itemCode"], {})[f"{year}/{month}"] = float(value)
        if found:
            return {"group": candidate, "items": items}
    return {"group": None, "items": {}}


def update_fundamentals(
    data_dir: Path | str,
    tickers: list[str],
    today: pd.Timestamp,
    fetch: Fetcher = isyatirim_statements,
    pause: float = 0.25,
) -> dict[str, int]:
    """Download missing histories and refresh the last four quarters of known ones."""
    folder = Path(data_dir) / "fundamentals"
    folder.mkdir(parents=True, exist_ok=True)
    every = periods_until(today)
    counts = {"new": 0, "refreshed": 0, "failed": 0, "none": 0}
    for ticker in tickers:
        path = folder / f"{ticker}.json"
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if saved is not None and saved.get("group") is None:
            counts["none"] += 1
            continue          # no statements under either layout (funds, insurers)
        wanted = every if saved is None else every[-4:]
        fresh = fetch_statements(ticker, wanted, saved and saved["group"], fetch=fetch, pause=pause)
        if fresh is None:
            counts["failed"] += 1
            continue
        if saved is None:
            merged = fresh
            counts["new" if fresh["group"] else "none"] += 1
        else:
            merged = saved
            for code, series in fresh["items"].items():
                merged["items"].setdefault(code, {}).update(series)
            counts["refreshed"] += 1
        text = json.dumps(merged, sort_keys=True, ensure_ascii=False) + "\n"
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
    LOG.info("Bilançolar: %s", counts)
    return counts


# -- features ------------------------------------------------------------------

def _quarterly(raw: dict) -> pd.DataFrame:
    items = raw.get("items") or {}
    if not raw.get("group") or (raw["group"] == "UFRS" and "2OA" not in items):
        return pd.DataFrame()   # insurers share the UFRS group with another layout
    keys = sorted({key for series in items.values() for key in series},
                  key=lambda key: tuple(int(part) for part in key.split("/")))
    frame = pd.DataFrame({code: pd.Series(series) for code, series in items.items()}, index=keys)
    frame["year"] = [int(key.split("/")[0]) for key in keys]
    frame["month"] = [int(key.split("/")[1]) for key in keys]
    frame["bank"] = raw["group"] == "UFRS"
    return frame.reset_index(drop=True)


def _column(frame: pd.DataFrame, code: str) -> pd.Series:
    return frame[code] if code in frame else pd.Series(np.nan, index=frame.index)


def _ttm(frame: pd.DataFrame, code: str) -> pd.Series:
    """Year-to-date amounts turned into trailing-twelve-month sums."""
    ytd = _column(frame, code).set_axis(pd.MultiIndex.from_arrays([frame["year"], frame["month"]]))
    values = []
    for year, month in ytd.index:
        if month == 12:
            values.append(ytd.get((year, 12), np.nan))
        else:
            values.append(ytd.get((year, month), np.nan) + ytd.get((year - 1, 12), np.nan)
                          - ytd.get((year - 1, month), np.nan))
    return pd.Series(values, index=frame.index, dtype=float)


def statement_table(raw_by_ticker: dict[str, dict]) -> pd.DataFrame:
    """One row per (ticker, statement): price-free ratios and the day it became public."""
    pieces = []
    for ticker, raw in raw_by_ticker.items():
        frame = _quarterly(raw)
        if frame.empty:
            continue
        bank = frame["bank"]
        profit, sales = _ttm(frame, "3Z"), _ttm(frame, "3C")
        equity = _column(frame, "2O").where(_column(frame, "2O") > 0)
        assets = _column(frame, "2ODB").where(~bank, _column(frame, "1Z"))
        a_year_before = (frame["year"].shift(4) == frame["year"] - 1) & (frame["month"].shift(4) == frame["month"])
        profit_before = profit.shift(4).where(a_year_before)
        sales_before = sales.shift(4).where(a_year_before)
        short_term = _column(frame, "2A")
        piece = pd.DataFrame({
            "ticker": ticker,
            "available": pd.to_datetime({"year": frame["year"], "month": frame["month"], "day": 1})
            + pd.offsets.MonthEnd(0) + pd.Timedelta(days=AVAILABLE_DAYS),
            "profit_ttm": profit,
            "equity": equity,
            "capital": _column(frame, "2OA"),
            "F_ROE": profit / equity,
            "F_ROA": profit / assets.where(assets > 0),
            "F_NP_Growth": (profit - profit_before) / profit_before.abs().where(profit_before.abs() > 0),
            "F_Sales_Growth": (sales / sales_before.where(sales_before > 0) - 1.0).where(~bank),
            "F_Net_Margin": (profit / sales.where(sales > 0)).where(~bank),
            "F_Leverage": ((_column(frame, "2AA").fillna(0) + _column(frame, "2BA").fillna(0)) / equity).where(~bank),
            "F_Current_Ratio": (_column(frame, "1A") / short_term.where(short_term > 0)).where(~bank),
        })
        pieces.append(piece.dropna(subset=["profit_ttm", "equity"], how="all"))
    columns = ["ticker", "available", "profit_ttm", "equity", "capital", *SOURCES[2:]]
    if not pieces:
        return pd.DataFrame(columns=columns)
    table = pd.concat(pieces, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    return table.sort_values(["available", "ticker"], ignore_index=True)[columns]


def load_statements(data_dir: Path | str) -> pd.DataFrame:
    folder = Path(data_dir) / "fundamentals"
    raw = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))}
    return statement_table(raw)


def add_fundamentals(rows: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Attach each row's latest public statement and rank the ratios among eligible stocks."""
    result = rows.copy()
    if table.empty or rows.empty:
        for name in (*SOURCES, *FUNDAMENTAL_FEATURES):
            result[name] = np.nan
        return result
    latest_capital = table[table["capital"] > 0].groupby("ticker")["capital"].last()
    left = rows[["ticker", "date", "close"]].reset_index().sort_values("date", kind="stable")
    merged = pd.merge_asof(
        left, table.drop(columns=["capital"]).sort_values("available", kind="stable"),
        left_on="date", right_on="available", by="ticker", direction="backward",
    )
    # Adjusted close x today's share count is the market value on that day:
    # bonus issues rescale both sides. Dividends leave it a few percent off.
    market_value = merged["close"] * merged["ticker"].map(latest_capital)
    merged["F_EP"] = merged["profit_ttm"] / market_value
    merged["F_BP"] = merged["equity"] / market_value
    stale = (merged["date"] - merged["available"]) > pd.Timedelta(days=STALE_DAYS)
    merged.loc[stale, list(SOURCES)] = np.nan
    merged = merged.set_index("index").sort_index()
    eligible = rows["eligible_pit"].astype(bool)
    for name in SOURCES:
        values = merged[name].replace([np.inf, -np.inf], np.nan)
        result[name] = values
        result[name + RANK_SUFFIX] = values.where(eligible).groupby(rows["date"]).rank(pct=True)
    return result
