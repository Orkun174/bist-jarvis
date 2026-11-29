import json

import numpy as np
import pandas as pd
import pytest

from jarvis.fundamentals import (
    AVAILABLE_DAYS, FUNDAMENTAL_FEATURES, _chunks, add_fundamentals, fetch_statements,
    periods_until, statement_table, update_fundamentals,
)


def raw_company(profit_ytd, sales_ytd, equity, capital=100.0, group="XI_29"):
    """Statements for 2024/3 .. 2025/12 from per-period dicts keyed 'YYYY/M'."""
    items = {"3Z": profit_ytd, "3C": sales_ytd, "2O": equity,
             "2OA": {key: capital for key in equity}}
    return {"group": group, "items": items}


KEYS = [f"{y}/{m}" for y in (2024, 2025) for m in (3, 6, 9, 12)]
# Cumulative within the year: 10 per quarter in 2024, 20 per quarter in 2025.
PROFIT = {f"2024/{m}": 10.0 * m / 3 for m in (3, 6, 9, 12)} | {f"2025/{m}": 20.0 * m / 3 for m in (3, 6, 9, 12)}
SALES = {key: value * 10 for key, value in PROFIT.items()}
EQUITY = {key: 400.0 for key in KEYS}


def test_periods_until_stops_before_the_running_quarter():
    periods = periods_until(pd.Timestamp("2026-11-29"))
    assert periods[0] == (2019, 3)
    assert periods[-1] == (2026, 9)


def test_chunks_are_always_four_periods():
    periods = [(2025, m) for m in (3, 6, 9, 12)] + [(2026, 3), (2026, 6)]
    chunks = _chunks(periods)
    assert all(len(chunk) == 4 for chunk in chunks)
    assert chunks[-1] == periods[-4:]


def test_ttm_and_growth_from_cumulative_amounts():
    table = statement_table({"AAA": raw_company(PROFIT, SALES, EQUITY)})
    row = table[table["available"] == pd.Timestamp("2025-06-30") + pd.Timedelta(days=AVAILABLE_DAYS)].iloc[0]
    # TTM at 2025/6: two 2025 quarters (40) + two late 2024 quarters (20).
    assert row["profit_ttm"] == pytest.approx(60.0)
    assert row["F_ROE"] == pytest.approx(60.0 / 400.0)
    # A year earlier the TTM needed 2023 and is unknown.
    first_2025 = table[table["available"] == pd.Timestamp("2025-03-31") + pd.Timedelta(days=AVAILABLE_DAYS)].iloc[0]
    assert first_2025["profit_ttm"] == pytest.approx(50.0)
    year_end = table[table["available"] == pd.Timestamp("2025-12-31") + pd.Timedelta(days=AVAILABLE_DAYS)].iloc[0]
    assert year_end["profit_ttm"] == pytest.approx(80.0)
    assert year_end["F_NP_Growth"] == pytest.approx(1.0)       # 80 vs 40 for 2024
    assert year_end["F_Net_Margin"] == pytest.approx(0.1)


def test_insurer_layout_is_skipped_and_banks_get_no_industrial_ratios():
    insurer = {"group": "UFRS", "items": {"3Z": PROFIT, "2O": EQUITY}}
    bank = raw_company(PROFIT, SALES, EQUITY, group="UFRS")
    table = statement_table({"INS": insurer, "BNK": bank})
    assert set(table["ticker"]) == {"BNK"}
    assert table["F_Net_Margin"].isna().all()
    assert table["F_ROE"].notna().any()


def rows_for(tickers, dates, closes):
    records = [
        {"ticker": t, "date": pd.Timestamp(d), "close": closes[t], "eligible_pit": True}
        for d in dates for t in tickers
    ]
    return pd.DataFrame(records)


def test_no_statement_is_seen_before_it_is_public():
    table = statement_table({"AAA": raw_company(PROFIT, SALES, EQUITY)})
    public = pd.Timestamp("2025-12-31") + pd.Timedelta(days=AVAILABLE_DAYS)
    rows = rows_for(["AAA"], [public - pd.Timedelta(days=1), public], {"AAA": 2.0})
    result = add_fundamentals(rows, table)
    before, after = result.iloc[0], result.iloc[1]
    # The day before, the 2025/9 statement (TTM 70) is the latest public one.
    assert before["F_EP"] == pytest.approx(70.0 / (2.0 * 100.0))
    assert after["F_EP"] == pytest.approx(80.0 / (2.0 * 100.0))


def test_stale_statements_are_dropped_and_ranks_use_eligible_stocks():
    table = statement_table({
        "AAA": raw_company(PROFIT, SALES, EQUITY),
        "BBB": raw_company({k: v * 2 for k, v in PROFIT.items()}, SALES, EQUITY),
    })
    day = pd.Timestamp("2026-04-01")
    rows = rows_for(["AAA", "BBB", "CCC"], [day], {"AAA": 1.0, "BBB": 1.0, "CCC": 1.0})
    result = add_fundamentals(rows, table)
    ranks = result.set_index("ticker")["F_ROE_Rank"]
    assert ranks["BBB"] > ranks["AAA"]
    assert np.isnan(ranks["CCC"])
    much_later = rows_for(["AAA"], [pd.Timestamp("2027-06-01")], {"AAA": 1.0})
    assert add_fundamentals(much_later, table)[list(FUNDAMENTAL_FEATURES)].isna().all(axis=None)


def fake_fetch(answers):
    calls = []

    def fetch(ticker, group, periods):
        calls.append((ticker, group, tuple(periods)))
        assert len(periods) == 4
        layout = answers.get((ticker, group))
        if layout is None:
            return []
        return [{"itemCode": "3Z", **{f"value{i}": layout for i in range(1, 5)}},
                {"itemCode": "XXX", "value1": 1}]

    return fetch, calls


def test_fetch_tries_both_layouts_and_keeps_known_items():
    fetch, calls = fake_fetch({("BNK", "UFRS"): 5.0})
    result = fetch_statements("BNK", [(2025, m) for m in (3, 6, 9, 12)], fetch=fetch, pause=0)
    assert result["group"] == "UFRS"
    assert result["items"] == {"3Z": {"2025/3": 5.0, "2025/6": 5.0, "2025/9": 5.0, "2025/12": 5.0}}
    assert [call[1] for call in calls] == ["XI_29", "UFRS"]


def test_update_downloads_new_and_refreshes_known(tmp_path):
    fetch, calls = fake_fetch({("AAA", "XI_29"): 1.0})
    counts = update_fundamentals(tmp_path, ["AAA", "NONE"], pd.Timestamp("2026-11-29"), fetch=fetch, pause=0)
    assert counts == {"new": 1, "refreshed": 0, "failed": 0, "none": 1}
    saved = json.loads((tmp_path / "fundamentals" / "AAA.json").read_text(encoding="utf-8"))
    assert saved["group"] == "XI_29" and "2019/3" in saved["items"]["3Z"]

    calls.clear()
    counts = update_fundamentals(tmp_path, ["AAA", "NONE"], pd.Timestamp("2026-11-29"), fetch=fetch, pause=0)
    assert counts == {"new": 0, "refreshed": 1, "failed": 0, "none": 1}
    assert calls == [("AAA", "XI_29", ((2025, 12), (2026, 3), (2026, 6), (2026, 9)))]
