import json

import pandas as pd
import pytest

from jarvis.calendar import next_session
from jarvis.charts import reading, run, scan
from jarvis.macro import MACRO_SYMBOLS
from tests.jarvis.synthetic import SESSION, build_market, random_ohlcv

AS_OF = pd.Timestamp("2026-11-13 22:47", tz="Europe/Istanbul")


def hourly_bars(symbols, day=SESSION):
    index = pd.DatetimeIndex([d + pd.Timedelta(hours=9.5 + h) for d in pd.bdate_range(end=day, periods=40) for h in range(9)])
    return {symbol: random_ohlcv(7, index) for symbol in symbols}


def no_download(symbols, start, end):
    return {}


def prepare(tmp_path):
    store, names, _ = build_market(tmp_path, tickers=6)
    store.write_table("universe/universe", pd.DataFrame({"session": SESSION, "ticker": names, "eligible": True}))
    store.write_json("daily/2026-11-13", {"bottom": [{"ticker": "S00"}], "recommendations": [{"ticker": "S01"}]})
    return store, names


def test_run_writes_index_and_listed_stocks(tmp_path):
    prepare(tmp_path)
    summary = run(tmp_path, AS_OF, download=no_download, hourly=hourly_bars)
    assert summary["status"] == "ok" and summary["stocks"] == 2 and summary["four_hour"] == 2
    written = json.loads((tmp_path / "charts" / "2026-11-13.json").read_text(encoding="utf-8"))
    assert list(written["index"]) == ["daily", "four_hour", "monthly", "weekly"]
    assert written["index"]["daily"]["bollinger"] is not None and "bollinger" in written["index"]["four_hour"]
    assert "rsi" not in written["index"]["daily"] and "macd_v" not in written["index"]["four_hour"]
    assert written["closed"] == {"weekly": True, "monthly": False}   # 13 Nov 2026 is a Friday


def test_run_survives_missing_or_stale_hourly_data(tmp_path):
    prepare(tmp_path)

    def broken(symbols):
        raise RuntimeError("yahoo")

    for source in (broken, lambda symbols: hourly_bars(symbols, pd.Timestamp("2026-11-12"))):
        assert run(tmp_path, AS_OF, download=no_download, hourly=source)["four_hour"] == 0


def test_long_index_history_extends_but_never_replaces_stored_bars(tmp_path):
    prepare(tmp_path)
    older = random_ohlcv(1, pd.bdate_range("2010-01-04", SESSION))
    symbol = MACRO_SYMBOLS["BIST100"]
    run(tmp_path, AS_OF, download=lambda *a: {symbol: older}, hourly=hourly_bars)
    with_history = json.loads((tmp_path / "charts" / "2026-11-13.json").read_text(encoding="utf-8"))["index"]
    run(tmp_path, AS_OF, download=no_download, hourly=hourly_bars)
    without = json.loads((tmp_path / "charts" / "2026-11-13.json").read_text(encoding="utf-8"))["index"]
    assert with_history["monthly"]["kama_sma50_gap"] is not None and without["monthly"]["kama_sma50_gap"] is None
    assert with_history["daily"]["close"] == without["daily"]["close"]


def test_run_skips_without_a_daily_result(tmp_path):
    assert run(tmp_path, AS_OF, download=no_download, hourly=hourly_bars)["status"] == "skipped"


def test_scan_reports_a_fresh_cross_and_weekly_signals_only_when_the_week_is_over(tmp_path):
    store, _ = prepare(tmp_path)
    bars = random_ohlcv(1)
    bars[["Open", "High", "Low", "Close"]] = 100.0
    bars.iloc[-30:-1, :4] = 90.0
    bars.iloc[-1, :4] = 110.0
    store.write_prices("UP", bars, replace=True)
    found = scan(store, ["UP"], SESSION, week_closed=False)
    assert [item["ticker"] for item in found["daily_ema5_8"]] == ["UP"]
    assert found["daily_ema5_8"][0]["change_5d"] == pytest.approx(110 / 90 - 1, abs=1e-4)
    assert not any(name.startswith("weekly") for name in found)
    assert "weekly_ema9_21" in scan(store, ["UP"], SESSION, week_closed=True)


def test_cross_age_is_reported_only_while_the_fast_average_is_above():
    bars = random_ohlcv(1)
    bars[["Open", "High", "Low", "Close"]] = 100.0
    bars.iloc[-3:, :4] = 110.0
    assert reading(bars, "daily")["ema5_8_bars_since_up"] == 2
    bars.iloc[-1, :4] = 60.0
    assert reading(bars, "daily")["ema5_8_bars_since_up"] is None


def test_next_session_skips_weekends():
    assert next_session(pd.Timestamp("2026-12-11")) == pd.Timestamp("2026-12-14")
