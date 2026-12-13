import numpy as np
import pandas as pd
import pytest

from jarvis import technicals as ta
from tests.jarvis.synthetic import random_ohlcv

BARS = random_ohlcv(3)
INDICATORS = {
    "kama": lambda b: ta.kama(b["Close"]),
    "bollinger": lambda b: ta.bollinger_position(b["Close"]),
    "supertrend": ta.supertrend,
    "cloud": ta.cloud_position,
    "avwap": ta.anchored_vwap,
    "rsi": lambda b: ta.rsi(b["Close"]),
    "macd_v": ta.macd_v,
}


@pytest.mark.parametrize("name", INDICATORS)
def test_later_bars_never_change_an_earlier_value(name):
    full, cut = INDICATORS[name](BARS), INDICATORS[name](BARS.iloc[:320])
    assert cut.notna().sum() > 50
    pd.testing.assert_series_equal(full.iloc[:320], cut, check_freq=False)


def line(values):
    close = pd.Series(values, index=pd.bdate_range("2026-01-01", periods=len(values)), dtype=float)
    return pd.DataFrame({"Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close, "Volume": 10.0})


def test_kama_follows_a_clean_trend_and_ignores_noise():
    trend = line(np.arange(100.0, 160.0))["Close"]
    noise = line([100.0 + (i % 2) for i in range(60)])["Close"]
    assert trend.iloc[-1] - ta.kama(trend).iloc[-1] < 2.0
    assert ta.kama(noise).iloc[20:].diff().abs().max() < 0.01


def test_bollinger_position_matches_the_definition():
    close = BARS["Close"].iloc[-20:]
    lower, upper = (close.mean() + side * 2 * close.std(ddof=0) for side in (-1, 1))
    assert ta.bollinger_position(BARS["Close"]).iloc[-1] == pytest.approx((close.iloc[-1] - lower) / (upper - lower))


def test_supertrend_and_cloud_follow_a_reversal():
    bars = line(list(np.linspace(100, 200, 120)) + list(np.linspace(198, 90, 80)))
    trend, cloud = ta.supertrend(bars), ta.cloud_position(bars)
    assert trend.iloc[110] == 1.0 and trend.iloc[-1] == -1.0
    assert cloud.iloc[110] == 1.0 and cloud.iloc[-1] == -1.0
    assert cloud.iloc[:76].isna().all() and cloud.iloc[76:].notna().all()


def test_avwap_starts_at_the_lowest_low_of_the_window():
    bars = line([50, 40, 30, 60, 70])
    bars["Volume"] = [1, 1, 1, 3, 4]
    assert ta.anchored_vwap(bars, window=5).iloc[-1] == pytest.approx((30 * 1 + 60 * 3 + 70 * 4) / 8)
    bars["Volume"] = 0.0
    assert ta.anchored_vwap(bars, window=5).isna().all()


def test_crossed_up_marks_only_the_crossing_bar():
    fast, slow = pd.Series([1, 1, 3, 4, 1, 3.0]), pd.Series([2, 2, 2, 2, 2, 2.0])
    assert ta.crossed_up(fast, slow).tolist() == [False, False, True, False, False, True]
    assert not ta.crossed_up(pd.Series([np.nan, 3.0]), pd.Series([2.0, 2.0])).any()


def test_resample_keeps_the_real_last_session_as_date():
    daily = line(range(1, 9))                      # Thu 1 Jan .. Mon 12 Jan 2026
    weekly = ta.resample(daily, "weekly")
    assert list(weekly.index) == list(pd.to_datetime(["2026-01-02", "2026-01-09", "2026-01-12"]))
    assert weekly.iloc[1][["Open", "High", "Low", "Close", "Volume"]].tolist() == [3, 7.5, 2.5, 7, 50]


def test_four_hour_bars_count_from_the_session_open():
    index = pd.date_range("2026-12-11 09:30", periods=9, freq="h")
    hourly = pd.DataFrame({"Open": range(9), "High": range(1, 10), "Low": range(9), "Close": range(9), "Volume": 1.0}, index=index)
    bars = ta.four_hour(hourly)
    assert [f"{i:%H:%M}" for i in bars.index] == ["09:30", "13:30", "17:30"]
    assert bars["Close"].tolist() == [3, 7, 8] and bars["Volume"].tolist() == [4, 4, 1]
