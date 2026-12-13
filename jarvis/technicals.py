"""Chart indicators and crossover signals on any bar size (4h, daily, weekly, monthly).

Every value at a bar uses that bar and earlier ones only. Settings follow the
TradingView defaults, so a reading can be checked against the chart by eye.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BOLLINGER_LENGTH, BOLLINGER_WIDTH = 20, 2.0
SUPERTREND_LENGTH, SUPERTREND_FACTOR = 10, 3.0
ICHIMOKU = (9, 26, 52)
AVWAP_WINDOW = 252             # daily bars: the anchor is the low of the last year
PERIODS = {"weekly": "W-FRI", "monthly": "M"}


def sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length).mean()


def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def wilder(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def true_range(bars: pd.DataFrame) -> pd.Series:
    previous = bars["Close"].shift(1)
    return pd.concat(
        [bars["High"] - bars["Low"], (bars["High"] - previous).abs(), (bars["Low"] - previous).abs()],
        axis=1,
    ).max(axis=1)


def kama(close: pd.Series, length: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    """Kaufman's adaptive average: quick in a clean trend, slow in a choppy one."""
    values = close.to_numpy(dtype=float)
    result = np.full(len(values), np.nan)
    if len(values) <= length:
        return pd.Series(result, index=close.index)
    move = close.diff(length).abs().to_numpy()
    path = close.diff().abs().rolling(length).sum().to_numpy()
    efficiency = np.divide(move, path, out=np.zeros_like(move), where=path > 0)
    fastest, slowest = 2.0 / (fast + 1), 2.0 / (slow + 1)
    smoothing = (efficiency * (fastest - slowest) + slowest) ** 2
    result[length - 1] = values[length - 1]
    for i in range(length, len(values)):
        result[i] = result[i - 1] + smoothing[i] * (values[i] - result[i - 1])
    return pd.Series(result, index=close.index)


def bollinger_position(close: pd.Series) -> pd.Series:
    """%B: 0 on the lower band, 0.5 on the middle, 1 on the upper band."""
    middle = sma(close, BOLLINGER_LENGTH)
    width = 2 * BOLLINGER_WIDTH * close.rolling(BOLLINGER_LENGTH).std(ddof=0)
    return ((close - middle) / width.where(width > 0) + 0.5)


def supertrend(bars: pd.DataFrame) -> pd.Series:
    """1.0 while the trend is up, -1.0 while it is down, NaN before the ATR exists."""
    atr = wilder(true_range(bars), SUPERTREND_LENGTH)
    middle = (bars["High"] + bars["Low"]) / 2
    upper = (middle + SUPERTREND_FACTOR * atr).to_numpy(dtype=float)
    lower = (middle - SUPERTREND_FACTOR * atr).to_numpy(dtype=float)
    close = bars["Close"].to_numpy(dtype=float)
    trend = np.full(len(close), np.nan)
    for i in range(len(close)):
        if np.isnan(upper[i]):
            continue
        if i == 0 or np.isnan(trend[i - 1]):
            trend[i] = -1.0
            continue
        # A band only tightens until the close breaks through it.
        if upper[i] > upper[i - 1] and close[i - 1] <= upper[i - 1]:
            upper[i] = upper[i - 1]
        if lower[i] < lower[i - 1] and close[i - 1] >= lower[i - 1]:
            lower[i] = lower[i - 1]
        if trend[i - 1] < 0:
            trend[i] = 1.0 if close[i] > upper[i] else -1.0
        else:
            trend[i] = -1.0 if close[i] < lower[i] else 1.0
    return pd.Series(trend, index=bars.index)


def cloud_position(bars: pd.DataFrame) -> pd.Series:
    """Ichimoku: 1 above the cloud, 0 inside it, -1 below it."""
    conversion, base, span = ICHIMOKU

    def midpoint(length: int) -> pd.Series:
        return (bars["High"].rolling(length).max() + bars["Low"].rolling(length).min()) / 2

    # The cloud drawn under today's bar was computed 25 bars ago (TradingView's offset).
    lead_a = ((midpoint(conversion) + midpoint(base)) / 2).shift(base - 1)
    lead_b = midpoint(span).shift(base - 1)
    top, bottom = np.maximum(lead_a, lead_b), np.minimum(lead_a, lead_b)
    position = pd.Series(0.0, index=bars.index)
    position = position.mask(bars["Close"] > top, 1.0).mask(bars["Close"] < bottom, -1.0)
    return position.where(lead_a.notna() & lead_b.notna())


def anchored_vwap(bars: pd.DataFrame, window: int = AVWAP_WINDOW) -> pd.Series:
    """Volume-weighted average price since the lowest low of the last `window` bars."""
    low = bars["Low"].to_numpy(dtype=float)
    volume = bars["Volume"].fillna(0.0).to_numpy(dtype=float)
    typical = ((bars["High"] + bars["Low"] + bars["Close"]) / 3).to_numpy(dtype=float)
    money = np.concatenate([[0.0], np.cumsum(np.nan_to_num(typical * volume))])
    shares = np.concatenate([[0.0], np.cumsum(volume)])
    result = np.full(len(low), np.nan)
    for i in range(window - 1, len(low)):
        recent = low[i - window + 1:i + 1]
        if np.isnan(recent).all():
            continue
        anchor = i - window + 1 + int(np.nanargmin(recent))
        traded = shares[i + 1] - shares[anchor]
        if traded > 0:
            result[i] = (money[i + 1] - money[anchor]) / traded
    return pd.Series(result, index=bars.index)


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    change = close.diff()
    gain, loss = wilder(change.clip(lower=0), length), wilder(-change.clip(upper=0), length)
    value = 100.0 - 100.0 / (1.0 + gain / loss.where(loss > 0))
    return value.mask((loss == 0) & (gain > 0), 100.0).mask((loss == 0) & (gain == 0), 50.0)


def macd_v(bars: pd.DataFrame) -> pd.Series:
    """MACD in units of the 26-bar ATR (x100), so it compares across stocks."""
    atr = wilder(true_range(bars), 26)
    return 100.0 * (ema(bars["Close"], 12) - ema(bars["Close"], 26)) / atr.where(atr > 0)


def crossed_up(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """True on the bar where `fast` moves from at-or-below `slow` to above it."""
    return (fast > slow) & (fast.shift(1) <= slow.shift(1))


def resample(daily: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Weekly or monthly bars, each dated by its last session (the newest may be unfinished)."""
    if daily.empty:
        return daily.copy()
    period = daily.index.to_period(PERIODS[timeframe])
    bars = daily.groupby(period).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    )
    bars.index = pd.DatetimeIndex(pd.Series(daily.index, index=daily.index).groupby(period).last())
    return bars


def four_hour(hourly: pd.DataFrame) -> pd.DataFrame:
    """4h bars counted from each session's first hourly bar."""
    if hourly.empty:
        return hourly.copy()
    day = hourly.index.normalize()
    opening = pd.Series(hourly.index, index=hourly.index).groupby(day).transform("min")
    block = (pd.Series(hourly.index, index=hourly.index) - opening) // pd.Timedelta(hours=4)
    grouped = hourly.groupby([day, block.to_numpy()])
    bars = grouped.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    bars.index = pd.DatetimeIndex(
        pd.Series(hourly.index, index=hourly.index).groupby([day, block.to_numpy()]).first()
    )
    return bars
