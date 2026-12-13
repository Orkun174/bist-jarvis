"""Chart readings for the daily message: the index on four time frames, and the listed stocks.

Usage:
    python -m jarvis.charts --data-dir data      # writes data/charts/<session>.json

These readings describe the chart; the model's ranking does not use them (see
research/charts/README.md for how each signal did in the past). Only the 4-hour
bars and the index's long history come from the network. When Yahoo has no data
for them the reading is left out and the rest is still written.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Callable

import pandas as pd

from jarvis import technicals as ta
from jarvis.calendar import last_completed_session, next_session
from jarvis.config import OHLCV, TRT
from jarvis.macro import MACRO_SYMBOLS, macro_store
from jarvis.prices import Downloader, _clean, yahoo_download, yahoo_symbol
from jarvis.store import Store

LOG = logging.getLogger("jarvis.charts")
INDEX = "BIST100"
INDEX_START = pd.Timestamp("2010-01-01")   # the monthly cloud needs 77 months
HOURLY_PERIOD = "120d"
KAMA_NEAR = 0.05                # KAMA-10 within 5% of SMA-50 counts as close
CROSSES = {"ema5_8": (5, 8), "ema5_13": (5, 13), "ema9_21": (9, 21)}

HourlyDownloader = Callable[[list[str]], dict[str, pd.DataFrame]]


def yahoo_hourly(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Hourly bars in Istanbul time (Yahoo keeps about two years of them)."""
    import yfinance as yf

    raw = yf.download(symbols, period=HOURLY_PERIOD, interval="1h", auto_adjust=True,
                      group_by="ticker", threads=True, progress=False)
    result = {}
    for symbol in symbols:
        if raw is None or raw.empty or symbol not in raw.columns.get_level_values(0):
            continue
        frame = raw[symbol][OHLCV].dropna(subset=["Close"])
        if not frame.empty:
            frame.index = frame.index.tz_convert(TRT).tz_localize(None)
            result[symbol] = frame
    return result


def _number(value) -> float | None:
    return None if value is None or not math.isfinite(float(value)) else round(float(value), 5)


def _last(series: pd.Series) -> float | None:
    return None if series.empty else _number(series.iloc[-1])


def _gap(value: pd.Series, reference: pd.Series) -> pd.Series:
    return value / reference.where(reference > 0) - 1.0


def reading(bars: pd.DataFrame, timeframe: str) -> dict:
    """What the newest bar of one time frame shows. Unknown values are None."""
    close = bars["Close"]
    result = {
        "bar": bars.index[-1].isoformat(),
        "close": _last(close),
        "change": _last(close.pct_change(fill_method=None)),
        "supertrend": _last(ta.supertrend(bars)),
        "cloud": _last(ta.cloud_position(bars)),
    }
    if timeframe in ("daily", "four_hour"):
        result["bollinger"] = _last(ta.bollinger_position(close))
    if timeframe in ("daily", "weekly"):
        for name, (fast, slow) in CROSSES.items():
            quick, slower = ta.ema(close, fast), ta.ema(close, slow)
            result[f"{name}_gap"] = _last(_gap(quick, slower))
            ups = ta.crossed_up(quick, slower).to_numpy().nonzero()[0]
            above = bool(quick.iloc[-1] > slower.iloc[-1])
            result[f"{name}_bars_since_up"] = int(len(bars) - 1 - ups[-1]) if above and len(ups) else None
    if timeframe == "daily":
        result["sma50_gap"] = _last(_gap(close, ta.sma(close, 50)))
        result["avwap_gap"] = _last(_gap(close, ta.anchored_vwap(bars)))
    if timeframe in ("weekly", "monthly"):
        gap = _gap(ta.kama(close), ta.sma(close, 50))
        result["kama_sma50_gap"] = _last(gap)
        result["kama_sma50_previous_gap"] = _last(gap.iloc[:-1])
        # RSI and MACD-V are noisy on short bars, so only these two frames show them.
        result["rsi"] = _last(ta.rsi(close))
        result["macd_v"] = _last(ta.macd_v(bars))
    return result


def readings(daily: pd.DataFrame, hourly: pd.DataFrame | None, session: pd.Timestamp) -> dict:
    result = {"monthly": reading(ta.resample(daily, "monthly"), "monthly"),
              "weekly": reading(ta.resample(daily, "weekly"), "weekly"),
              "daily": reading(daily, "daily")}
    # Yahoo drops the last session for some hours at night; old 4h bars would
    # then pass for today's.
    if hourly is not None and not hourly.empty:
        hourly = hourly[hourly.index.normalize() <= session]
        if not hourly.empty and hourly.index[-1].normalize() == session:
            result["four_hour"] = reading(ta.four_hour(hourly), "four_hour")
    return result


def _is_near(item: dict) -> bool:
    gap, previous = item.get("kama_sma50_gap"), item.get("kama_sma50_previous_gap")
    return gap is not None and previous is not None and -KAMA_NEAR < gap < 0 and gap > previous


def scan(store: Store, tickers: list[str], session: pd.Timestamp, week_closed: bool) -> dict:
    """Eligible stocks whose averages crossed up on the newest bar, biggest weekly gain first.

    Weekly signals are listed only on the week's last session: before that the
    bar is unfinished and a cross can still disappear.
    """
    found: dict[str, list] = {f"daily_{name}": [] for name in CROSSES}
    if week_closed:
        found.update({f"weekly_{name}": [] for name in CROSSES} | {"weekly_kama_near": []})
    for ticker in tickers:
        daily = store.read_prices(ticker)
        daily = daily[daily.index <= session]
        if daily.empty or daily.index[-1] != session:
            continue
        item = {"ticker": ticker, "change_5d": _last(daily["Close"].pct_change(5, fill_method=None))}
        frames = {"daily": daily} | ({"weekly": ta.resample(daily, "weekly")} if week_closed else {})
        for frame, bars in frames.items():
            for name, (fast, slow) in CROSSES.items():
                if ta.crossed_up(ta.ema(bars["Close"], fast), ta.ema(bars["Close"], slow)).iloc[-1]:
                    found[f"{frame}_{name}"].append(item)
        if week_closed:
            gap = _gap(ta.kama(frames["weekly"]["Close"]), ta.sma(frames["weekly"]["Close"], 50))
            if _is_near({"kama_sma50_gap": _last(gap), "kama_sma50_previous_gap": _last(gap.iloc[:-1])}):
                found["weekly_kama_near"].append(item)
    order = lambda item: (-(item["change_5d"] if item["change_5d"] is not None else -9.0), item["ticker"])
    return {name: sorted(items, key=order) for name, items in found.items()}


def _index_history(data_dir: Path, session: pd.Timestamp, download: Downloader) -> pd.DataFrame:
    """Stored index bars, extended backwards with Yahoo's long history when it answers."""
    stored = macro_store(data_dir).read_prices(INDEX)
    stored = stored[stored.index <= session]
    symbol = MACRO_SYMBOLS[INDEX]
    try:
        older = _clean(download([symbol], INDEX_START, session).get(symbol), session)
    except Exception as error:
        LOG.warning("Endeksin uzun geçmişi alınamadı: %s", error)
        return stored
    if stored.empty or older.empty:
        return stored if older.empty else older
    return pd.concat([older[older.index < stored.index[0]], stored])


def run(
    data_dir: Path | str,
    as_of: pd.Timestamp | None = None,
    *,
    download: Downloader = yahoo_download,
    hourly: HourlyDownloader = yahoo_hourly,
) -> dict:
    data_dir = Path(data_dir)
    session = last_completed_session(as_of)
    day = session.date().isoformat()
    path = data_dir / "daily" / f"{day}.json"
    if not path.exists():
        return {"status": "skipped", "reason": "no_daily_result", "session": day}
    result = json.loads(path.read_text(encoding="utf-8"))
    listed = [item["ticker"] for key in ("bottom", "recommendations") for item in result.get(key) or []]
    store = Store(data_dir)

    symbols = {INDEX: MACRO_SYMBOLS[INDEX]} | {ticker: yahoo_symbol(ticker) for ticker in listed}
    try:
        intraday = hourly(list(symbols.values()))
    except Exception as error:
        LOG.warning("Saatlik veri alınamadı: %s", error)
        intraday = {}

    following = next_session(session)
    closed = {name: following.to_period(period) != session.to_period(period)
              for name, period in ta.PERIODS.items()}
    payload = {"session": day, "closed": closed, "index": None, "stocks": {}}
    index_bars = _index_history(data_dir, session, download)
    if not index_bars.empty and index_bars.index[-1] == session:
        payload["index"] = readings(index_bars, intraday.get(symbols[INDEX]), session)
    for ticker in listed:
        daily = store.read_prices(ticker)
        daily = daily[daily.index <= session]
        if not daily.empty and daily.index[-1] == session:
            payload["stocks"][ticker] = readings(daily, intraday.get(symbols[ticker]), session) | {
                "change_5d": _last(daily["Close"].pct_change(5, fill_method=None)),
                "change_20d": _last(daily["Close"].pct_change(20, fill_method=None)),
            }
    universe = store.read_table("universe/universe")
    eligible: list[str] = []
    if not universe.empty:
        today = universe[universe["session"] == session]
        eligible = sorted(today[today["eligible"].astype(bool)]["ticker"])
    payload["signals"] = scan(store, eligible, session, closed["weekly"])
    store.write_json(f"charts/{day}", payload)
    return {
        "status": "ok", "session": day, "index": payload["index"] is not None,
        "stocks": len(payload["stocks"]), "eligible_scanned": len(eligible),
        "four_hour": sum("four_hour" in item for item in payload["stocks"].values()),
        "signals": {name: len(items) for name, items in payload["signals"].items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--as-of", default=None)
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    as_of = pd.Timestamp(arguments.as_of) if arguments.as_of else None
    summary = run(arguments.data_dir, as_of)
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
