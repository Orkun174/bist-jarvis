"""Fetch quarterly statement items from İş Yatırım for every ticker ever eligible.

Saves fund/raw/<TICKER>.json: {"group": ..., "items": {code: {"YYYY/P": value}}}
Only a few item codes are kept.
"""
import json, sys, time
from pathlib import Path
import requests
sys.path.insert(0, r"C:\Users\orkun\bist-jarvis")
from jarvis.http import USER_AGENT
from jarvis.store import Store
from jarvis.eligibility import eligibility_history

URL = "https://www.isyatirim.com.tr/_layouts/15/IsYatirim.Website/Common/Data.aspx/MaliTablo"
KEEP = {"1A", "2A", "2AA", "2BA", "2O", "2OA", "2ODB", "1Z", "3C", "3Z", "2N"}
HERE = Path(__file__).parent
RAW = HERE / "raw"; RAW.mkdir(exist_ok=True)
PERIODS = [(y, p) for y in range(2019, 2027) for p in (3, 6, 9, 12) if (y, p) <= (2026, 9)]

def fetch(code, group, periods):
    params = {"companyCode": code, "exchange": "TRY", "financialGroup": group}
    for i, (y, p) in enumerate(periods, 1):
        params[f"year{i}"] = y; params[f"period{i}"] = p
    for attempt in range(3):
        try:
            r = requests.get(URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=(5, 25))
            if r.ok:
                return r.json().get("value", [])
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (attempt + 1))
    return None

def one(ticker):
    out = RAW / f"{ticker}.json"
    if out.exists():
        return "cached"
    for group in ("XI_29", "UFRS"):
        items = {}
        got_any = False
        # The endpoint answers only requests for exactly four periods.
        chunks = [PERIODS[k:k + 4] for k in range(0, len(PERIODS), 4)]
        chunks[-1] = PERIODS[-4:]
        for chunk in chunks:
            rows = fetch(ticker, group, chunk)
            time.sleep(0.25)
            if rows is None:
                return "error"
            if not rows:
                continue
            got_any = True
            for row in rows:
                if row["itemCode"] not in KEEP:
                    continue
                for i, (y, p) in enumerate(chunk, 1):
                    v = row.get(f"value{i}")
                    if v not in (None, ""):
                        items.setdefault(row["itemCode"], {})[f"{y}/{p}"] = float(v)
        if got_any:
            out.write_text(json.dumps({"group": group, "items": items}), encoding="utf-8")
            return group
    out.write_text(json.dumps({"group": None, "items": {}}), encoding="utf-8")
    return "none"

if __name__ == "__main__":
    store = Store(HERE / "data")
    tickers = []
    for path in sorted((HERE / "data" / "prices").glob("*.parquet")):
        t = path.stem
        if t.startswith("XU") or t in {"BIST100"}:
            continue
        hist = eligibility_history(store.read_prices(t))
        if hist["eligible_pit"].astype(bool).any():
            tickers.append(t)
    print("ever eligible:", len(tickers), flush=True)
    counts = {}
    for n, t in enumerate(tickers, 1):
        status = one(t)
        counts[status] = counts.get(status, 0) + 1
        if n % 20 == 0:
            print(n, counts, flush=True)
    print("done", counts, flush=True)
