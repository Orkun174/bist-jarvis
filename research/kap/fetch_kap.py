"""Download every KAP company disclosure, one file per day (research scratch)."""
import json, sys, time, pathlib, datetime as dt
import requests

URL = "https://www.kap.org.tr/tr/api/disclosure/members/byCriteria"
OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
START = dt.date.fromisoformat(sys.argv[2]); END = dt.date.fromisoformat(sys.argv[3])
KEEP = ("publishDate", "disclosureClass", "disclosureType", "subject", "summary",
        "stockCodes", "relatedStocks", "disclosureIndex", "isLate")
BASE = {"memberType": "IGS", "mkkMemberOidList": [], "inactiveMkkMemberOidList": [], "disclosureClass": "",
        "subjectList": [], "isLate": "", "mainSector": "", "sector": "", "subSector": "", "marketOid": "",
        "index": "", "bdkReview": "", "bdkMemberOidList": [], "year": "", "term": "", "ruleType": "",
        "period": "", "fromSrc": False, "srcCategory": "", "disclosureIndexList": []}
s = requests.Session(); s.headers.update({"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"})

def query(day, cls="", to=None):
    body = dict(BASE, fromDate=day, toDate=to or day, disclosureClass=cls)
    for attempt in range(12):
        try:
            r = s.post(URL, data=json.dumps(body), timeout=90)
            if r.status_code == 429:
                print("429, waiting", 60 * (attempt + 1), flush=True); time.sleep(60 * (attempt + 1)); continue
            r.raise_for_status(); time.sleep(2.5); return r.json()
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(day)


def save(path, rows):
    path.write_text(json.dumps([{k: x.get(k) for k in KEEP} for x in rows], ensure_ascii=False), encoding="utf-8")


if len(sys.argv) > 4 and sys.argv[4] == "weekly":
    day = START
    while day <= END:
        last = min(day + dt.timedelta(days=6), END)
        path = OUT / f"w{day}_{last}.json"
        if not path.exists():
            rows = query(str(day), to=str(last))
            if len(rows) >= 2000:
                rows = []
                d = day
                while d <= last:
                    part = query(str(d))
                    if len(part) >= 2000:
                        part = [x for c in ("ODA", "DKB", "DG", "FR") for x in query(str(d), c)]
                    rows += part; d += dt.timedelta(days=1)
                print(day, "split", len(rows), flush=True)
            save(path, rows)
        print(day, flush=True)
        day = last + dt.timedelta(days=1)
    print("done", flush=True); sys.exit()

day = START
while day <= END:
    path = OUT / f"{day}.json"
    if not path.exists():
        rows = query(str(day))
        if len(rows) >= 2000:
            rows = [x for c in ("ODA", "DKB", "DG", "FR") for x in query(str(day), c)]
            print(day, "capped -> split", len(rows), flush=True)
        path.write_text(json.dumps([{k: x.get(k) for k in KEEP} for x in rows], ensure_ascii=False), encoding="utf-8")
        time.sleep(0.3)
    if day.day == 1: print(day, flush=True)
    day += dt.timedelta(days=1)
print("done", flush=True)
