"""KAP disclosure events turned into point-in-time per-stock features (research)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CLOSE = pd.Timedelta(hours=18)  # published at or after 18:00 -> usable from the next session

# event -> (subject regex, optional summary regex)
EVENTS = {
    "Buyback": (r"Payların Geri Alınması", None),
    "Insider": (r"^Pay Alım Satım Bildirimi", None),
    "NewBiz": (r"Yeni İş İlişkisi|İhale Süreci", None),
    "ODA": (r"^Özel Durum Açıklaması \(Genel\)", None),
    "Dividend": (r"Kar Payı Dağıtım", None),
    "Bonus": (r"Sermaye Artırımı", r"bedelsiz"),
    "Rights": (r"Sermaye Artırımı", r"bedelli|tahsisli"),
    "Breaker": (r"Devre Kesici", None),
    "Measure": (r"Tedbir|Brüt Takas|Açığa Satış", None),
    "Rumor": (r"Haber ve Söylentiler", None),
    "Asset": (r"Duran Varlık (Edinimi|Alımı|Satışı)", None),
    "Credit": (r"Kredi Derecelendirmesi", None),
}
WINDOWS = {
    "Buyback": (20,), "Insider": (20,), "NewBiz": (20,), "ODA": (5, 20), "Dividend": (60,),
    "Bonus": (60,), "Rights": (60,), "Breaker": (20,), "Measure": (60,), "Rumor": (20,),
    "Asset": (60,), "Credit": (60,),
}
KAP_FEATURES = tuple(f"K_{e}_{w}" for e, ws in WINDOWS.items() for w in ws) + ("K_All_5",)


def load_events(raw: Path) -> pd.DataFrame:
    """One row per (disclosure, ticker, event) with its publish timestamp."""
    records = []
    for path in sorted(raw.glob("*.json")):
        for x in json.loads(path.read_text(encoding="utf-8")):
            codes = x.get("relatedStocks") or x.get("stockCodes") or ""
            tickers = {c.strip().split(".")[0] for c in re.split(r"[,;]", codes) if c.strip()}
            if not tickers:
                continue
            subject, summary = x.get("subject") or "", (x.get("summary") or "")
            kinds = ["All"] + [name for name, (subj, summ) in EVENTS.items()
                               if re.search(subj, subject) and (summ is None or re.search(summ, summary, re.I))]
            for t in tickers:
                for k in kinds:
                    records.append((x["disclosureIndex"], x["publishDate"], t, k))
    ev = pd.DataFrame(records, columns=["id", "published", "ticker", "event"]).drop_duplicates(["id", "ticker", "event"])
    ev["published"] = pd.to_datetime(ev["published"], format="%d.%m.%Y %H:%M:%S")
    return ev


def assign_sessions(events: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Session from which each disclosure is known before that session's close."""
    day = events["published"].dt.normalize()
    after_close = events["published"] - day >= CLOSE
    first_day = day + pd.to_timedelta(after_close.astype(int), unit="D")
    position = calendar.searchsorted(first_day.values, side="left")
    out = events.assign(pos=position)
    return out[(out["pos"] < len(calendar)) & (first_day >= calendar[0]).values]


def add_kap(rows: pd.DataFrame, events: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    ev = assign_sessions(events, calendar)
    counts = ev.groupby(["ticker", "event", "pos"]).size()
    rows = rows.copy()
    pos = calendar.get_indexer(rows["date"])
    for event in ["All"] + list(EVENTS):
        windows = (5,) if event == "All" else WINDOWS[event]
        sub = counts.xs(event, level="event") if event in counts.index.get_level_values("event") else None
        for w in windows:
            col = f"K_{event}_{w}"
            if sub is None:
                rows[col] = 0.0
                continue
            # cumulative count per ticker over session positions
            values = np.zeros(len(rows))
            for ticker, idx in rows.groupby("ticker").indices.items():
                if ticker not in sub.index.get_level_values(0):
                    continue
                s = sub.xs(ticker)
                dense = np.zeros(len(calendar) + 1)
                np.add.at(dense, s.index.values + 1, s.values)
                cum = np.cumsum(dense)  # cum[p+1] = events with pos <= p
                p = pos[idx]
                values[idx] = cum[p + 1] - cum[np.maximum(p + 1 - w, 0)]
            rows[col] = values
    return rows
