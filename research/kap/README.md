# KAP disclosure events — experiment (29 Nov 2026, not adopted)

**Source:** `POST https://www.kap.org.tr/tr/api/disclosure/members/byCriteria`. This is the endpoint behind kap.org.tr's own disclosure search.
- A single query returns at most 2000 rows, so `fetch_kap.py` queries week by week and splits a capped week into days.
- KAP answers bursts with HTTP 429. Run one worker only, with a 2.5 s pause between requests.
- 2021-10 → 2026-11 took 269 weekly files and produced about 640k (disclosure, ticker, event) rows.

**Point-in-time:** a disclosure published before 18:00 counts for that session. One published at or after 18:00, or on a non-trading day, counts from the next session.

**Features** (`kap.py`): per-stock counts over 5, 20 or 60 sessions of these events:
- buyback, insider trade notice, new business or tender
- general special-situation disclosure (ÖDA)
- dividend, bonus issue, rights or private issue
- circuit breaker, exchange/regulator measure, rumour response
- asset purchase or sale, credit rating
- all disclosures

## Results

**Factor ICs**, measured on non-overlapping days (every 5th session) for eligible stocks, Jan 2022 – Nov 2026:
- Only one feature is clearly significant: circuit-breaker count, IC −0.046 (t −3.2). It is a volatility proxy the price features already carry.
- Bonus issue (t −1.9) and new business (t −2.1) are borderline negative.
- Buyback and insider notices carry no signal (|t| < 1).

**Walk-forward**, last 250 sessions:

| recipe | top-10 excess | hit | top-5 excess | IC | quintile spread |
|---|---|---|---|---|---|
| champion | −0.07% | 51% | +0.12% | 0.080 | 1.04% |
| champion + KAP | −0.47% | 46% | −0.26% | 0.076 | 0.86% |
| v4_cs | −0.10% | 45% | −0.09% | 0.121 | 1.37% |
| v4 + KAP, cs | −0.21% | 46% | −0.26% | 0.116 | 1.22% |

Adding KAP lowers the spread and the IC in both pairs:
- champion: p = 0.01
- v4: p_pick = 0.009, p_ic = 0.007

On non-overlapping days the champion + KAP top-10 is worse (t −2.0).

**Verdict:** not adopted. The events either duplicate what prices already show or are too noisy at a 5-day horizon.
