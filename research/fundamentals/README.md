# Fundamentals experiment (2026-11-29) — not adopted

Question: do İş Yatırım quarterly statements (E/P, B/P, ROE, ROA, profit and
sales growth, net margin, leverage, current ratio; point-in-time, public 76
days after period end) improve the ranking?

Data: 508 ever-eligible tickers, 2019Q1–2026Q3 (479 non-financial, 16 banks,
12 without statements). Coverage of eligible rows in the last 250 sessions:
90–95 %. `jarvis/fundamentals.py` on this branch is the package version
(8 tests).

Results, last 250 sessions, same walk-forward as `jarvis.compare`:

| recipe | top-5 excess | rank IC | quintile spread | hit |
|---|---|---|---|---|
| champion (v1, sign) | +0.12 % | 0.080 | 1.04 % | 48 % |
| champion + fundamentals | −0.31 % | 0.084 | 0.86 % | 45 % |
| v4, cs_median | −0.09 % | 0.121 | 1.37 % | 46 % |
| v4 + fundamentals, cs_median | +0.23 % | 0.112 | 1.24 % | 56 % |
| fundamentals only, cs_median | −0.72 % | 0.063 | 0.66 % | 36 % |

- Shuffled-label controls are clean (rank IC ≈ 0): no leak.
- Fundamentals alone carry signal (factor_ic.txt: E/P IC 0.058, t 5.9; ROE
  0.043, t 4.9 over five years), but inside the model they add nothing
  reliable: v4+fund vs v4 differs by −0.009 rank IC and +0.32 pt top-5 excess,
  neither significant on non-overlapping days (P 0.31 and 0.44).
- The gain over the champion comes from v4 + cs_median, which the weekly
  search already tries; it keeps failing the earlier-period confirmation.
- Equal-weight factor composites (composite.txt): higher rank IC, worse top
  picks, advantage only in the latest 60 sessions.
