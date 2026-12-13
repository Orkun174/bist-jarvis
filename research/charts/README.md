# Chart indicators and crossover signals (13 Dec 2026)

What happened on BIST after each signal, and whether the indicators help the model.
Indicator code: `jarvis/technicals.py`, TradingView default settings.

To rerun, unpack the `data` branch into `research/charts/data`, then run `events.py`, `model_test.py` and `bb4h.py` in that order.

## After each signal

146,863 eligible stock-days, 14 Nov 2022 to 11 Dec 2026. Entry is the next open, no costs.
"vs avg" is the gain minus the average eligible stock on the same day. Weekly signals count from the week's close.

| Signal | n | 10-day gain | rose | vs avg, 10 days | vs avg, 20 days (t) |
|---|---|---|---|---|---|
| All eligible stocks | 146,863 | +0.44% | 48% | 0 | 0 |
| Daily EMA-5 over EMA-8 | 6,467 | +0.39% | 47% | +0.19% | +0.27% (-0.4) |
| Daily EMA-5 over EMA-13 | 5,039 | +0.09% | 46% | +0.03% | +0.11% (0.4) |
| Daily EMA-9 over EMA-21 | 2,909 | -0.44% | 44% | -0.12% | +0.03% (0.3) |
| Weekly EMA-5 over EMA-8 | 1,467 | -0.01% | 46% | -0.51% | -0.09% (0.8) |
| Weekly EMA-5 over EMA-13 | 1,169 | +0.74% | 48% | -0.05% | +0.11% (1.0) |
| Weekly EMA-9 over EMA-21 | 753 | +1.01% | 51% | -0.10% | -0.32% (-0.2) |
| Weekly KAMA-10 nears SMA-50 from below | 1,566 | +0.76% | 48% | +0.18% | +0.23% (0.0) |
| Weekly KAMA-10 above SMA-50 | 98,313 | +0.79% | 50% | +0.18% | +0.33% (2.4) |
| Supertrend turns up (daily) | 1,938 | -0.19% | 45% | -0.44% | -0.26% (-0.1) |
| Above the Ichimoku cloud (daily) | 64,343 | +1.10% | 51% | +0.31% | +0.53% (1.8) |
| Below AVWAP (daily) | 48,797 | -0.10% | 46% | -0.36% | -0.69% (-3.3) |
| Close above the upper Bollinger band | 11,670 | +0.35% | 48% | -0.41% | -0.10% (-1.0) |
| Close below the lower Bollinger band | 7,187 | -0.10% | 49% | -0.58% | -1.00% (-2.3) |

- The EMA crossovers did not separate stocks from the average on either time frame.
- Below AVWAP is the clearest reading: negative at 5, 10 and 20 days and in both halves of the period.
- 4-hour Bollinger (since June 2024): closes below the lower band trailed by 0.24% over 5 days (t -2.2). Closes above the upper band showed nothing clear.
- The monthly KAMA-10 / SMA-50 approach cannot be judged: five years of data contain 57 cases.
- 25 signals at three horizons were tested, so a |t| near 2 is expected by chance here and there. Only the AVWAP reading is well beyond that.
- t is computed on daily averages with Newey-West errors, the gains on stock-days, so a small gain and its t can differ in sign.

AVWAP is anchored at the lowest low of the last 252 sessions.

## Inside the model

Walk-forward over the last 250 sessions, 12 chart features added.

| Recipe | top-5 net excess | rank IC | quintile spread | bottom-5 excess |
|---|---|---|---|---|
| champion (v1) | +0.19% | 0.072 | 0.88% | -1.76% |
| v1 + chart | +0.19% | 0.084 | 1.01% | -1.90% |
| v4, cs_median | +0.01% | 0.121 | 1.34% | -2.85% |
| v4 + chart, cs_median | +0.11% | 0.121 | 1.32% | -2.04% |

v1 + chart beat the champion in all three sub-periods (spread +0.15, +0.08, +0.14 points), but on non-overlapping days the gain has t 1.6, and the top-5 return did not move. It joins the weekly exam as feature set v5 and does not replace the champion here. On v4 the indicators added nothing.
