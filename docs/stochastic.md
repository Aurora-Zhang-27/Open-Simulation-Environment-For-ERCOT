# Scenario-based rolling optimisation

The 339 scored days of the one-year walk-forward (2025-12-19 .. 2026-11-30), 251 of them in the held-out window (2026-03-19 ..), in the setting of [the diagnostics](diagnostics.md): day-ahead + real time, 15-minute intervals, 100 MW / 200 MWh, no day-ahead position. Both capture definitions are shown; ✓ marks a paired day-by-day difference whose 95% interval excludes zero. Existing data only.

The scenario planner (`rtcb_gym/stochastic.py`) optimises expected revenue over about 30 price paths: the day's day-ahead prices (or the DA-anchored forecast) plus the real-time spread paths of the last 30 finished days at the same clock times. The next hour is one decision for all paths, later hours adapt path by path, so energy kept for a possible spike has value. Both variants were fixed before the run.

## What it shows

**Verdict: scenario-based optimisation does not beat the deterministic MPC
on day-ahead prices.** Over the year it earns less at both hubs; on the
held-out window it ties.

- **Over the year it loses.** At HB_WEST the DA-centred variant earns
  2.13M USD against 2.47M (48.1% against 55.8% of the real-time-only
  bound); the paired difference is −341k (95% interval −672k to −80k).
  The DA-anchored variant: −280k (−570k to −72k). HB_HOUSTON: −312k and
  −184k, both established.
- **On the held-out window it ties.** HB_WEST +15k (−74k to +118k) and
  −73k (−177k to +38k); HB_HOUSTON −33k and −57k; none established. So
  almost all of the loss is in the development window (December to March),
  which holds the January cold snap.
- **Why, as far as these runs show.** The scenarios are the last 30 days
  of spreads. After the cold snap they are full of spikes for a month, so
  the planner keeps energy back for spikes that did not come again. A
  two-stage plan also lets every later hour adapt with full knowledge of
  its own path, which overstates the value of waiting. The DA-centred
  variant also cycles more (1.71 against 1.35 a day).
- **What it did change.** Less of its remaining gap is in the price spikes
  (68% in the top 5% of intervals, against 85% for the deterministic MPC):
  it catches more of them, and loses more on ordinary days than it gains.
  Its tail is not better: worst 5% of days −7.2k against −3.5k at HB_WEST.
- **2026-01-26.** HB_WEST: DA-centred −10.7k, about the same as the
  deterministic MPC (−11.9k); the DA-anchored variant −59.3k, its worst day
  of the year.
- **What follows.** History-based scenarios carry the last regime into the
  next one. Two changes would address that without new data: scenarios
  weighted toward calm and stressed regimes by today's day-ahead price
  level (conditioning on the day, not just the calendar), and a multi-stage
  or decision-rule plan instead of two-stage, so waiting is not overvalued.
  Both are worth testing only on the development window first, as here.

## HB_WEST

| Strategy | Revenue | Capture, of DA + RT bound | Capture, of RT-only bound (95% CI) | Held-out: of RT-only bound | Minus MPC on DA, held-out (95% CI) | Worst day | Worst 5% of days, mean | Cycles/day | 2026-01-26 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MPC on DA prices | 2,474k | 26.7% | 55.8% (50–62) | 57.7% (52–63) | — | -11.9k | -3.5k | 1.35 | -11.9k |
| Scenario MPC (DA-centred) | 2,133k | 23.0% | 48.1% (38–57) | 58.2% (52–64) | +15k (-74k to +118k) | -15.1k | -7.2k | 1.71 | -10.7k |
| Scenario MPC (DA-anchored forecast) | 2,194k | 23.7% | 49.5% (40–58) | 55.4% (49–61) | -73k (-177k to +38k) | -59.3k | -6.1k | 1.32 | -59.3k |

## HB_HOUSTON

| Strategy | Revenue | Capture, of DA + RT bound | Capture, of RT-only bound (95% CI) | Held-out: of RT-only bound | Minus MPC on DA, held-out (95% CI) | Worst day | Worst 5% of days, mean | Cycles/day | 2026-01-26 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MPC on DA prices | 1,685k | 22.3% | 50.2% (45–55) | 50.9% (45–56) | — | -4.5k | -2.1k | 1.23 | 5.7k |
| Scenario MPC (DA-centred) | 1,374k | 18.2% | 40.9% (32–50) | 49.6% (42–56) | -33k (-127k to +70k) | -10.8k | -7.4k | 1.55 | 5.5k |
| Scenario MPC (DA-anchored forecast) | 1,501k | 19.9% | 44.7% (38–51) | 48.7% (42–54) | -57k (-148k to +36k) | -22.6k | -3.0k | 1.20 | -22.6k |

Consistency: the deterministic MPC on DA prices reproduces the published one-year revenue at every hub (HB_WEST 2,474,124 USD; HB_HOUSTON 1,685,188 USD).

## Where the remaining loss is (HB_WEST)

| Strategy | Gap to perfect foresight | In top 5% price intervals | In top 1% | On the worst 10% of days |
|---|---:|---:|---:|---:|
| MPC on DA prices | 1.96M | 84.8% | 56.9% | 54.6% |
| Scenario MPC (DA-centred) | 2.30M | 67.8% | 45.1% | 48.9% |
| Scenario MPC (DA-anchored forecast) | 2.24M | 79.9% | 54.1% | 54.1% |

## 2026-01-26, hour by hour (HB_WEST)

Hour-average prices (USD/MWh) and power (MW, + discharge).

| Hour | DA price | RT price | Perfect foresight MW | MPC on DA MW | Scenario (DA) MW | Scenario (anchored) MW |
|---:|---:|---:|---:|---:|---:|---:|
| 00 | 1,256 | 428 | +0 | +0 | +0 | -100 |
| 01 | 958 | 417 | +0 | -100 | -100 | -100 |
| 02 | 1,159 | 392 | +0 | -100 | -100 | -17 |
| 03 | 1,230 | 382 | -50 | -17 | -17 | +0 |
| 04 | 1,452 | 463 | +41 | +0 | +0 | +0 |
| 05 | 2,000 | 356 | -7 | +100 | +100 | +75 |
| 06 | 1,806 | 293 | +0 | +0 | +0 | -88 |
| 07 | 1,912 | 203 | +0 | +84 | +84 | +84 |
| 08 | 1,672 | 147 | +0 | +0 | +0 | +100 |
| 09 | 513 | 95 | +0 | +0 | +0 | -100 |
| 10 | 238 | 80 | +0 | +0 | +0 | -29 |
| 11 | 174 | 63 | +0 | +0 | +0 | -88 |
| 12 | 174 | 35 | +0 | +0 | +0 | +100 |
| 13 | 151 | 4 | +0 | +0 | +0 | -18 |
| 14 | 119 | 0 | -67 | -17 | -92 | -100 |
| 15 | 118 | -2 | -100 | -100 | -25 | +42 |
| 16 | 94 | 14 | -50 | -100 | -100 | -50 |
| 17 | 282 | 159 | +50 | -0 | +0 | +0 |
| 18 | 378 | 175 | +75 | +0 | +0 | +0 |
| 19 | 356 | 160 | +0 | +0 | +0 | +0 |
| 20 | 420 | 169 | +9 | +0 | +0 | +0 |
| 21 | 474 | 175 | +50 | +84 | +84 | +84 |
| 22 | 506 | 118 | +0 | +100 | +100 | +100 |
| 23 | 307 | 101 | +0 | +0 | +0 | -100 |

Reproduce: `python scripts/run_stochastic.py`, `python scripts/make_stochastic_report.py` (needs the full-year data, `configs/full_year*.yaml`). Data provided by [Grid Status](https://www.gridstatus.io).
