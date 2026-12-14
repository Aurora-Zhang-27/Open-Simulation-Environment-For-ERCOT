# Regime-conditioned scenarios

The scenario planner of [stochastic.md](stochastic.md), with one change: instead of the last 30 days, its scenarios are the spread paths of the past finished days whose day-ahead prices looked most like today's (published the afternoon before). Same setting as before: one-year walk-forward, day-ahead + real time, 15-minute intervals, 100 MW / 200 MWh, no day-ahead position; both capture definitions; ✓ marks a paired day-by-day difference whose 95% interval excludes zero. Existing data only.

Chosen on the development window (2025-12-19 .. 2026-03-18, HB_WEST) among 8 settings, by revenue: **level** similarity, scenario days from **post-RTC+B** history, **k = 20**. The held-out window was run once, with that setting, at both hubs.

## What it shows

**Verdict: conditioning on the day's day-ahead prices removes the scenario
planner's loss, but it still does not beat MPC on day-ahead prices.** It
now ties: no difference is established at either hub, on the held-out
window or over the year.

- **The fix works for what it targeted.** The unconditioned scenarios lost
  about 356k USD to MPC on DA prices on the development window (the month
  after the cold snap); with scenarios drawn from days whose day-ahead
  prices looked like today's, the same window gives +14k at HB_WEST and +5k
  at HB_HOUSTON. Over the year, HB_WEST goes from −341k to −3k.
- **On the held-out window it is a tie, slightly behind.** HB_WEST: 57.1% of
  the real-time-only bound (28.0% of the DA + RT bound) against 57.7%
  (28.3%) for MPC on DA prices; difference −17k (95% interval −91k to
  +62k), better on 39% of days. HB_HOUSTON: 48.8% against 50.9%, −54k
  (−113k to +8k). It wins fewer days but larger ones.
- **Its tail is a little better.** HB_WEST worst day −8.8k against −11.9k,
  worst 5% of days −2.7k against −3.5k, and 2026-01-26 −8.1k against
  −11.9k. HB_HOUSTON is about the same as MPC on DA prices. It cycles more
  (1.51 and 1.40 a day against 1.35 and 1.23).
- **Older history hurts.** Every setting that drew scenarios from before
  RTC+B lost 100k–200k on the development window: those spreads come from a
  different market and mislead the planner. Similarity by day-ahead level
  did slightly better than by the full 24-hour profile, and 20 scenario
  days better than 10.
- **Where this leaves the search.** Three ways of improving on optimising
  against the day-ahead prices directly have now tied or lost: a better
  point forecast, unconditioned scenarios, and regime-conditioned
  scenarios. On this data, the day-ahead price is a hard benchmark for
  real-time dispatch without a day-ahead position. The one gain that has
  held up so far is taking a day-ahead position (the joint energy + ECRS bid
  in `results/<hub>/full_year_cooptimized.json`).

On 9 days per hub (the first week, before 20 past days exist, and the two
DST days) the planner had no scenarios and planned on the day-ahead prices
alone, i.e. like MPC on DA prices.

## Held-out result

| Hub | Window | Days | Regime scenario MPC: of DA + RT bound | of RT-only bound | MPC on DA prices: of DA + RT / of RT-only | Minus MPC on DA prices (95% CI) | Better on |
|---|---|---:|---:|---:|---:|---:|---:|
| HB_WEST | held-out | 251 | 28.0% (25–31) | 57.1% (52–62) | 28.3% / 57.7% | -17k (-91k to +62k) | 38.6% |
| HB_WEST | development | 88 | 23.6% (17–36) | 52.2% (42–68) | 23.1% / 51.2% | +14k (-31k to +67k) | 48.9% |
| HB_WEST | year | 339 | 26.6% (23–31) | 55.7% (50–61) | 26.7% / 55.8% | -3k (-93k to +90k) | 41.3% |
| HB_HOUSTON | held-out | 251 | 22.7% (19–26) | 48.8% (42–54) | 23.7% / 50.9% | -54k (-113k to +8k) | 38.2% |
| HB_HOUSTON | development | 88 | 18.8% (12–29) | 48.4% (39–59) | 18.5% / 47.8% | +5k (-15k to +24k) | 53.4% |
| HB_HOUSTON | year | 339 | 21.6% (18–26) | 48.7% (43–54) | 22.3% / 50.2% | -49k (-111k to +17k) | 42.2% |

## Risk

| Hub | Strategy | Worst day | Worst 5% of days, mean | Daily std | Cycles/day | 2026-01-26 |
|---|---|---:|---:|---:|---:|---:|
| HB_WEST | Regime scenario MPC | -8.8k | -2.7k | 12.7k | 1.51 | -8.1k |
| HB_WEST | MPC on DA prices | -11.9k | -3.5k | 12.0k |  | -11.9k |
| HB_HOUSTON | Regime scenario MPC | -5.4k | -2.1k | 9.1k | 1.40 | 5.2k |
| HB_HOUSTON | MPC on DA prices | -4.5k | -2.1k | 8.7k |  | 5.7k |

## Development-window choice (HB_WEST)

"level" compares the day-ahead mean and peak, "profile" the 24-hour curve (after an arcsinh transform that compresses scarcity prices). For reference, the unconditioned scenarios (last 30 days) lost about 356k USD to MPC on DA prices on this window.

| Similarity | Scenario days from | k | Revenue | Minus MPC on DA prices | Share of scenarios before RTC+B | Cycles/day |
|---|---|---:|---:|---:|---:|---:|
| level **(chosen)** | post-RTC+B | 20 | 678k | +14k | 0.0% | 1.62 |
| profile | post-RTC+B | 20 | 669k | +5k | 0.0% | 1.60 |
| level | post-RTC+B | 10 | 628k | -36k | 0.0% | 1.61 |
| profile | post-RTC+B | 10 | 613k | -51k | 0.0% | 1.63 |
| profile | with pre-RTC+B | 10 | 562k | -102k | 89.1% | 1.74 |
| profile | with pre-RTC+B | 20 | 555k | -109k | 91.5% | 1.70 |
| level | with pre-RTC+B | 20 | 475k | -189k | 95.2% | 1.98 |
| level | with pre-RTC+B | 10 | 465k | -200k | 95.2% | 2.01 |

Reproduce: `python scripts/run_regime.py --stage dev`, `python scripts/run_regime.py --stage final`, `python scripts/make_regime_report.py`. Data provided by [Grid Status](https://www.gridstatus.io).
