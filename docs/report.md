# One year of battery strategies in post-RTC+B ERCOT

HB_WEST, 2025-12-19 to 2026-11-30: 339 days, every day after a two-week warm-up following the RTC+B go-live (2025-12-05). A 100 MW / 200 MWh battery (85% round-trip, $2/MWh wear) bids hourly in the day-ahead market and dispatches every 15 minutes in real time. Walk-forward: each strategy uses only what was public before the day it trades, and anything it fits is refitted on that history; no parameter is tuned on the scored days.

## Strategies against perfect foresight

Capture rate = revenue / perfect foresight (day-ahead + real time) on the same days, an exact upper bound; the interval is a 95% block bootstrap over days. Risk columns are in USD per day. Battery wear is already netted out of revenue.

| Strategy | Revenue (USD) | Capture rate (95% CI) | Worst day | Worst 5% of days, mean | Daily std | Losing days | Battery wear | Cycles/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Perfect foresight (DA + RT) | 9,274k | 100.0% | 4k | 6k | 43k | 0% | 448k | 1.63 |
| Perfect foresight (RT only) | 4,436k | 47.8% (45–50) | 340 | 1k | 21k | 0% | 448k | 1.63 |
| DA schedule + forecast MPC | 2,319k | 25.0% (16–34) | -243k | -25k | 19k | 9% | 302k | 1.11 |
| DA schedule, delivered | 2,048k | 22.1% (16–28) | -241k | -17k | 18k | 7% | 369k | 1.35 |
| Forecast + MPC (learned forecast) | 2,275k | 24.5% (19–30) | -39k | -5k | 11k | 9% | 302k | 1.11 |
| MPC on DA prices | 2,474k | 26.7% (23–31) | -12k | -3k | 12k | 8% | 369k | 1.35 |
| Forecast + MPC (persistence) | 1,425k | 15.4% (11–20) | -31k | -11k | 10k | 23% | 448k | 1.63 |
| Rolling threshold (30 d) | 913k | 9.8% (7–13) | -6k | -4k | 6k | 21% | 148k | 0.39 |

## What it shows

- **Forecast + optimisation captures about a quarter of perfect foresight.**
  Rolling optimisation on the learned forecast earns 2.28M USD, 24.5% of the
  bound (95% interval 19–30%); at HB_HOUSTON 22.4% (18–27%). Against perfect
  foresight in real time only, the comparison most published capture rates
  use, that is 51% at both hubs.
- **A better forecast is worth 60% more revenue.** The same optimiser on
  persistence (same interval yesterday) captures 15.4% (11–20%). Compared
  day by day, the learned forecast earns 0.85M USD more (95% interval
  0.60–1.16M) and wins on 72% of days; at HB_HOUSTON 0.69M more
  (0.50–0.90M). Its error is 9 USD/MWh one hour ahead, against 23 for
  persistence.
- **The day-ahead price is the forecast to beat.** After the first hour it
  is more accurate than the learned forecast (14 against 15 USD/MWh at 1–4
  hours, 16 against 20 at 4–12 hours), and optimising on it alone (MPC on
  DA prices) captures 26.7% (23–31%). Against the learned forecast the
  day-by-day difference is not established (+0.20M, interval −0.06 to
  +0.51M): one year does not rank the best three strategies. A forecast
  that leans on the day-ahead price for later hours is the next step.
- **Similar averages, very different tails.** On 2026-01-26, in the cold
  snap, the day-ahead curve flipped from the day before (overnight from
  about 450 to 1,200–2,000 USD/MWh, evening from about 1,500 to 400). A
  schedule copied from the previous day bought the most expensive hours
  and sold the cheapest: −241k USD in one day, 40 times its average daily
  revenue. Its worst 5% of days average −17k; MPC on DA prices, with a
  higher capture rate, −3.5k. A day-ahead position needs a forecast of its
  own, or a limit price.
- **January is a fifth of the year.** The cold snap month holds 1.8M of
  the bound's 9.3M, and every causal strategy captured least there
  (2–17%). Capture rates over a quieter window, such as the 59-day test
  split of earlier versions, are not comparable with a full year.
- **Cycling is not earning.** The persistence optimiser cycles as much as
  perfect foresight (1.63 a day) for 15% of its revenue; the learned
  forecast cycles 1.11 a day and pays a third less battery wear.

## By month

Capture rate of the main strategies, month by month.

| Month | Perfect foresight (USD) | DA schedule + forecast MPC | Forecast + MPC (learned forecast) | MPC on DA prices | DA schedule, delivered | Forecast + MPC (persistence) |
|---|---:|---:|---:|---:|---:|---:|
| 2025-12 | 192k | 24.7% | 27.0% | 36.5% | 20.8% | 20.4% |
| 2026-01 | 1,807k | 1.7% | 11.1% | 17.3% | 6.7% | 6.1% |
| 2026-02 | 494k | 21.7% | 19.7% | 27.5% | 19.7% | 11.5% |
| 2026-03 | 811k | 21.2% | 21.8% | 29.6% | 17.1% | 10.5% |
| 2026-04 | 1,130k | 38.5% | 34.9% | 32.8% | 24.4% | 18.2% |
| 2026-05 | 588k | 38.7% | 26.9% | 24.4% | 25.9% | 8.1% |
| 2026-06 | 430k | 30.0% | 27.3% | 27.8% | 25.7% | 14.6% |
| 2026-07 | 460k | 47.8% | 33.0% | 29.6% | 43.8% | 23.1% |
| 2026-08 | 978k | 21.2% | 26.5% | 32.4% | 26.8% | 24.6% |
| 2026-09 | 820k | 38.0% | 34.1% | 27.6% | 30.8% | 24.0% |
| 2026-10 | 842k | 28.0% | 26.4% | 28.1% | 28.8% | 20.5% |
| 2026-11 | 722k | 27.2% | 23.1% | 23.0% | 21.3% | 13.9% |

## Forecast accuracy

Mean absolute error (USD/MWh) of forecasts made on the hour for later intervals of the same day, over the scored days.

| Forecast | 0-60 min ahead | 60-240 min ahead | 240-720 min ahead | 720-1440 min ahead |
|---|---:|---:|---:|---:|
| Learned forecast | 9.3 | 15.2 | 19.5 | 23.8 |
| Persistence (same interval yesterday) | 22.9 | 23.3 | 25.8 | 32.9 |
| Day-ahead price | 13.9 | 14.3 | 15.5 | 19.4 |

## Second hub

Revenue and capture rate (95% interval), same setup.

| Strategy | HB_WEST | HB_HOUSTON |
|---|---:|---:|
| Perfect foresight (DA + RT) | 9,274k, 100.0% | 7,562k, 100.0% |
| DA schedule + forecast MPC | 2,319k, 25.0% (16–34) | 1,909k, 25.2% (21–30) |
| Forecast + MPC (learned forecast) | 2,275k, 24.5% (19–30) | 1,695k, 22.4% (18–27) |
| MPC on DA prices | 2,474k, 26.7% (23–31) | 1,685k, 22.3% (19–26) |
| DA schedule, delivered | 2,048k, 22.1% (16–28) | 1,620k, 21.4% (18–25) |
| Forecast + MPC (persistence) | 1,425k, 15.4% (11–20) | 1,005k, 13.3% (10–18) |

## Limits

- Historical replay at a trading hub: the battery is a price-taker and is paid the hub price, not its own node's.
- Energy only in this report (no ancillary services), and wear as a flat cost per MWh.
- One year is one year: the interval reflects which days happened, not a different weather year.

Reproduce: `python scripts/download_data.py --config configs/full_year.yaml`, `python scripts/run_full_year.py`, `python scripts/make_report.py` (and the same with `configs/full_year_hb_houston.yaml`). Data provided by [Grid Status](https://www.gridstatus.io).
