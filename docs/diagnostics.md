# Forecast diagnostics: data or model?

HB_WEST, the 339 scored days of the one-year walk-forward (2025-12-19 .. 2026-11-30), 251 of them in the held-out window (2026-03-19 ..). Day-ahead + real time, 15-minute intervals, 100 MW / 200 MWh, no day-ahead position: every strategy is rolling optimisation in real time, so the natural benchmark is perfect foresight in real time only. Both capture definitions are shown. ✓ marks a paired day-by-day difference whose 95% interval excludes zero.

## What it shows

**Verdict: the forecast is limited by the model and the decision rule, not
by missing data.** Neither the actual fundamentals nor five times more
history moves revenue; what is lost is almost entirely the price spikes.

- **Even the answers don't help this model.** Adding the realized net load,
  the load surprise (actual minus ERCOT's forecast), outages and a
  tight-supply term to the forecast lowers capture instead of raising it:
  52.3% of the real-time-only bound with a Huber fit and 38.4% with least
  squares, against 55.1% without them (paired difference over the year
  −124k USD, interval −248k to −28k; least squares −743k). Forecast error
  does not fall either (14.8 against 14.4 USD/MWh). Scarcity is in that
  information, but it shows up as rare, nonlinear spikes, and a linear
  forecast with deterministic rolling optimisation turns it into noise.
  This does not show that fundamentals are useless; it shows this model
  class cannot use them.
- **More data does not help.** Training on the last 1, 2, 3 or 5 years
  (reaching back before RTC+B) gives 54.7%–55.7% of the real-time-only
  bound, against 55.1% on post-RTC+B history alone; no difference is
  established, on the year or the held-out window. Older history makes the
  forecast slightly less accurate (14.5 → 15.0 USD/MWh).
- **The loss is the spikes.** 85%–89% of the gap to perfect foresight comes
  from the 5% most expensive intervals, 57%–59% from the top 1%, and over
  half from the worst 10% of days. The 16:00–21:00 evening window holds
  only 20%–24%; the largest hourly gaps are the winter morning ramp
  (06:00–08:00) and 21:00. Forecast error is 115 USD/MWh in the top 5% of
  intervals against 9 elsewhere, and spikes are under-forecast by 25 on
  average.
- **2026-01-26.** Perfect foresight earned +40k in real time; MPC on DA
  prices −12k, the DA-anchored forecast −44k, the oracle −49k. Day-ahead
  prices of 1,200–2,000 USD/MWh for the early morning told every
  forecast-driven strategy to buy overnight (at about 400) and sell after
  dawn, but real time fell to 150–350: the day-ahead market priced a
  scarcity that did not arrive. Anchoring on the day-ahead price amplified
  the mistake, and knowing the fundamentals did not prevent it.
- **What follows.** Better point forecasts and more history are the wrong
  levers. The candidates are a decision rule that values holding energy
  for possible spikes (scenario or quantile-based optimisation), and a
  nonlinear scarcity model; the oracle test above is the cheap way to
  check the second before building it.

## 1. Feeding in the answers (oracle fundamentals)

The DA-anchored forecast, plus the *realized* net load, load minus ERCOT's load forecast, outage capacity and a tight-supply hinge for the target interval. These are not known in advance: this is an upper bound on what better fundamentals forecasts could add, not a strategy.

| Forecast behind the rolling optimisation | Revenue | Capture, of DA + RT bound | Capture, of RT-only bound (95% CI) | Minus MPC on DA prices, held-out days (95% CI) | Forecast MAE (USD/MWh) |
|---|---:|---:|---:|---:|---:|
| MPC on DA prices | 2,474k | 26.7% | 55.8% (50–62) | — |  |
| DA-anchored (post-RTC+B history) | 2,446k | 26.4% | 55.1% (46–63) | +42k (-36k to +131k) | 14.4 |
| oracle fundamentals (Huber) | 2,322k | 25.0% | 52.3% (43–61) | -33k (-161k to +85k) | 14.8 |
| oracle fundamentals (least squares) | 1,703k | 18.4% | 38.4% (30–47) | -505k (-734k to -312k) ✓ | 19.2 |

## 2. Learning curve

The same DA-anchored forecaster, trained on the last 1, 2, 3 or 5 years before each weekly refit. Only one year after RTC+B exists, so longer windows reach into the previous market design (pre-RTC+B prices 2020-12-05 .. 2025-12-04, used for training only).

| Forecast behind the rolling optimisation | Revenue | Capture, of DA + RT bound | Capture, of RT-only bound (95% CI) | Minus MPC on DA prices, held-out days (95% CI) | Forecast MAE (USD/MWh) |
|---|---:|---:|---:|---:|---:|
| post-RTC+B history only (expanding) | 2,446k | 26.4% | 55.1% (46–63) | +42k (-36k to +131k) | 14.4 |
| last 1 year | 2,436k | 26.3% | 54.9% (46–64) | +54k (-30k to +160k) | 14.5 |
| last 2 years | 2,425k | 26.1% | 54.7% (45–64) | +45k (-58k to +156k) | 14.6 |
| last 3 years | 2,465k | 26.6% | 55.6% (47–64) | +64k (-31k to +176k) | 14.9 |
| last 5 years | 2,472k | 26.7% | 55.7% (47–64) | +76k (-23k to +192k) | 15.0 |

## 3. Where the loss is

The gap is perfect foresight (real time only) minus the strategy, per interval, summed. Shares can exceed 100% elsewhere when a strategy beats perfect foresight's interval revenue in some intervals (it never does over a day).

| Strategy | Gap to perfect foresight | In top 5% price intervals | In top 1% | In 16:00-21:00 local | On the worst 10% of days |
|---|---:|---:|---:|---:|---:|
| MPC on DA prices | 1.96M | 84.8% | 56.9% | 23.8% | 54.6% |
| DA-anchored (post-RTC+B history) | 1.99M | 88.5% | 59.3% | 20.3% | 57.4% |
| oracle fundamentals (least squares) | 2.73M | 80.7% | 50.1% | 51.3% | 53.5% |

Forecast error, for forecasts made on the hour for the rest of the day:

| Forecast | MAE, all | MAE, top 5% prices | MAE, other intervals | Share of error in top 5% | Mean error in top 5% | Day-ahead price MAE |
|---|---:|---:|---:|---:|---:|---:|
| DA-anchored (post-RTC+B history) | 14.4 | 115.1 | 9.1 | 40.0% | -25.3 | 15.6 |
| oracle fundamentals (Huber) | 14.8 | 124.8 | 9.1 | 42.0% | -25.3 | 15.6 |
| oracle fundamentals (least squares) | 19.2 | 144.2 | 12.6 | 37.5% | -28.8 | 15.6 |
| DA-anchored, 1 year | 14.5 | 119.7 | 9.0 | 41.3% | -20.9 | 15.6 |
| DA-anchored, 2 years | 14.6 | 121.9 | 9.0 | 41.7% | -19.5 | 15.6 |
| DA-anchored, 3 years | 14.9 | 124.8 | 9.1 | 41.9% | -18.3 | 15.6 |
| DA-anchored, 5 years | 15.0 | 125.2 | 9.2 | 41.8% | -19.8 | 15.6 |

### 2026-01-26, hour by hour

Hour-average prices (USD/MWh) and power (MW, + discharge), and revenue per hour (USD).

| Hour | DA price | RT price | Perfect foresight MW | MPC on DA MW | DA-anchored MW | Oracle (LS) MW | Perfect foresight USD | MPC on DA USD | DA-anchored USD | Oracle (LS) USD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 1,256 | 428 | +0 | +0 | -100 | -100 | 0 | 0 | -43,002 | -43,002 |
| 01 | 958 | 417 | +0 | -100 | -100 | -100 | 0 | -41,920 | -41,920 | -41,920 |
| 02 | 1,159 | 392 | +0 | -100 | -17 | -17 | 0 | -39,441 | -6,903 | -6,903 |
| 03 | 1,230 | 382 | -50 | -17 | +0 | +0 | -18,421 | -7,189 | 0 | 0 |
| 04 | 1,452 | 463 | +41 | +0 | +0 | +0 | 23,447 | 0 | 0 | 0 |
| 05 | 2,000 | 356 | -7 | +100 | +46 | +0 | 1,768 | 35,361 | 16,114 | 0 |
| 06 | 1,806 | 293 | +0 | +0 | -54 | +0 | 0 | 0 | -18,364 | 0 |
| 07 | 1,912 | 203 | +0 | +84 | +84 | +84 | 0 | 16,926 | 16,926 | 16,926 |
| 08 | 1,672 | 147 | +0 | +0 | +100 | +100 | 0 | 0 | 14,524 | 14,524 |
| 09 | 513 | 95 | +0 | +0 | -8 | -4 | 0 | 0 | -1,532 | -625 |
| 10 | 238 | 80 | +0 | +0 | -25 | -4 | 0 | 0 | -2,820 | -496 |
| 11 | 174 | 63 | +0 | +0 | -25 | -75 | 0 | 0 | -1,825 | -4,816 |
| 12 | 174 | 35 | +0 | +0 | +0 | -100 | 0 | 0 | 0 | -3,650 |
| 13 | 151 | 4 | +0 | +0 | +0 | -42 | 0 | 0 | 0 | -486 |
| 14 | 119 | 0 | -67 | -17 | -100 | +0 | -129 | -29 | -200 | 0 |
| 15 | 118 | -2 | -100 | -100 | +3 | +0 | -39 | -39 | -12 | 0 |
| 16 | 94 | 14 | -50 | -100 | -75 | +0 | -59 | -1,570 | -137 | 0 |
| 17 | 282 | 159 | +50 | -0 | +0 | +0 | 9,795 | -0 | 0 | 0 |
| 18 | 378 | 175 | +75 | +0 | +0 | +0 | 13,070 | 0 | 0 | 0 |
| 19 | 356 | 160 | +0 | +0 | +0 | +0 | 0 | 0 | 0 | 0 |
| 20 | 420 | 169 | +9 | +0 | +0 | +0 | 1,600 | 0 | 0 | 0 |
| 21 | 474 | 175 | +50 | +84 | +84 | +34 | 8,997 | 14,405 | 14,405 | 5,679 |
| 22 | 506 | 118 | +0 | +100 | +100 | +100 | 0 | 11,642 | 11,642 | 11,642 |
| 23 | 307 | 101 | +0 | +0 | -4 | +46 | 0 | 0 | -574 | 4,485 |

Consistency check: the DA-anchored run reproduces the published one-year revenue (2,445,799 USD; rerun 2,445,799).

Reproduce: `python scripts/download_history.py`, `python scripts/run_diagnostics.py`, `python scripts/make_diagnostics_report.py`. Data provided by [Grid Status](https://www.gridstatus.io).
