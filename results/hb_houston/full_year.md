# RTCB-Gym, one year walk-forward: HB_HOUSTON

Operating days 2025-12-19 .. 2026-11-30 (339 scored). Day-ahead + real time, 15-minute intervals. Battery 100 MW / 200 MWh, 85% round-trip efficiency, $2/MWh wear cost, every day starts empty. Every strategy uses only what was known before each day; nothing is tuned on the scored days.

SHA-256 of the cleaned data:

- real-time prices: `ddf50d9d6131be76eca8cf2403f84ffe7787df4ca4114ddba6986c70b8af9d9f`
- day-ahead prices: `957761361a5823076f7eb0b81911433541ae782b8f33a8f47426aa2f8a9d3dcb`

| Strategy | Revenue (USD) | Capture rate (95% CI) | Worst day | Worst 5% of days, mean | Daily std | Losing days | Battery wear | Cycles/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Perfect foresight (DA + RT) | 7,562k | 100.0% | 4k | 5k | 33k | 0% | 433k | 1.59 |
| Perfect foresight (RT only) | 3,359k | 44.4% (40–48) | 279 | 1k | 15k | 0% | 433k | 1.59 |
| DA schedule + forecast MPC | 1,909k | 25.2% (21–30) | -54k | -7k | 11k | 9% | 277k | 1.02 |
| DA schedule, delivered | 1,620k | 21.4% (18–25) | -65k | -6k | 11k | 9% | 336k | 1.23 |
| Forecast + MPC (learned forecast) | 1,695k | 22.4% (18–27) | -5k | -2k | 9k | 10% | 277k | 1.02 |
| Forecast + MPC (DA-anchored) | 1,664k | 22.0% (18–26) | -15k | -1k | 8k | 7% | 247k | 0.91 |
| MPC on DA prices | 1,685k | 22.3% (19–26) | -5k | -2k | 9k | 13% | 335k | 1.23 |
| Forecast + MPC (persistence) | 1,005k | 13.3% (10–18) | -20k | -8k | 8k | 29% | 433k | 1.59 |
| Rolling threshold (30 d) | 476k | 6.3% (5–8) | -6k | -5k | 4k | 25% | 202k | 0.63 |

Data provided by [Grid Status](https://www.gridstatus.io).
