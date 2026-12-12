# RTCB-Gym, one year walk-forward: HB_WEST

Operating days 2025-12-19 .. 2026-11-30 (339 scored). Day-ahead + real time, 15-minute intervals. Battery 100 MW / 200 MWh, 85% round-trip efficiency, $2/MWh wear cost, every day starts empty. Every strategy uses only what was known before each day; nothing is tuned on the scored days.

SHA-256 of the cleaned data:

- real-time prices: `2df98f46b167456e4127665a5e75781238cd866e79e26413eb73fc3507f0fd06`
- day-ahead prices: `bf0b36f0be5ee9535c6ba3d66757dafc26b9d07b190788b53f70b94e93548286`

| Strategy | Revenue (USD) | Capture rate (95% CI) | Worst day | Worst 5% of days, mean | Daily std | Losing days | Battery wear | Cycles/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Perfect foresight (DA + RT) | 9,274k | 100.0% | 4k | 6k | 43k | 0% | 448k | 1.63 |
| Perfect foresight (RT only) | 4,436k | 47.8% (45–50) | 340 | 1k | 21k | 0% | 448k | 1.63 |
| DA schedule + forecast MPC | 2,319k | 25.0% (16–34) | -243k | -25k | 19k | 9% | 302k | 1.11 |
| DA schedule, delivered | 2,048k | 22.1% (16–28) | -241k | -17k | 18k | 7% | 369k | 1.35 |
| Forecast + MPC (learned forecast) | 2,275k | 24.5% (19–30) | -39k | -5k | 11k | 9% | 302k | 1.11 |
| Forecast + MPC (DA-anchored) | 2,446k | 26.4% (21–32) | -44k | -4k | 12k | 4% | 276k | 1.00 |
| MPC on DA prices | 2,474k | 26.7% (23–31) | -12k | -3k | 12k | 8% | 369k | 1.35 |
| Forecast + MPC (persistence) | 1,425k | 15.4% (11–20) | -31k | -11k | 10k | 23% | 448k | 1.63 |
| Rolling threshold (30 d) | 913k | 9.8% (7–13) | -6k | -4k | 6k | 21% | 148k | 0.39 |

Data provided by [Grid Status](https://www.gridstatus.io).
