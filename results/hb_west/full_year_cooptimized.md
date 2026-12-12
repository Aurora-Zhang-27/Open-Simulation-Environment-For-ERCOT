# RTCB-Gym, one year with ECRS: HB_WEST

Operating days 2025-12-19 .. 2026-11-30 (338 scored). Day-ahead + real time for energy and ECRS, 15-minute intervals, ECRS rule ecrs-1h-discharge-reservation-v1 (discharge side, no deployment).

| Strategy | Revenue (USD) | of which ECRS | Capture, of DA + RT bound | Capture, of RT-only bound | Worst day | Worst 5% of days, mean | Cycles/day |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perfect foresight (DA + RT, energy + ECRS) | 9,653k | 622k | 100.0% |  | 5k | 6k | 1.62 |
| Perfect foresight (RT only, energy + ECRS) | 4,492k | 120k | 46.5% | 100.0% | 363 | 1k | 1.62 |
| Perfect foresight (DA + RT, energy only) | 9,217k | 0 | 95.5% |  | 4k | 6k | 1.63 |
| MPC on DA prices (energy only) | 2,462k | 0 | 25.5% (21–30) | 54.8% (49–61) | -11k | -3k | 1.35 |
| Co-optimized MPC on DA prices | 2,439k | 144k | 25.3% (21–30) | 54.3% (49–60) | -17k | -3k | 1.33 |
| Joint DA schedule + co-optimized MPC | 3,121k | 635k | 32.3% (28–36) | 69.5% (60–80) | -4k | -2k | 1.33 |
| Risk-constrained DA bid (CVaR <= 5k/day) + co-optimized MPC | 2,844k | 469k | 29.5% (26–32) | 63.3% (54–74) | -12k | -5k | 1.33 |

Day-ahead positions alone and with co-optimized real-time dispatch:

| Day-ahead bidder | Position alone (USD) | Position: worst day | Position: worst 5% of days | With dispatch (USD) | Capture, of DA + RT bound |
|---|---:|---:|---:|---:|---:|
| Joint DA schedule | 682k | -90k | -21k | 3,121k | 32.3% |
| Risk-constrained DA bid (CVaR <= 0k/day) | 416k | -27k | -10k | 2,854k | 29.6% |
| Risk-constrained DA bid (CVaR <= 2.5k/day) | 430k | -42k | -16k | 2,869k | 29.7% |
| Risk-constrained DA bid (CVaR <= 5k/day) | 405k | -53k | -16k | 2,844k | 29.5% |
| Risk-constrained DA bid (CVaR <= 10k/day) | 434k | -53k | -17k | 2,872k | 29.8% |
| Risk-constrained DA bid (CVaR <= 25k/day) | 434k | -53k | -17k | 2,873k | 29.8% |
| Risk-constrained DA bid (no limit) | 434k | -53k | -17k | 2,873k | 29.8% |

Data provided by [Grid Status](https://www.gridstatus.io).
