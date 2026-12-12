# RTCB-Gym, one year with ECRS: HB_HOUSTON

Operating days 2025-12-19 .. 2026-11-30 (338 scored). Day-ahead + real time for energy and ECRS, 15-minute intervals, ECRS rule ecrs-1h-discharge-reservation-v1 (discharge side, no deployment).

| Strategy | Revenue (USD) | of which ECRS | Capture, of DA + RT bound | Capture, of RT-only bound | Worst day | Worst 5% of days, mean | Cycles/day |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perfect foresight (DA + RT, energy + ECRS) | 8,007k | 808k | 100.0% |  | 4k | 5k | 1.58 |
| Perfect foresight (RT only, energy + ECRS) | 3,434k | 138k | 42.9% | 100.0% | 294 | 1k | 1.58 |
| Perfect foresight (DA + RT, energy only) | 7,538k | 0 | 94.1% |  | 4k | 5k | 1.59 |
| MPC on DA prices (energy only) | 1,692k | 0 | 21.1% (17–25) | 49.3% (44–54) | -4k | -2k | 1.23 |
| Co-optimized MPC on DA prices | 1,675k | 166k | 20.9% (17–25) | 48.8% (44–53) | -3k | -2k | 1.21 |
| Joint DA schedule + co-optimized MPC | 2,595k | 765k | 32.4% (25–41) | 75.6% (55–109) | -7k | -2k | 1.21 |
| Risk-constrained DA bid (CVaR <= 5k/day) + co-optimized MPC | 2,267k | 674k | 28.3% (22–35) | 66.0% (49–93) | -8k | -4k | 1.21 |

Day-ahead positions alone and with co-optimized real-time dispatch:

| Day-ahead bidder | Position alone (USD) | Position: worst day | Position: worst 5% of days | With dispatch (USD) | Capture, of DA + RT bound |
|---|---:|---:|---:|---:|---:|
| Joint DA schedule | 921k | -30k | -17k | 2,595k | 32.4% |
| Risk-constrained DA bid (CVaR <= 0k/day) | 581k | -36k | -9k | 2,256k | 28.2% |
| Risk-constrained DA bid (CVaR <= 2.5k/day) | 594k | -31k | -12k | 2,269k | 28.3% |
| Risk-constrained DA bid (CVaR <= 5k/day) | 593k | -31k | -13k | 2,267k | 28.3% |
| Risk-constrained DA bid (CVaR <= 10k/day) | 593k | -31k | -14k | 2,267k | 28.3% |
| Risk-constrained DA bid (CVaR <= 25k/day) | 605k | -31k | -14k | 2,280k | 28.5% |
| Risk-constrained DA bid (no limit) | 605k | -31k | -14k | 2,280k | 28.5% |

Data provided by [Grid Status](https://www.gridstatus.io).
