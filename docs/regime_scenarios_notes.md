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
