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
