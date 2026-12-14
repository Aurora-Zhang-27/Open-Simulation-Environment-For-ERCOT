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
