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
