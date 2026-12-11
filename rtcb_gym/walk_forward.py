"""One-year walk-forward evaluation: every strategy on every day, using only
the past.

Setting: day-ahead + real time (two-settlement), 15-minute intervals, the
battery of the config, every day starting empty. The scored days are all
days after a warm-up; anything a strategy fits is refitted on the history
before the day it is used, so there is no separate training period and no
day is used to tune what is then scored on it.

Strategies (perfect foresight is the bound, the rest are causal):

    Perfect foresight (DA + RT)          the exact bound and the capture-rate denominator
    Perfect foresight (RT only)          the bound without a day-ahead position
    DA schedule + forecast MPC           yesterday's day-ahead prices -> hourly bid; the
                                         learned forecast -> rolling optimisation in real time
    DA schedule, delivered               the same bid, delivered as awarded
    Forecast + MPC (learned forecast)    rolling optimisation on the learned forecast, no bid
    MPC on DA prices                     rolling optimisation on the day's day-ahead prices
    Forecast + MPC (persistence)         rolling optimisation on yesterday's prices
    Rolling threshold (30 d)             buy below / sell above quantiles of the last 30 days

Reported for each: revenue, capture rate with a 95% block-bootstrap
interval, risk (worst day, expected shortfall, volatility, drawdown,
losing days), battery wear and cycles; plus capture by month and the
forecast's accuracy against persistence and the day-ahead price.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd

from rtcb_gym.baselines import (
    DayAheadForecastMPC,
    DayAheadSchedule,
    ForecastMPC,
    PerfectForesight,
    PerfectForesightTwoSettlement,
    Policy,
    RollingThresholdRule,
)
from rtcb_gym.battery import BatteryParams
from rtcb_gym.data.clean import ERCOT_TZ, operating_day_bounds_utc
from rtcb_gym.env import RTCBEnv
from rtcb_gym.evaluation import bootstrap_ci, check_replay, metrics_row, risk_metrics, run_policy
from rtcb_gym.forecast import DAY, LearnedForecastMPC, WalkForwardForecaster

BOUND = "Perfect foresight (DA + RT)"


class Combined(Policy):
    """A day-ahead strategy for the bid and another for real time."""

    def __init__(self, name: str, bidder: Policy, dispatcher: Policy) -> None:
        self.name, self.bidder, self.dispatcher = name, bidder, dispatcher

    def day_ahead(self, context: Any) -> Any:
        return self.bidder.day_ahead(context)

    def reset(self, obs: np.ndarray, info: dict[str, Any]) -> None:
        self.dispatcher.reset(obs, info)

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        return self.dispatcher.act(obs, info)


def strategies(rt: pd.DataFrame, da: pd.DataFrame, params: BatteryParams, env: RTCBEnv,
               wf: dict[str, Any]) -> list[Policy]:
    f, r = wf["forecast"], wf["rolling_threshold"]
    lay = env.obs_layout

    def learned() -> LearnedForecastMPC:
        model = WalkForwardForecaster(rt, da, tz=env.tz)
        return LearnedForecastMPC(model, params, lay, refit_days=int(f["refit_days"]), min_days=int(f["min_days"]))

    rt_only = PerfectForesight(rt, params)
    rt_only.name = "Perfect foresight (RT only)"
    persistence = ForecastMPC(params, lay)
    persistence.name = "Forecast + MPC (persistence)"
    return [
        PerfectForesightTwoSettlement(rt, da, params),
        rt_only,
        Combined("DA schedule + forecast MPC", DayAheadSchedule(params, lay), learned()),
        DayAheadSchedule(params, lay),
        learned(),
        DayAheadForecastMPC(params, lay),
        persistence,
        RollingThresholdRule(rt, float(r["low_quantile"]), float(r["high_quantile"]), params, lay,
                             window_days=int(r["window_days"]), min_window_days=int(r["min_window_days"]),
                             tz=env.tz),
    ]


def by_month(days: list[dt.date], daily: list[float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for d, x in zip(days, daily):
        out[f"{d:%Y-%m}"] = out.get(f"{d:%Y-%m}", 0.0) + x
    return out


def forecast_accuracy(rt: pd.DataFrame, da: pd.DataFrame, days: list[dt.date], refit_days: int, min_days: int,
                      tz: str = ERCOT_TZ, bands: tuple[tuple[int, int], ...] = ((0, 4), (4, 16), (16, 48), (48, 96)),
                      ) -> dict[str, Any]:
    """Mean absolute error (USD/MWh) of three forecasts made on the hour,
    for targets later the same day, by lead time: the learned forecast
    (refitted on the same schedule as the strategy), persistence (same
    interval yesterday) and the day's day-ahead price."""
    model = WalkForwardForecaster(rt, da, tz=tz)
    err: dict[str, dict[str, list[float]]] = {k: {f"{lo * 15}-{hi * 15} min": [] for lo, hi in bands}
                                               for k in ("learned", "persistence", "day_ahead")}
    last_fit: dt.date | None = None
    for day in days:
        if last_fit is None or (day - last_fit).days >= refit_days:
            if model.refit(operating_day_bounds_utc(day, tz)[0], min_days):
                last_fit = day
        if not model.coef:
            continue
        lo_utc, hi_utc = operating_day_bounds_utc(day, tz)
        i0 = int(np.searchsorted(model._ns, lo_utc.value))
        i1 = int(np.searchsorted(model._ns, hi_utc.value))
        for i in range(i0, i1, 4):
            n = min(DAY, i1 - i)
            truth = model._rt[i : i + n]
            preds = {
                "learned": model.predict(pd.Timestamp(model._ns[i], tz="UTC"), n),
                "persistence": model._rt[i - DAY : i - DAY + n],
                "day_ahead": model._da[i : i + n],
            }
            for name, p in preds.items():
                for lo, hi in bands:
                    sel = slice(lo, min(hi, n))
                    e = np.abs(p[sel] - truth[sel])
                    e = e[np.isfinite(e)]
                    if e.size:
                        err[name][f"{lo * 15}-{hi * 15} min"].append(float(e.mean()))
    return {name: {band: (float(np.mean(v)) if v else float("nan")) for band, v in by.items()}
            for name, by in err.items()}


def run(rt: pd.DataFrame, da: pd.DataFrame, params: BatteryParams, start: dt.date, end: dt.date,
        wf: dict[str, Any], tz: str = ERCOT_TZ, da_decision_time: str = "10:00", da_history_days: int = 7,
        log=print) -> dict[str, Any]:
    """Score every strategy on the days start + warm-up .. end."""
    first = start + dt.timedelta(days=int(wf["warmup_days"]))
    days = [first + dt.timedelta(days=k) for k in range((end - first).days + 1)]
    env = RTCBEnv(rt, params, days=days, tz=tz, sample="sequential", da_prices=da,
                  da_decision_time=da_decision_time, da_history_days=da_history_days)
    log(f"scored days: {len(env.days)} ({env.days[0]} .. {env.days[-1]}), {len(env.excluded_days)} excluded")
    policies = strategies(rt, da, params, env, wf)
    results = []
    for p in policies:
        r = run_policy(env, p)
        results.append(r)
        log(f"  {p.name}: {r.revenue_usd:,.0f}")
    bound, rt_bound = policies[0], policies[1]
    check_replay("year", BOUND, results[0].revenue_usd, bound.planned_da_usd + bound.planned_revenue_usd)
    check_replay("year", rt_bound.name, results[1].revenue_usd, rt_bound.planned_revenue_usd)
    upper = results[0]
    rows = []
    for r in results:
        if r.revenue_usd > upper.revenue_usd + 1e-6:
            raise RuntimeError(f"{r.policy} beats the bound")
        row = metrics_row("year", r, upper, params.energy_mwh)
        row.update(risk_metrics(r.daily_revenue_usd, r.degradation_cost_usd))
        row["revenue_ci95_usd"] = bootstrap_ci(r.daily_revenue_usd)
        row["by_month_usd"] = by_month(env.days, r.daily_revenue_usd)
        rows.append(row)
    f = wf["forecast"]
    accuracy = forecast_accuracy(rt, da, env.days, int(f["refit_days"]), int(f["min_days"]), tz)
    learned = next(p for p in policies if isinstance(p, LearnedForecastMPC))
    return {
        "scored_days": [str(d) for d in env.days], "excluded_days": env.excluded_days,
        "rows": rows, "runs": [r.to_dict() for r in results],
        "forecast_mae_usd_per_mwh": accuracy,
        "forecast_refits": learned.fits,
        "forecast_coefficients_last_fit": learned.model.coefficients(),
    }

