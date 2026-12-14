"""Diagnostics on synthetic prices: the oracle really looks ahead (and only
the oracle), the training window limits what a fit sees, and the loss
breakdown adds up."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from rtcb_gym import BatteryParams, RTCBEnv
from rtcb_gym.baselines import DayAheadForecastMPC, PerfectForesight
from rtcb_gym.data.synthetic import synthetic_prices
from rtcb_gym.diagnostics import (OracleFundamentalsForecaster, error_breakdown, forecast_errors, interval_log,
                                  loss_breakdown, paired, summary)
from rtcb_gym.forecast import DAAnchoredForecaster

DATA = synthetic_prices(0)


def _fundamentals(seed: int = 0) -> pd.DataFrame:
    hours = pd.DatetimeIndex(DATA["da"]["interval_start_utc"]).as_unit("ns")
    rng = np.random.default_rng(seed)
    load = 50_000 + 10_000 * rng.random(len(hours))
    return pd.DataFrame({"load_mw": load, "load_forecast_mw": load - rng.normal(0, 500, len(hours)),
                         "net_load_mw": load - 15_000, "outage_mw": 8_000 + rng.normal(0, 500, len(hours))}, index=hours)


def _ts(day: str, hour: int) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hour:02d}:00", tz="US/Central").tz_convert("UTC")


def test_oracle_reads_future_fundamentals_and_nothing_else_changes():
    fund = _fundamentals()
    cutoff, t = _ts("2026-01-26", 0), _ts("2026-01-28", 6)
    a = OracleFundamentalsForecaster(DATA["rt"], DATA["da"], fundamentals=fund)
    assert a.refit(cutoff, min_days=7)
    changed = fund.copy()
    later = changed.index >= t + pd.Timedelta(hours=4)
    changed.loc[later, "outage_mw"] += 20_000  # a huge outage four hours from now
    b = OracleFundamentalsForecaster(DATA["rt"], DATA["da"], fundamentals=changed)
    b._tau = a._tau
    b.coef = a.coef
    pa, pb = a.predict(t, 40), b.predict(t, 40)
    np.testing.assert_array_equal(pa[:16], pb[:16])  # the next four hours: unchanged
    assert not np.allclose(pa[16:], pb[16:])  # after that the oracle "knows"
    assert set(a.coefficients()["h0-0"]) == set(OracleFundamentalsForecaster.features)
    mean = OracleFundamentalsForecaster(DATA["rt"], DATA["da"], fundamentals=fund, fit_mean=True)
    assert not mean.robust and mean.clip_quantiles == (0.0, 1.0)


def test_training_window_limits_the_fit():
    full = DAAnchoredForecaster(DATA["rt"], DATA["da"])
    short = DAAnchoredForecaster(DATA["rt"], DATA["da"], train_window_days=8)
    cutoff = _ts("2026-02-10", 0)
    assert full.refit(cutoff, min_days=7) and short.refit(cutoff, min_days=7)
    assert full.n_train_days > short.n_train_days >= 7
    assert not DAAnchoredForecaster(DATA["rt"], DATA["da"], train_window_days=5).refit(cutoff, min_days=7)


def test_interval_logs_and_loss_breakdown_add_up():
    p = BatteryParams()
    env = RTCBEnv(DATA["rt"], p, sample="sequential", da_prices=DATA["da"])
    days = env.days[10:14]
    bound = interval_log(env, PerfectForesight(DATA["rt"], p), days)
    mpc = interval_log(env, DayAheadForecastMPC(p, env.obs_layout), days)
    assert len(bound) == len(mpc) == 4 * 96 and (bound["revenue_usd"].sum() >= mpc["revenue_usd"].sum())
    s = summary(mpc, bound, 2 * bound["revenue_usd"].sum(), p)
    assert s["capture_rt_only"] == pytest.approx(mpc["revenue_usd"].sum() / bound["revenue_usd"].sum())
    assert s["capture_da_rt"] == pytest.approx(s["capture_rt_only"] / 2)
    loss = loss_breakdown(mpc, bound)
    assert sum(loss["gap_by_local_hour_usd"].values()) == pytest.approx(loss["gap_usd"])
    assert 0 <= loss["share_top1pct_price_intervals"] <= loss["share_top5pct_price_intervals"] + 1e-9 or \
        loss["share_top5pct_price_intervals"] < 0  # shares of a positive total; negative gaps can occur per interval
    assert paired(bound, mpc)["difference_usd"] == pytest.approx(loss["gap_usd"])


def test_error_breakdown_on_hourly_forecasts():
    model = DAAnchoredForecaster(DATA["rt"], DATA["da"])
    days = [dt.date(2026, 2, 1) + dt.timedelta(days=k) for k in range(3)]
    err = forecast_errors(model, days, refit_days=7, min_days=7)
    assert len(err) == 3 * sum(min(96, 96 - 4 * j) for j in range(24))
    assert (err["lead"] >= 0).all() and (err["target_utc"] >= err["decision_utc"]).all()
    b = error_breakdown(err)
    assert 0 < b["share_abs_error_top5pct_price"] < 1 and len(b["mae_by_local_hour"]) == 24
