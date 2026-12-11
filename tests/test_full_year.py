"""Walk-forward pieces: the learned forecast is causal and better than
persistence on prices it can learn, risk metrics, and the year runner and
report on synthetic prices."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from rtcb_gym import BatteryParams
from rtcb_gym.config import load_config
from rtcb_gym.data.synthetic import synthetic_prices
from rtcb_gym.evaluation import risk_metrics
from rtcb_gym.forecast import DAY, WalkForwardForecaster
from rtcb_gym.report import accuracy_table, month_table, strategy_table

DATA = synthetic_prices(0)


def _ts(day: str, hour: int = 12) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hour:02d}:00", tz="US/Central").tz_convert("UTC")


def test_forecast_uses_nothing_published_after_the_decision():
    rt, da = DATA["rt"].copy(), DATA["da"].copy()
    cutoff, t = _ts("2026-01-26", 0), _ts("2026-01-28", 12)
    a = WalkForwardForecaster(rt, da)
    assert a.refit(cutoff, min_days=7)
    # change every real-time price from t on, every day-ahead price of later days,
    # and every price after the fit's cutoff for the fit
    rt2, da2 = rt.copy(), da.copy()
    rt2.loc[rt2["interval_start_utc"] >= t, "price_usd_per_mwh"] += 500.0
    da2.loc[da2["interval_start_utc"] >= _ts("2026-01-29", 0), "price_usd_per_mwh"] += 500.0
    b = WalkForwardForecaster(rt2, da2)
    assert b.refit(cutoff, min_days=7)
    np.testing.assert_array_equal(a.predict(t, 40), b.predict(t, 40))  # 40 intervals: within the day
    rt3 = rt.copy()
    rt3.loc[rt3["interval_start_utc"] >= cutoff, "price_usd_per_mwh"] *= 3
    c = WalkForwardForecaster(rt3, da)
    assert c.refit(cutoff, min_days=7)
    for band in a.coef:
        np.testing.assert_array_equal(a.coef[band], c.coef[band])


def test_forecast_reads_the_day_ahead_price_only_once_published():
    model = WalkForwardForecaster(DATA["rt"], DATA["da"])
    i = model._index(_ts("2026-01-28", 12))
    x_before = model._features(i, np.arange(DAY), int(_ts("2026-01-28", 12).value))
    # targets tomorrow: published at 13:30 today, so not yet known at noon
    k = i + np.arange(DAY)
    tomorrow = np.array(model._ts[k].tz_convert("US/Central").date) > dt.date(2026, 1, 28)
    assert tomorrow.any()
    assert np.isnan(x_before[tomorrow, 1]).all() and np.isfinite(x_before[~tomorrow, 1]).all()
    x_after = model._features(i, np.arange(DAY), int(_ts("2026-01-28", 14).value))
    assert np.isfinite(x_after[:, 1]).all()


def test_forecast_needs_history_and_beats_persistence_on_learnable_prices():
    model = WalkForwardForecaster(DATA["rt"], DATA["da"])
    assert not model.refit(_ts("2026-01-14", 0), min_days=7)  # one week of lags, no training days yet
    with pytest.raises(RuntimeError):
        model.predict(_ts("2026-01-14", 12), 4)
    assert model.refit(_ts("2026-01-30", 0))
    err_model, err_persist = [], []
    for day in ("2026-02-02", "2026-02-05", "2026-02-09"):
        t = _ts(day, 6)
        i = model._index(t)
        truth = model._rt[i : i + 48]
        err_model.append(np.abs(model.predict(t, 48) - truth).mean())
        err_persist.append(np.abs(model._rt[i - DAY : i - DAY + 48] - truth).mean())
    assert np.mean(err_model) < np.mean(err_persist)
    assert set(model.coefficients()) == {"h0-0", "h1-1", "h2-3", "h4-7", "h8-15", "h16-31", "h32-95"}


def test_risk_metrics_by_hand():
    daily = [100.0, -50.0, 200.0, -300.0, 400.0, 0.0, 50.0, 25.0, 75.0, 10.0,
             60.0, 70.0, 80.0, 90.0, 20.0, 30.0, 40.0, 15.0, 35.0, 45.0]
    m = risk_metrics(daily, degradation_cost_usd=123.0)
    assert m["worst_day_usd"] == -300.0
    assert m["cvar_5pct_usd"] == -300.0  # 5% of 20 days = the single worst
    assert m["losing_days_share"] == pytest.approx(2 / 20)
    # cumulative: 100, 50, 250, -50, ... the largest fall from a high is 250 -> -50
    assert m["max_drawdown_usd"] == pytest.approx(300.0)
    assert m["daily_std_usd"] == pytest.approx(np.std(daily, ddof=1))
    assert m["degradation_cost_usd"] == 123.0
    assert risk_metrics([]) == {}


def test_year_runner_and_report_on_synthetic_prices():
    from rtcb_gym.walk_forward import BOUND, run

    wf = load_config("configs/full_year.yaml")["walk_forward"]
    out = run(DATA["rt"], DATA["da"], BatteryParams(), dt.date(2026, 1, 5), dt.date(2026, 1, 30), wf,
              log=lambda *_: None)
    rows = {r["policy"]: r for r in out["rows"]}
    assert out["rows"][0]["policy"] == BOUND and len(out["scored_days"]) == 12
    for r in out["rows"]:
        assert r["revenue_usd"] <= rows[BOUND]["revenue_usd"] + 1e-6
        assert r["n_clipped"] == 0 or r["policy"].startswith("Rolling")
        assert sum(r["by_month_usd"].values()) == pytest.approx(r["revenue_usd"])
        assert r["worst_day_usd"] <= r["mean_day_usd"]
    assert out["forecast_refits"] and out["forecast_refits"][0]["train_days"] >= 7
    combo = rows["DA schedule + forecast MPC"]
    assert combo["da_revenue_usd"] == pytest.approx(rows["DA schedule, delivered"]["da_revenue_usd"])
    for table in (strategy_table(out["rows"]), month_table(out["rows"]), accuracy_table(out["forecast_mae_usd_per_mwh"])):
        assert table.count("\n") >= 2 and "nan" not in table


# ------------------------------------------------------- strategy upgrades
def test_da_anchored_forecast_is_causal_and_falls_back_to_the_day_ahead_price():
    from rtcb_gym.forecast import DAAnchoredForecaster

    rt, da = DATA["rt"], DATA["da"]
    cutoff, t = _ts("2026-01-26", 0), _ts("2026-01-28", 12)
    a = DAAnchoredForecaster(rt, da)
    assert a.robust and a.refit(cutoff, min_days=7)
    rt2 = rt.copy()
    rt2.loc[rt2["interval_start_utc"] >= t, "price_usd_per_mwh"] += 500.0
    b = DAAnchoredForecaster(rt2, da)
    assert b.refit(cutoff, min_days=7)
    np.testing.assert_array_equal(a.predict(t, 40), b.predict(t, 40))
    # far ahead the forecast is the day-ahead price plus a small average spread
    i = a._index(t)
    far = a.predict(t, 40)[32:] - a._da[i + 32 : i + 40]
    assert np.abs(far).max() < 10
    assert set(a.coefficients()["h32-95"]) == {"intercept", "spread_last", "spread_1h"}


def test_planning_hurdle_trades_less_and_settles_at_the_true_wear_cost():
    from rtcb_gym import RTCBEnv
    from rtcb_gym.baselines import ForecastMPC
    from rtcb_gym.evaluation import run_policy

    env = RTCBEnv(DATA["rt"], BatteryParams(), sample="sequential")
    days = env.days[10:15]
    plain = run_policy(env, ForecastMPC(BatteryParams(), env.obs_layout), days)
    policy = ForecastMPC(BatteryParams(), env.obs_layout, hurdle_usd_per_mwh=30.0)
    hurdle = run_policy(env, policy, days)
    assert hurdle.storage_discharge_mwh < plain.storage_discharge_mwh
    # the hurdle exists only in the plan; the market charges the battery's own wear cost
    assert policy.plan_params.degradation_cost_usd_per_mwh == 32.0
    assert env.battery_params.degradation_cost_usd_per_mwh == 2.0
    with pytest.raises(ValueError):
        ForecastMPC(BatteryParams(), env.obs_layout, hurdle_usd_per_mwh=-1.0)


def test_risk_constrained_bid_obeys_its_limit_and_the_battery():
    from rtcb_gym.baselines.risk import solve_risk_constrained

    rng = np.random.default_rng(0)
    # selling hour 19 day-ahead pays on average, but loses badly in a few scenarios
    s = rng.normal(0.0, 5.0, (30, 24))
    s[:, 19] += 40.0
    s[:3, 19] -= 2000.0
    p = BatteryParams()
    free, _, free_info = solve_risk_constrained(s, None, p, 0.0, None)
    tight, _, tight_info = solve_risk_constrained(s, None, p, 0.0, 1000.0)
    assert free_info["expected_usd"] >= tight_info["expected_usd"] - 1e-6
    assert tight_info["cvar_loss_usd"] <= 1000.0 + 1e-3
    assert np.abs(tight).sum() <= np.abs(free).sum() + 1e-6
    from rtcb_gym.day_ahead import feasible_day_ahead
    award, clipped, _ = feasible_day_ahead(free, p, 0.0)
    assert clipped == 0 and np.allclose(award, free, atol=1e-5)  # the market accepts it as is
    # with ECRS: no reserve while charging, reserve needs stored energy
    q = np.full((30, 24), 3.0)
    e, a, _ = solve_risk_constrained(s, q, p, 0.0, None)
    assert np.all(a[e < -1e-6] < 1e-6) and a[0] < 1e-6


def test_hourly_spreads_use_complete_days_only():
    from rtcb_gym.baselines.risk import hourly_spreads

    rt = pd.Series(DATA["rt"]["price_usd_per_mwh"].to_numpy(), index=pd.DatetimeIndex(DATA["rt"]["interval_start_utc"]))
    da = pd.Series(DATA["da"]["price_usd_per_mwh"].to_numpy(), index=pd.DatetimeIndex(DATA["da"]["interval_start_utc"]))
    day = dt.date(2026, 1, 20)
    out = hourly_spreads(da, rt, "US/Central", [day, dt.date(2027, 1, 1)])
    assert list(out) == [day] and out[day].shape == (24,)
    lo, _ = __import__("rtcb_gym.data.clean", fromlist=["x"]).operating_day_bounds_utc(day)
    expected = da[lo] - rt[lo : lo + pd.Timedelta(minutes=45)].mean()
    assert out[day][0] == pytest.approx(expected)
