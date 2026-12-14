"""Scenario MPC: one scenario reduces to the deterministic plan, scenarios
only use finished days, extra scenarios with spikes keep energy back."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from rtcb_gym import BatteryParams, RTCBEnv
from rtcb_gym.baselines import DayAheadForecastMPC, solve_dispatch
from rtcb_gym.data.synthetic import synthetic_prices
from rtcb_gym.evaluation import run_policy
from rtcb_gym.stochastic import ScenarioMPC, solve_two_stage, spread_scenarios

DATA = synthetic_prices(0)
P = BatteryParams()


def test_one_scenario_is_the_deterministic_plan():
    rng = np.random.default_rng(1)
    prices = 30 + 20 * np.sin(np.arange(40) / 6) + rng.normal(0, 5, 40)
    first = solve_two_stage(prices[None, :], P, 0.3, 0.25, 40, 0.0)
    det = solve_dispatch(prices, P, 0.3, 0.25)
    rev = lambda x: float(((x * prices) - np.abs(x) * 2.0).sum() * 0.25)  # noqa: E731
    assert rev(first) == pytest.approx(det.revenue_usd, rel=1e-7)


def test_a_possible_spike_keeps_energy_in_the_battery():
    calm_path = np.full(16, 10.0)
    calm_path[:4] = 80.0  # selling now looks good ...
    spike = np.full(16, 200.0)
    spike[:4] = 80.0
    spike[4] = 3000.0  # ... unless a spike comes right after, too soon to recharge
    flat = calm_path
    calm = solve_two_stage(np.vstack([flat, flat]), P, 0.5, 0.25, 4, 0.0)
    risky = solve_two_stage(np.vstack([flat, spike]), P, 0.5, 0.25, 4, 0.0)
    assert calm.sum() > risky.sum() + 1  # sells less now when a spike is possible


def test_scenarios_use_only_finished_days():
    rt = pd.Series(DATA["rt"]["price_usd_per_mwh"].to_numpy(), index=pd.DatetimeIndex(DATA["rt"]["interval_start_utc"]))
    da = pd.Series(DATA["da"]["price_usd_per_mwh"].to_numpy(), index=pd.DatetimeIndex(DATA["da"]["interval_start_utc"]))
    day = dt.date(2026, 1, 20)
    a = spread_scenarios(rt, da, day, 10)
    changed = rt.copy()
    changed[changed.index >= pd.Timestamp("2026-01-20", tz="US/Central")] += 999.0
    b = spread_scenarios(changed, da, day, 10)
    assert a.shape == (10, 96)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("centre", ["da", "anchored"])
def test_scenario_mpc_runs_and_respects_the_battery(centre):
    env = RTCBEnv(DATA["rt"], P, sample="sequential", da_prices=DATA["da"])
    days = env.days[20:22]
    policy = ScenarioMPC(DATA["rt"], DATA["da"], P, env.obs_layout, centre=centre, window_days=10)
    r = run_policy(env, policy, days)
    assert r.n_clipped == 0 and r.n_steps == 2 * 96
    assert policy.days_without_scenarios == 0
    base = run_policy(env, DayAheadForecastMPC(P, env.obs_layout), days)
    assert np.isfinite(r.revenue_usd) and np.isfinite(base.revenue_usd)


def test_regime_scenarios_pick_similar_finished_days():
    from rtcb_gym.stochastic import RegimeScenarioMPC, day_library

    lib = day_library(DATA["rt"], DATA["da"])
    assert len(lib[0]) >= 40 and lib[1].shape[1] == 96 and lib[2].shape[1] == 24
    env = RTCBEnv(DATA["rt"], P, sample="sequential", da_prices=DATA["da"])
    for similarity in ("level", "profile"):
        policy = RegimeScenarioMPC(DATA["rt"], DATA["da"], P, env.obs_layout, library=lib, similarity=similarity, k=5)
        day = env.days[20]
        r = run_policy(env, policy, [day])
        assert r.n_clipped == 0 and len(policy._spreads) == 5
        picked = policy.picked[-1]
        assert all(dt.date.fromisoformat(d) < day for d in picked["nearest"])  # finished days only
    # a day just like an earlier one picks that one first
    profiles = lib[2]
    j = 10
    feats = RegimeScenarioMPC._features(policy, profiles)
    assert np.argmin(((feats - feats[j]) ** 2).sum(axis=1)) == j
