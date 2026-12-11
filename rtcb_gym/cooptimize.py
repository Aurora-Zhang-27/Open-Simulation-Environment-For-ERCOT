"""One-year walk-forward with ECRS: co-optimisation and risk-constrained bidding.

Environment: day-ahead + real time for energy and ECRS, 15-minute
intervals, each step settled at the interval's real-time energy price and
the mean of its three five-minute ECRS prices; ECRS under the reduced
reservation rule of :mod:`rtcb_gym.ancillary` (discharge side, one hour,
no deployment). Days whose ECRS prices are not all published are left out.

Strategies (the first two rows are the two capture-rate denominators):

    Perfect foresight (DA + RT, energy + ECRS)
    Perfect foresight (RT only, energy + ECRS)
    Perfect foresight (DA + RT, energy only)
    MPC on DA prices (energy only)                no ECRS, no day-ahead position
    Co-optimized MPC on DA prices                 energy + ECRS in real time, no position
    Joint DA schedule + co-optimized MPC          yesterday's DA prices -> joint hourly bid
    Risk-constrained DA bid + co-optimized MPC    CVaR-limited position on the DA/RT spread

Because the revenue splits into the day-ahead position's spread payoff and
the real-time dispatch (which does not depend on the award), every bidder
is also run with an idle dispatcher to measure its position alone; the
frontier of CVaR limits is built that way, and the two full runs check
that position + dispatch adds up.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd

from rtcb_gym.ancillary import ECRSRules
from rtcb_gym.baselines import DayAheadEnergyECRS, ECRSMPC, PerfectForesightMarket, Policy, env_action
from rtcb_gym.baselines.risk import RiskConstrainedBid
from rtcb_gym.battery import BatteryParams
from rtcb_gym.data.clean import ERCOT_TZ
from rtcb_gym.env import RTCBEnv
from rtcb_gym.evaluation import check_replay, run_policy
from rtcb_gym.walk_forward import Combined, comparisons, score_row, windows


class Idle(Policy):
    name = "idle"

    def __init__(self, env: RTCBEnv) -> None:
        self.env = env

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        return env_action(self.env, 0.0, 0.0)


def run_cooptimized(rt: pd.DataFrame, da: pd.DataFrame, ecrs: pd.Series, da_ecrs: pd.Series, params: BatteryParams,
                    start: dt.date, end: dt.date, wf: dict[str, Any], co: dict[str, Any], tz: str = ERCOT_TZ,
                    da_decision_time: str = "10:00", log=print) -> dict[str, Any]:
    risk = co["risk"]
    first = start + dt.timedelta(days=int(wf["warmup_days"]))
    days = [first + dt.timedelta(days=k) for k in range((end - first).days + 1)]
    rules = ECRSRules(float(co["duration_hours"]))
    env = RTCBEnv(rt, params, days=days, tz=tz, sample="sequential", da_prices=da, ecrs_prices=ecrs,
                  da_ecrs_prices=da_ecrs, ecrs_rules=rules, da_decision_time=da_decision_time,
                  da_history_days=int(risk["window_days"]) + 2)
    log(f"scored days: {len(env.days)} ({env.days[0]} .. {env.days[-1]}), {len(env.excluded_days)} excluded")
    every = int(co["replan_every"])

    def mpc(energy_only: bool = False) -> ECRSMPC:
        return ECRSMPC(env, horizon=96, forecast="day_ahead", energy_only=energy_only, replan_every=every)

    def pf(name: str, **kw: Any) -> PerfectForesightMarket:
        p = PerfectForesightMarket(env, **kw)
        p.name = name
        return p

    def bidder(limit: float | None) -> RiskConstrainedBid:
        return RiskConstrainedBid(params, tz, limit, window_days=int(risk["window_days"]), alpha=float(risk["alpha"]),
                                  duration_hours=rules.duration_hours)

    energy_only = mpc(True)
    energy_only.name = "MPC on DA prices (energy only)"
    coopt = mpc()
    coopt.name = "Co-optimized MPC on DA prices"
    headline = float(risk["cvar_limit_usd"])
    policies = [
        pf("Perfect foresight (DA + RT, energy + ECRS)"),
        pf("Perfect foresight (RT only, energy + ECRS)", day_ahead=False),
        pf("Perfect foresight (DA + RT, energy only)", use_ecrs=False),
        energy_only,
        coopt,
        Combined("Joint DA schedule + co-optimized MPC", DayAheadEnergyECRS(env), mpc()),
        Combined(f"Risk-constrained DA bid (CVaR <= {headline / 1000:g}k/day) + co-optimized MPC", bidder(headline),
                 mpc()),
    ]
    results = []
    for p in policies:
        r = run_policy(env, p)
        results.append(r)
        log(f"  {p.name}: {r.revenue_usd:,.0f} (ECRS {r.ecrs_revenue_usd:,.0f})")
    for p, r in zip(policies[:3], results[:3]):
        check_replay("year", p.name, r.revenue_usd, p.planned_revenue_usd + p.planned_da_usd)
    rows = [score_row(r, results[0], results[1], env.days, params) for r in results]
    for row, r in zip(rows, results):
        row["ecrs_da_revenue_usd"], row["ecrs_rt_revenue_usd"] = r.ecrs_da_revenue_usd, r.ecrs_rt_revenue_usd

    # positions alone (idle real time), for the frontier and the additivity check
    dispatch = np.array(results[4].daily_revenue_usd)
    positions = {"Joint DA schedule": DayAheadEnergyECRS(env)}
    for limit in risk["frontier_usd"]:
        positions[bidder(None if limit is None else float(limit)).name] = bidder(None if limit is None else float(limit))
    frontier = []
    for name, b in positions.items():
        pos = run_policy(env, Combined(name, b, Idle(env)))
        total = np.array(pos.daily_revenue_usd) + dispatch
        k = max(1, int(np.ceil(0.05 * len(total))))
        frontier.append({
            "bidder": name, "position_usd": pos.revenue_usd, "total_usd": float(total.sum()),
            "capture_rate": float(total.sum() / results[0].revenue_usd),
            "position_worst_day_usd": float(min(pos.daily_revenue_usd)),
            "position_cvar_5pct_usd": float(np.sort(pos.daily_revenue_usd)[:k].mean()),
            "total_worst_day_usd": float(total.min()), "total_cvar_5pct_usd": float(np.sort(total)[:k].mean()),
            "n_da_clipped_hours": pos.n_da_clipped_hours,
            "position_daily_usd": pos.daily_revenue_usd,
        })
        log(f"  position {name}: {pos.revenue_usd:,.0f}")
    for full, name in ((results[5], "Joint DA schedule"), (results[6], bidder(headline).name)):
        f = next(x for x in frontier if x["bidder"] == name)
        if abs(f["total_usd"] - full.revenue_usd) > 1e-6 * max(1.0, abs(full.revenue_usd)):
            log(f"WARNING position + dispatch {f['total_usd']:,.2f} != full run {full.revenue_usd:,.2f} for {name}")

    stress = [d for d in (dt.date.fromisoformat(x) for x in co["stress_days"]) if d in env.days]
    idx = {d: i for i, d in enumerate(env.days)}
    stress_table = {r.policy: {str(d): r.daily_revenue_usd[idx[d]] for d in stress} for r in results}
    for f in frontier:
        stress_table["position: " + f["bidder"]] = {str(d): f["position_daily_usd"][idx[d]] for d in stress}
    spans = wf.get("windows") or {}
    return {
        "scored_days": [str(d) for d in env.days], "excluded_days": env.excluded_days, "rule_id": rules.rule_id,
        "rows": rows, "runs": [r.to_dict() for r in results], "frontier": frontier, "stress": stress_table,
        "windows": windows(results, env.days, spans),
        "comparisons": comparisons(results, env.days, spans, [
            ["Co-optimized MPC on DA prices", "MPC on DA prices (energy only)"],
            [policies[6].name, "Joint DA schedule + co-optimized MPC"],
            [policies[6].name, "Co-optimized MPC on DA prices"],
        ]),
        "risk_bid_log": policies[6].bidder.log,
    }
