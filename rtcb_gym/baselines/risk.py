"""Risk-constrained day-ahead bidding.

With real-time re-dispatch, a day-ahead award is a financial position: its
payoff is ``award_h * (DA price_h - mean RT price in h)`` (and the same for
an ECRS award with ECRS prices), whatever the battery then does in real
time (see :mod:`rtcb_gym.day_ahead`). So the risk of a bid is the risk of
the day-ahead / real-time spread, and that is what this bidder limits.

At the 10:00 deadline for operating day D it takes the hourly spreads of
the last ``window_days`` operating days that had fully settled by then
(D-2 and earlier; D-1 is still running) as equally likely scenarios for D,
and solves the mixed-integer program

    max   mean over scenarios k of   sum_h  e_h * s_kh  +  a_h * q_kh
    s.t.  CVaR_alpha of the loss  <=  cvar_limit_usd          (Rockafellar-Uryasev)
          e, a deliverable by the battery from soc_init, as the market checks it
          (energy then ECRS each hour, no charging while holding ECRS)

with e_h the energy award (MW, + sell), a_h the ECRS award (MW), s and q
the energy and ECRS spreads. ``cvar_limit_usd=None`` drops the risk limit;
0 allows only positions whose worst ``alpha`` share of scenarios does not
lose on average.

The scenarios are history, so a regime nobody saw in the last month (the
cold snap of 2026-01-24..26) is not in them: the limit shrinks positions
when recent spreads were volatile, it does not foresee a new shock.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from rtcb_gym.baselines.base import Policy
from rtcb_gym.battery import BatteryParams
from rtcb_gym.data.clean import DA_INTERVAL
from rtcb_gym.day_ahead import DayAheadBid, DayAheadContext


def hourly_spreads(da: pd.Series, rt: pd.Series, tz: str, days: list[dt.date]) -> dict[dt.date, np.ndarray]:
    """DA price minus the mean RT price of each hour, by local hour 0..23,
    for every listed day with all 24 hours (DST days are skipped)."""
    if da is None or rt is None or not len(da) or not len(rt):
        return {}
    rt_hour = rt.groupby(rt.index.floor(DA_INTERVAL)).mean()
    both = pd.concat([da.rename("da"), rt_hour.rename("rt")], axis=1, join="inner")
    local = both.index.tz_convert(tz)
    out = {}
    for d in days:
        sel = np.array(local.date) == d
        if sel.sum() == 24:
            hours = local.hour[sel]
            if len(set(hours)) == 24:
                vals = (both["da"] - both["rt"]).to_numpy()[sel]
                out[d] = vals[np.argsort(hours)]
    return out


def solve_risk_constrained(
    s: np.ndarray, q: np.ndarray | None, params: BatteryParams, soc0: float,
    cvar_limit_usd: float | None, alpha: float = 0.05, duration_hours: float = 1.0, time_limit: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """``s`` (K scenarios x H hours) energy spreads, ``q`` the same for ECRS
    (or None). Returns hourly energy award (+ sell), ECRS award, and the
    plan's expected payoff and CVaR loss under the scenarios."""
    s = np.asarray(s, dtype=float)
    K, H = s.shape
    use_a = q is not None
    q = np.zeros_like(s) if q is None else np.asarray(q, dtype=float)
    P, E = params.power_mw, params.energy_mwh
    eta_c, eta_d = params.eta_charge, params.eta_discharge
    # variables: c, d, a, e_1..e_H, u (binary), eta, z_1..z_K
    c, d, a, e, u = 0, H, 2 * H, 3 * H, 4 * H
    v_eta, z = 5 * H, 5 * H + 1
    N = z + K
    lower, upper = np.zeros(N), np.full(N, np.inf)
    upper[c:a] = P
    upper[a:e] = P if use_a else 0.0
    lower[e:u], upper[e:u] = params.soc_min * E, params.soc_max * E
    lower[e + H - 1] = max(params.soc_min, params.soc_terminal_min) * E
    upper[u:v_eta] = 1.0
    lower[v_eta], upper[v_eta] = -np.inf, np.inf
    integ = np.zeros(N)
    integ[u:v_eta] = 1
    mean_s, mean_q = s.mean(axis=0), q.mean(axis=0)
    cost = np.zeros(N)
    cost[c:d] = mean_s  # buying day-ahead earns -s
    cost[d:a] = -mean_s
    cost[a:e] = -mean_q
    rows, cols, vals, lo, hi = [], [], [], [], []

    def add(entries, lb, ub):
        r = len(lo)
        for col, val in entries:
            rows.append(r)
            cols.append(col)
            vals.append(val)
        lo.append(lb)
        hi.append(ub)

    s0 = soc0 * E
    for h in range(H):
        prev = [(e + h - 1, -1.0)] if h else []
        add([(e + h, 1.0), *prev, (c + h, -eta_c), (d + h, 1.0 / eta_d)], s0 if not h else 0.0, s0 if not h else 0.0)
        add([(c + h, 1.0), (u + h, P)], -np.inf, P)
        add([(d + h, 1.0), (a + h, 1.0), (u + h, -P)], -np.inf, 0.0)
        add([(a + h, duration_hours / eta_d), (e + h, -1.0)], -np.inf, -params.soc_min * E)
    if cvar_limit_usd is not None:
        for k in range(K):  # z_k >= loss_k - eta, loss_k = -payoff_k
            add([(z + k, 1.0), (v_eta, 1.0)]
                + [(c + h, -s[k, h]) for h in range(H)]
                + [(d + h, s[k, h]) for h in range(H)]
                + [(a + h, q[k, h]) for h in range(H)], 0.0, np.inf)
        add([(v_eta, 1.0)] + [(z + k, 1.0 / (alpha * K)) for k in range(K)], -np.inf, float(cvar_limit_usd))
    else:
        upper[v_eta:] = 0.0
        lower[v_eta] = 0.0
    matrix = coo_matrix((vals, (rows, cols)), shape=(len(lo), N)).tocsc()
    res = milp(cost, integrality=integ, bounds=Bounds(lower, upper), constraints=LinearConstraint(matrix, lo, hi),
               options={"time_limit": time_limit})
    if res.status != 0 or res.x is None:
        return np.zeros(H), np.zeros(H), {"expected_usd": 0.0, "cvar_loss_usd": 0.0, "status": int(res.status)}
    x = res.x
    energy, ecrs = x[d:a] - x[c:d], np.maximum(x[a:e], 0.0)
    payoff = s @ energy + q @ ecrs
    k = max(1, int(np.ceil(alpha * K)))
    return energy, ecrs, {"expected_usd": float(payoff.mean()), "cvar_loss_usd": float(-np.sort(payoff)[:k].mean()),
                          "status": 0}


class RiskConstrainedBid(Policy):
    """Day-ahead bids only; pair it with a real-time dispatcher
    (:class:`rtcb_gym.walk_forward.Combined`). Needs an environment built
    with ``da_history_days`` of at least ``window_days + 2``."""

    def __init__(self, params: BatteryParams, tz: str, cvar_limit_usd: float | None, window_days: int = 30,
                 alpha: float = 0.05, ecrs: bool = True, duration_hours: float = 1.0) -> None:
        self.params, self.tz = params, tz
        self.limit, self.window, self.alpha = cvar_limit_usd, int(window_days), float(alpha)
        self.ecrs, self.duration = ecrs, float(duration_hours)
        label = "no limit" if cvar_limit_usd is None else f"CVaR <= {cvar_limit_usd / 1000:g}k/day"
        self.name = f"Risk-constrained DA bid ({label})"
        self.log: list[dict[str, Any]] = []

    def day_ahead(self, context: DayAheadContext) -> DayAheadBid | None:
        day = context.operating_day
        hist = [day - dt.timedelta(days=k) for k in range(2, self.window + 2)]
        # only RT intervals settled by the deadline are in the context: D-2 and earlier are complete
        s = hourly_spreads(context.da_history, context.rt_history, self.tz, hist)
        q = (hourly_spreads(context.da_ecrs_history, context.ecrs_history, self.tz, hist)
             if self.ecrs and context.da_ecrs_history is not None else {})
        days = [d for d in hist if d in s and (not self.ecrs or not q or d in q)]
        H = context.n_hours
        if len(days) < 10 or H != 24:  # too little history, or a DST day: no position
            self.log.append({"day": str(day), "position": "none"})
            return None
        S = np.array([s[d] for d in days])
        Q = np.array([q[d] for d in days]) if q else None
        energy, ecrs, info = solve_risk_constrained(S, Q, context.battery, context.soc_init, self.limit,
                                                    self.alpha, self.duration)
        self.log.append({"day": str(day), "scenarios": len(days), **info,
                         "gross_mwh": float(np.abs(energy).sum()), "ecrs_mwh": float(ecrs.sum())})
        return DayAheadBid(energy_mw=energy, ecrs_mw=ecrs if Q is not None else None)

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        raise RuntimeError("RiskConstrainedBid only bids day-ahead; pair it with a real-time dispatcher")
