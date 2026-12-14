"""Scenario-based (two-stage stochastic) rolling optimisation.

The deterministic MPC plans against one price path, so it never keeps
energy back for a spike it does not forecast. This planner plans against
many paths at once:

    price_k(t + h) = centre(t + h) + spread_k(clock time of t + h),   k = 1..K

where ``centre`` is the day's published day-ahead price (variant
"da") or the DA-anchored forecast (variant "anchored"), and ``spread_k``
is the real-time minus day-ahead spread path of one of the last
``window_days`` settled operating days, at the same clock times (in the
"anchored" variant re-centred to mean zero, so the forecast keeps its
level and the scenarios only add the spread's dispersion). Every scenario
is equally likely.

The program maximises expected revenue. The next ``first_stage`` intervals
(one hour by default) are one decision shared by all scenarios; every
later interval may differ by scenario (recourse). So a plan that keeps
energy in the battery is worth what it earns in the scenarios where a
spike arrives. It is re-solved every ``first_stage`` intervals, and the
shared hour is what the battery does.

No look-ahead: the spreads come from days that ended before the current
one, and the day's day-ahead prices were published the afternoon before.
On days whose length is not 96 intervals (DST), or before
``window_days // 2`` scenario days exist, it plans on the centre alone.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from rtcb_gym.baselines.base import Policy
from rtcb_gym.battery import BatteryParams, terminal_floor
from rtcb_gym.data.clean import DA_INTERVAL, ERCOT_TZ, INTERVAL, operating_day_bounds_utc
from rtcb_gym.forecast import DAY, DAAnchoredForecaster


def spread_scenarios(rt: pd.Series, da: pd.Series, day: dt.date, window_days: int, tz: str = ERCOT_TZ) -> np.ndarray:
    """(K, 96) RT minus DA spread of the last ``window_days`` complete
    96-interval days before ``day``, by interval of the day."""
    out = []
    for back in range(1, window_days + 1):
        d = day - dt.timedelta(days=back)
        lo, hi = operating_day_bounds_utc(d, tz)
        r = rt[(rt.index >= lo) & (rt.index < hi)]
        if len(r) != DAY:
            continue
        hours = (r.index.asi8 // DA_INTERVAL.value) * DA_INTERVAL.value
        a = da.reindex(pd.DatetimeIndex(hours, tz="UTC")).to_numpy()
        if np.isnan(a).any():
            continue
        out.append(r.to_numpy() - a)
    return np.array(out) if out else np.zeros((0, DAY))


def solve_two_stage(prices: np.ndarray, params: BatteryParams, soc0: float, dt_hours: float, first_stage: int,
                    soc_end_min: float) -> np.ndarray:
    """Expected-revenue LP over K price paths (K, H). Returns the shared
    first-stage power (MW, + discharge), ``min(first_stage, H)`` values."""
    prices = np.asarray(prices, dtype=float)
    K, H = prices.shape
    F = min(first_stage, H)
    P, E = params.power_mw, params.energy_mwh
    eta_c, eta_d, deg = params.eta_charge, params.eta_discharge, params.degradation_cost_usd_per_mwh
    # variables: shared c_0..c_{F-1}, d_0..d_{F-1}; per scenario c, d for h >= F; per scenario energy e_1..e_H
    R = H - F
    nf, nr = 2 * F, 2 * R
    sc0 = nf  # start of scenario blocks
    block = nr + H  # c, d (recourse) and e per scenario
    N = sc0 + K * block

    def c(k: int, h: int) -> int:
        return h if h < F else sc0 + k * block + (h - F)

    def d(k: int, h: int) -> int:
        return F + h if h < F else sc0 + k * block + R + (h - F)

    def e(k: int, h: int) -> int:  # energy after interval h
        return sc0 + k * block + nr + h

    cost = np.zeros(N)
    for k in range(K):
        for h in range(H):
            p = prices[k, h] / K
            cost[c(k, h)] += (p + deg / K) * dt_hours
            cost[d(k, h)] += -(p - deg / K) * dt_hours
    lower, upper = np.zeros(N), np.full(N, P)
    for k in range(K):
        for h in range(H):
            lower[e(k, h)], upper[e(k, h)] = params.soc_min * E, params.soc_max * E
        lower[e(k, H - 1)] = max(params.soc_min, soc_end_min) * E
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    s0 = soc0 * E
    for k in range(K):
        for h in range(H):  # e_h - e_{h-1} - eta_c dt c_h + dt/eta_d d_h = 0
            rows += [r, r, r]
            cols += [e(k, h), c(k, h), d(k, h)]
            vals += [1.0, -eta_c * dt_hours, dt_hours / eta_d]
            if h:
                rows.append(r)
                cols.append(e(k, h - 1))
                vals.append(-1.0)
            rhs.append(s0 if h == 0 else 0.0)
            r += 1
    a_eq = coo_matrix((vals, (rows, cols)), shape=(r, N)).tocsr()
    res = linprog(cost, A_eq=a_eq, b_eq=np.array(rhs), bounds=np.column_stack([lower, upper]), method="highs")
    if res.status != 0:
        raise RuntimeError(f"two-stage LP failed: {res.message}")
    x = res.x
    return np.array([x[d(0, h)] - x[c(0, h)] for h in range(F)])


class ScenarioMPC(Policy):
    """Two-stage stochastic rolling optimisation (see the module docstring).

    ``rt`` and ``da`` are the full price tables; only settled days before
    the current one are read for scenarios, and the day's day-ahead prices
    come from the observation."""

    def __init__(self, rt: pd.DataFrame, da: pd.DataFrame, params: BatteryParams, obs_layout: dict[str, slice],
                 centre: str = "da", window_days: int = 30, first_stage: int = 4, dt_hours: float = 0.25,
                 tz: str = ERCOT_TZ, refit_days: int = 7, min_days: int = 7) -> None:
        if centre not in ("da", "anchored"):
            raise ValueError("centre must be 'da' or 'anchored'")
        self.rt = pd.Series(rt["price_usd_per_mwh"].to_numpy(dtype=float),
                            index=pd.DatetimeIndex(rt["interval_start_utc"]).as_unit("ns")).sort_index()
        self.da = pd.Series(da["price_usd_per_mwh"].to_numpy(dtype=float),
                            index=pd.DatetimeIndex(da["interval_start_utc"]).as_unit("ns")).sort_index()
        self.params, self.layout, self.dt_hours, self.tz = params, obs_layout, dt_hours, tz
        self.centre, self.window, self.first_stage = centre, int(window_days), int(first_stage)
        self.name = f"Scenario MPC ({'DA-centred' if centre == 'da' else 'DA-anchored forecast'})"
        self.model = DAAnchoredForecaster(rt, da, tz=tz) if centre == "anchored" else None
        self.refit_days, self.min_days = int(refit_days), int(min_days)
        self._last_fit: dt.date | None = None
        self._spreads = np.zeros((0, DAY))
        self._plan: np.ndarray = np.zeros(0)
        self._k = 0
        self._step = 0
        self._day_start: pd.Timestamp | None = None
        self.days_without_scenarios = 0

    def reset(self, obs: np.ndarray, info: dict[str, Any]) -> None:
        day = dt.date.fromisoformat(info["operating_day"])
        lo, hi = operating_day_bounds_utc(day, self.tz)
        n = int((hi - lo) / INTERVAL)
        self._spreads = spread_scenarios(self.rt, self.da, day, self.window, self.tz) if n == DAY else np.zeros((0, DAY))
        if len(self._spreads) < self.window // 2:
            self._spreads = np.zeros((0, DAY))
            self.days_without_scenarios += 1
        if self.model is not None and (self._last_fit is None or (day - self._last_fit).days >= self.refit_days):
            if self.model.refit(lo, self.min_days):
                self._last_fit = day
        self._day_start, self._step, self._plan, self._k = lo, 0, np.zeros(0), 0

    def _centre(self, obs: np.ndarray, t: pd.Timestamp, horizon: int) -> np.ndarray:
        da = np.asarray(obs[self.layout["da_price_ahead"]][:horizon], dtype=float)
        if self.model is not None and self.model.coef:
            return self.model.predict(t, horizon)
        return da

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        steps_left = int(info["steps_remaining"])
        if self._k >= len(self._plan):
            t = self._day_start + self._step * INTERVAL
            horizon = min(steps_left, int(obs[self.layout["da_ahead_mask"]].sum()))
            centre = self._centre(obs, t, horizon)
            if len(self._spreads):
                s = self._spreads[:, self._step : self._step + horizon]
                if self.centre == "anchored":
                    s = s - s.mean(axis=0, keepdims=True)
                prices = centre[None, :] + s
            else:
                prices = centre[None, :]
            soc = float(obs[self.layout["soc"]][0])
            end_min = terminal_floor(self.params, steps_left - horizon, self.dt_hours)
            self._plan = solve_two_stage(prices, self.params, soc, self.dt_hours, self.first_stage, end_min)
            self._k = 0
        power = self._plan[self._k]
        self._k += 1
        self._step += 1
        return np.array([min(max(power / self.params.power_mw, -1.0), 1.0)])


def day_library(rt: pd.DataFrame | pd.Series, da: pd.DataFrame | pd.Series, tz: str = ERCOT_TZ
                ) -> tuple[list[dt.date], np.ndarray, np.ndarray]:
    """Every complete 96-interval day in the history: its date, RT minus DA
    spread path (96) and day-ahead profile (24, local hours)."""
    def series(x):
        if isinstance(x, pd.DataFrame):
            x = pd.Series(x["price_usd_per_mwh"].to_numpy(dtype=float), index=pd.DatetimeIndex(x["interval_start_utc"]))
        return pd.Series(x.to_numpy(dtype=float), index=pd.DatetimeIndex(x.index).tz_convert("UTC").as_unit("ns"))

    r, a = series(rt), series(da)
    local = r.index.tz_convert(tz)
    hours = pd.DatetimeIndex((r.index.asi8 // DA_INTERVAL.value) * DA_INTERVAL.value, tz="UTC")
    a_rt = a.reindex(hours).to_numpy()
    days, spreads, profiles = [], [], []
    frame = pd.DataFrame({"day": np.array(local.date), "rt": r.to_numpy(), "da": a_rt})
    for day, g in frame.groupby("day", sort=True):
        if len(g) != DAY or g["da"].isna().any():
            continue
        days.append(day)
        spreads.append((g["rt"] - g["da"]).to_numpy())
        profiles.append(g["da"].to_numpy()[::4])
    return days, np.array(spreads), np.array(profiles)


def _transform(x: np.ndarray) -> np.ndarray:
    # compresses scarcity prices so that 2,000 and 3,000 USD/MWh are "both stressed"
    return np.arcsinh(np.asarray(x, dtype=float) / 50.0)


class RegimeScenarioMPC(ScenarioMPC):
    """:class:`ScenarioMPC` whose scenarios are the spread paths of the past
    days whose day-ahead prices looked most like today's.

    ``similarity="level"`` compares the day-ahead mean and peak,
    ``"profile"`` the whole 24-hour day-ahead curve (both after an arcsinh
    transform that compresses scarcity prices). The ``k`` nearest finished
    days before today are the scenarios. ``library`` is the history to draw
    from (post-RTC+B only, or with earlier years); today's day-ahead prices
    come from the observation, published the afternoon before.
    """

    def __init__(self, rt: pd.DataFrame, da: pd.DataFrame, params: BatteryParams, obs_layout: dict[str, slice],
                 library: tuple[list[dt.date], np.ndarray, np.ndarray], similarity: str = "level", k: int = 20,
                 **kw: Any) -> None:
        super().__init__(rt, da, params, obs_layout, centre="da", **kw)
        if similarity not in ("level", "profile"):
            raise ValueError("similarity must be 'level' or 'profile'")
        self.lib_days = np.array(library[0])
        self.lib_spreads, self.lib_profiles = library[1], library[2]
        self.similarity, self.k = similarity, int(k)
        self.name = f"Regime scenario MPC ({similarity}, k={k})"
        self.picked: list[dict[str, Any]] = []

    def _features(self, profile: np.ndarray) -> np.ndarray:
        z = _transform(profile)
        if self.similarity == "profile":
            return z
        return np.column_stack([z.mean(axis=-1), z.max(axis=-1)]) if z.ndim == 2 else np.array([z.mean(), z.max()])

    def reset(self, obs: np.ndarray, info: dict[str, Any]) -> None:
        super().reset(obs, info)  # day bookkeeping; its 30-day scenarios are replaced below
        day = dt.date.fromisoformat(info["operating_day"])
        lo, hi = operating_day_bounds_utc(day, self.tz)
        if int((hi - lo) / INTERVAL) != DAY:
            self._spreads = np.zeros((0, DAY))
            return
        today = np.asarray(obs[self.layout["da_price_ahead"]][:DAY:4], dtype=float)  # published day-ahead, hourly
        past = self.lib_days < day
        if past.sum() < self.k:
            self._spreads = np.zeros((0, DAY))
            self.days_without_scenarios += 1
            return
        cand = self._features(self.lib_profiles[past])
        dist = np.sqrt(((cand - self._features(today)) ** 2).reshape(len(cand), -1).sum(axis=1))
        idx = np.argsort(dist, kind="stable")[: self.k]
        self._spreads = self.lib_spreads[past][idx]
        self.picked.append({"day": str(day), "nearest": [str(d) for d in self.lib_days[past][idx[:3]]],
                            "pre_rtcb_share": float((self.lib_days[past][idx] < dt.date(2025, 12, 5)).mean())})
