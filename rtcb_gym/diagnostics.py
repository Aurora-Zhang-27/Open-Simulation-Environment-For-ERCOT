"""Is the forecast weak because of missing information or because of the model?

Three checks, all on the one-year two-settlement setting at one hub, with
no day-ahead position (revenue is the real-time dispatch), so the
benchmark is perfect foresight in real time only:

1. Oracle fundamentals. :class:`OracleFundamentalsForecaster` adds, for
   the target interval, what actually happened: net load, load minus
   ERCOT's load forecast (the surprise), outage capacity, and a hinge for
   tight supply. It looks ahead on purpose. If capture barely moves even
   with the answers, the information was not the bottleneck; if it jumps,
   a forecast of those quantities is worth building.
2. Learning curve. The DA-anchored forecaster trained on the last 1, 2, 3
   or 5 years before each refit. Only about one year after RTC+B exists,
   so longer windows reach back into the previous market design: this
   also tests whether that history helps or hurts.
3. Where the loss is. Per interval, the gap between perfect foresight and
   each strategy, and the forecast error, split by hour of day and by
   price level (the top 5% of real-time prices), with 2026-01-26 hour by
   hour.

Every strategy except the oracle keeps the no-look-ahead rules.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rtcb_gym.baselines import DayAheadForecastMPC, PerfectForesight, Policy
from rtcb_gym.battery import BatteryParams
from rtcb_gym.data.clean import DA_INTERVAL, ERCOT_TZ, INTERVAL, operating_day_bounds_utc
from rtcb_gym.env import RTCBEnv
from rtcb_gym.evaluation import bootstrap_ci
from rtcb_gym.forecast import DAY, DAAnchoredForecaster, LearnedForecastMPC

ORACLE_FEATURES = ("intercept", "spread_last", "spread_1h", "net_load_gw", "load_surprise_gw", "outage_gw",
                   "tightness_hinge_gw")


@dataclass
class OracleFundamentalsForecaster(DAAnchoredForecaster):
    """DA-anchored forecast plus the realized fundamentals of the target
    interval (LOOKS AHEAD: a diagnostic upper bound, never a strategy)."""

    fundamentals: pd.DataFrame | None = None  # hourly, UTC index: net_load_mw, load_mw, load_forecast_mw, outage_mw
    fit_mean: bool = False  # least squares on unclipped targets instead of Huber

    features = ORACLE_FEATURES

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.fit_mean:
            self.robust = False
            self.clip_quantiles = (0.0, 1.0)
        f = self.fundamentals
        hour = pd.DatetimeIndex((self._ns // DA_INTERVAL.value) * DA_INTERVAL.value, tz="UTC")
        aligned = f.reindex(hour)
        self._net = aligned["net_load_mw"].to_numpy() / 1000
        self._surprise = (aligned["load_mw"] - aligned["load_forecast_mw"]).to_numpy() / 1000
        self._outage = aligned["outage_mw"].to_numpy() / 1000
        self._tight = self._net + self._outage
        self._tau: float | None = None

    def refit(self, cutoff: pd.Timestamp, min_days: int = 14) -> bool:
        # the hinge's knee: the 90th percentile of tightness in the data before the cutoff
        upto = int(np.searchsorted(self._ns, pd.Timestamp(cutoff).as_unit("ns").value))
        past = self._tight[:upto]
        if np.isfinite(past).sum() > DAY:
            self._tau = float(np.nanquantile(past, 0.9))
        return super().refit(cutoff, min_days)

    def _features(self, i: int, horizons: np.ndarray, cutoff_ns: int) -> np.ndarray:
        base = super()._features(i, horizons, cutoff_ns)  # intercept, spread_last, spread_1h
        k = np.minimum(i + horizons, len(self._ns) - 1)
        tau = self._tau if self._tau is not None else np.nanquantile(self._tight, 0.9)
        return np.column_stack([base, self._net[k], self._surprise[k], self._outage[k],
                                np.maximum(self._tight[k] - tau, 0.0)])


# ------------------------------------------------------------------ runs
def interval_log(env: RTCBEnv, policy: Policy, days: list[dt.date]) -> pd.DataFrame:
    """Run ``policy`` with no day-ahead position and keep every interval."""
    rows = []
    for day in days:
        obs, info = env.reset(options={"day": day})
        policy.reset(obs, info)
        done = False
        while not done:
            obs, reward, done, _, step = env.step(policy.act(obs, info))
            info = step
            rows.append((step["interval_start_utc"], step["price_usd_per_mwh"], step["actual_power_mw"], reward))
    df = pd.DataFrame(rows, columns=["interval_start_utc", "price", "power_mw", "revenue_usd"])
    df["day"] = df["interval_start_utc"].dt.tz_convert(env.tz).dt.date
    return df.set_index("interval_start_utc")


def summary(log: pd.DataFrame, bound: pd.DataFrame, da_rt_bound_usd: float, params: BatteryParams) -> dict[str, Any]:
    daily, daily_bound = log.groupby("day")["revenue_usd"].sum(), bound.groupby("day")["revenue_usd"].sum()
    return {
        "revenue_usd": float(log["revenue_usd"].sum()),
        "capture_rt_only": float(log["revenue_usd"].sum() / bound["revenue_usd"].sum()),
        "capture_rt_only_ci95": bootstrap_ci(daily.to_numpy(), daily_bound.to_numpy()),
        "capture_da_rt": float(log["revenue_usd"].sum() / da_rt_bound_usd),
        # storage-side energy discharged / capacity, per day
        "cycles_per_day": float(log["power_mw"].clip(lower=0).sum() * 0.25 / params.eta_discharge
                                / params.energy_mwh / len(daily)),
    }


def paired(a: pd.DataFrame, b: pd.DataFrame, days: list[dt.date] | None = None) -> dict[str, Any]:
    da, db = a.groupby("day")["revenue_usd"].sum(), b.groupby("day")["revenue_usd"].sum()
    d = (da - db).dropna()
    if days is not None:
        d = d[d.index.isin(days)]
    lo, hi = bootstrap_ci(d.to_numpy())
    return {"difference_usd": float(d.sum()), "ci95_usd": [lo, hi], "days": len(d),
            "established": bool(lo > 0 or hi < 0), "share_of_days_better": float((d > 0).mean())}


def loss_breakdown(log: pd.DataFrame, bound: pd.DataFrame, tz: str = ERCOT_TZ, peak_hours=(16, 21)) -> dict[str, Any]:
    """Where the gap to perfect foresight (real time only) comes from."""
    gap = bound["revenue_usd"] - log["revenue_usd"].reindex(bound.index)
    price = bound["price"]
    local_hour = bound.index.tz_convert(tz).hour
    top5 = price >= price.quantile(0.95)
    top1 = price >= price.quantile(0.99)
    peak = (local_hour >= peak_hours[0]) & (local_hour < peak_hours[1])
    total = gap.sum()
    daily_gap = gap.groupby(bound["day"]).sum().sort_values(ascending=False)
    n10 = max(1, int(np.ceil(0.1 * len(daily_gap))))
    return {
        "gap_usd": float(total),
        "share_top5pct_price_intervals": float(gap[top5].sum() / total),
        "share_top1pct_price_intervals": float(gap[top1].sum() / total),
        "share_peak_hours": float(gap[peak].sum() / total),
        "peak_hours_local": f"{peak_hours[0]:02d}:00-{peak_hours[1]:02d}:00",
        "share_top10pct_days": float(daily_gap.iloc[:n10].sum() / total),
        "worst_gap_days": {str(k): float(v) for k, v in daily_gap.iloc[:5].items()},
        "gap_by_local_hour_usd": {int(h): float(v) for h, v in gap.groupby(local_hour).sum().items()},
    }


def forecast_errors(model: DAAnchoredForecaster, days: list[dt.date], refit_days: int, min_days: int,
                    tz: str = ERCOT_TZ) -> pd.DataFrame:
    """Forecasts made on the hour for the rest of the day, every target kept."""
    rows, last_fit = [], None
    for day in days:
        if last_fit is None or (day - last_fit).days >= refit_days:
            if model.refit(operating_day_bounds_utc(day, tz)[0], min_days):
                last_fit = day
        if not model.coef:
            continue
        lo, hi = operating_day_bounds_utc(day, tz)
        i0, i1 = int(np.searchsorted(model._ns, lo.value)), int(np.searchsorted(model._ns, hi.value))
        for i in range(i0, i1, 4):
            n = min(DAY, i1 - i)
            p = model.predict(pd.Timestamp(model._ns[i], tz="UTC"), n)
            k = np.arange(i, i + n)
            rows.append(np.column_stack([np.full(n, model._ns[i]), model._ns[k], np.arange(n), p, model._rt[k],
                                         model._da[k]]))
    a = np.vstack(rows)
    df = pd.DataFrame(a[:, 2:], columns=["lead", "forecast", "actual", "da"])
    df["decision_utc"] = pd.to_datetime(a[:, 0].astype(np.int64), utc=True)
    df["target_utc"] = pd.to_datetime(a[:, 1].astype(np.int64), utc=True)
    return df


def error_breakdown(err: pd.DataFrame, tz: str = ERCOT_TZ, peak_hours=(16, 21)) -> dict[str, Any]:
    e = (err["forecast"] - err["actual"]).abs()
    e_da = (err["da"] - err["actual"]).abs()
    top5 = err["actual"] >= err["actual"].quantile(0.95)
    hour = err["target_utc"].dt.tz_convert(tz).dt.hour
    peak = (hour >= peak_hours[0]) & (hour < peak_hours[1])
    return {
        "mae_usd_per_mwh": float(e.mean()), "mae_da_price": float(e_da.mean()),
        "share_abs_error_top5pct_price": float(e[top5].sum() / e.sum()),
        "share_abs_error_peak_hours": float(e[peak].sum() / e.sum()),
        "mae_top5pct_price": float(e[top5].mean()), "mae_rest": float(e[~top5].mean()),
        "mae_by_local_hour": {int(h): float(v) for h, v in e.groupby(hour).mean().items()},
        "bias_top5pct_price": float((err["forecast"] - err["actual"])[top5].mean()),
    }


def day_detail(logs: dict[str, pd.DataFrame], bound: pd.DataFrame, da: pd.Series, day: dt.date,
               tz: str = ERCOT_TZ) -> list[dict[str, Any]]:
    """Hour by hour on one day: prices, each strategy's energy and revenue."""
    sel = bound["day"] == day
    b = bound[sel]
    hour = b.index.tz_convert(tz).hour
    out = []
    for h in sorted(set(hour)):
        m = hour == h
        idx = b.index[m]
        row = {"hour": int(h), "rt_price": float(b["price"][m].mean()),
               "da_price": float(da.reindex([idx[0].floor("h")]).iloc[0]),
               "perfect_foresight_mw": float(b["power_mw"][m].mean()),
               "perfect_foresight_usd": float(b["revenue_usd"][m].sum())}
        for name, log in logs.items():
            lg = log.reindex(idx)
            row[f"{name}_mw"] = float(lg["power_mw"].mean())
            row[f"{name}_usd"] = float(lg["revenue_usd"].sum())
        out.append(row)
    return out


def make_mpc(model: DAAnchoredForecaster, params: BatteryParams, env: RTCBEnv, hurdle: float, refit_days: int,
             min_days: int, name: str) -> LearnedForecastMPC:
    p = LearnedForecastMPC(model, params, env.obs_layout, refit_days=refit_days, min_days=min_days,
                           hurdle_usd_per_mwh=hurdle)
    p.name = name
    return p


__all__ = ["OracleFundamentalsForecaster", "interval_log", "summary", "paired", "loss_breakdown", "forecast_errors",
           "error_breakdown", "day_detail", "make_mpc", "PerfectForesight", "DayAheadForecastMPC", "INTERVAL"]
