"""A real-time price forecaster for rolling optimisation, refitted walk-forward.

The forecast of the 15-minute real-time price of interval ``k = t + h``,
made before interval ``t`` is dispatched, is a linear model of what is
known at that moment::

    da        day-ahead price of k's hour (published 13:30 the day before)
    lag_1d    real-time price of k - 1 day
    lag_7d    real-time price of k - 7 days
    last      real-time price of t - 1 (the newest settled interval)
    last_1h   mean real-time price of t - 4 .. t - 1
    spread    last minus the day-ahead price of t - 1's hour

with one set of coefficients per horizon band (the newest price matters a
lot for the next interval and little for the evening). It is fitted by
ridge least squares, on targets clipped to the training data's 0.5% and
99.5% quantiles so that a few scarcity spikes do not set the coefficients.

Walk-forward: :meth:`WalkForwardForecaster.refit` takes a cutoff time and
uses only intervals that ended by then and day-ahead prices published by
then. A forecast made at time ``t`` reads only prices settled before ``t``
and day-ahead prices published before ``t``; tests change every later price
and check that nothing moves.

Plain NumPy, deterministic, no extra dependency.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from rtcb_gym.baselines.forecast_mpc import ForecastMPC
from rtcb_gym.battery import BatteryParams
from rtcb_gym.data.clean import DA_INTERVAL, ERCOT_TZ, INTERVAL, operating_day_bounds_utc
from rtcb_gym.day_ahead import decision_time_utc

DAY = 96  # 15-minute intervals
WEEK = 7 * DAY
# horizon bands [lo, hi): separate coefficients for each
BANDS = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 96))
FEATURES = ("intercept", "da", "lag_1d", "lag_7d", "last", "last_1h", "spread")


def _series(x: pd.DataFrame | pd.Series) -> pd.Series:
    if isinstance(x, pd.DataFrame):
        x = pd.Series(x["price_usd_per_mwh"].to_numpy(dtype=np.float64),
                      index=pd.DatetimeIndex(x["interval_start_utc"]))
    return pd.Series(x.to_numpy(dtype=np.float64),
                     index=pd.DatetimeIndex(x.index).tz_convert("UTC").as_unit("ns")).sort_index()


@dataclass
class WalkForwardForecaster:
    """Holds the full price history; only ever *uses* what a cutoff allows."""

    features = FEATURES

    rt: pd.DataFrame | pd.Series
    da: pd.DataFrame | pd.Series
    tz: str = ERCOT_TZ
    publish_time: str = "13:30"  # day-ahead results for D, local time on D-1
    ridge: float = 1e-3
    clip_quantiles: tuple[float, float] = (0.005, 0.995)
    decision_stride: int = 4  # training decision times: every hour
    robust: bool = False  # Huber loss instead of least squares
    train_window_days: int | None = None  # train on the last N days before each cutoff only (None: all)
    clip_features: bool = False  # clip features to their training 1% .. 99% range
    coef: dict[tuple[int, int], np.ndarray] = field(default_factory=dict, init=False)
    feature_bounds: tuple[np.ndarray, np.ndarray] | None = field(default=None, init=False)
    fitted_until: pd.Timestamp | None = field(default=None, init=False)
    n_train_days: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        rt, da = _series(self.rt), _series(self.da)
        # a regular 15-minute grid, NaN where an interval is missing
        grid = pd.date_range(rt.index[0], rt.index[-1], freq=INTERVAL).as_unit("ns")
        self._ts = grid
        self._ns = grid.asi8
        self._rt = rt.reindex(grid).to_numpy()
        hour = (self._ns // DA_INTERVAL.value) * DA_INTERVAL.value
        self._da = da.reindex(pd.DatetimeIndex(hour, tz="UTC")).to_numpy()
        # when the day-ahead price of each interval became public
        day = np.array(grid.tz_convert(self.tz).date)
        publish = {d: decision_time_utc(d, self.publish_time, self.tz).value for d in np.unique(day)}
        self._da_public = np.array([publish[d] for d in day], dtype=np.int64)
        self._first_day = day[0]

    # ------------------------------------------------------------ features
    def _index(self, t: pd.Timestamp) -> int:
        i = int(np.searchsorted(self._ns, pd.Timestamp(t).as_unit("ns").value))
        if i >= len(self._ns) or self._ns[i] != pd.Timestamp(t).value:
            raise ValueError(f"{t} is not an interval start in the price history")
        return i

    def _features(self, i: int, horizons: np.ndarray, cutoff_ns: int) -> np.ndarray:
        """Feature rows for targets i + h, decision before interval i.

        Every value read must be settled (interval end <= cutoff) or, for
        day-ahead prices, published by the cutoff; anything else is NaN.
        """
        k = i + horizons
        rt, ns, da = self._rt, self._ns, self._da

        def settled(j: np.ndarray) -> np.ndarray:
            j = np.asarray(j)
            ok = (j >= 0) & (j < len(rt))
            out = np.full(j.shape, np.nan)
            jj = j[ok]
            known = ns[jj] + INTERVAL.value <= cutoff_ns
            vals = np.where(known, rt[jj], np.nan)
            out[ok] = vals
            return out

        da_k = np.full(k.shape, np.nan)
        ok = k < len(da)
        da_k[ok] = np.where(self._da_public[k[ok]] <= cutoff_ns, da[k[ok]], np.nan)
        last = settled(np.array([i - 1]))[0]
        last_1h = np.nanmean(settled(np.arange(i - 4, i))) if i >= 4 else np.nan
        da_last = da[i - 1] if i >= 1 and self._da_public[i - 1] <= cutoff_ns else np.nan
        n = len(horizons)
        return np.column_stack([
            np.ones(n), da_k, settled(k - DAY), settled(k - WEEK),
            np.full(n, last), np.full(n, last_1h), np.full(n, last - da_last),
        ])

    # ----------------------------------------------------------------- fit
    def refit(self, cutoff: pd.Timestamp, min_days: int = 14) -> bool:
        """Fit on everything settled by ``cutoff``. Returns False (and keeps
        the previous model, if any) when fewer than ``min_days`` of history
        are available."""
        cutoff_ns = pd.Timestamp(cutoff).as_unit("ns").value
        first = WEEK + 4  # the first decision time with a 7-day lag
        last = int(np.searchsorted(self._ns, cutoff_ns))
        if self.train_window_days is not None:
            window_start = cutoff_ns - self.train_window_days * DAY * INTERVAL.value
            first = max(first, int(np.searchsorted(self._ns, window_start)))
        n_days = (last - first) // DAY
        if n_days < min_days:
            return False
        rows, targets, bands = [], [], []
        h = np.arange(DAY)
        for i in range(first, last, self.decision_stride):
            # targets must also have settled by the cutoff
            usable = h[i + h < len(self._ns)]
            usable = usable[self._ns[i + usable] + INTERVAL.value <= cutoff_ns]
            if not len(usable):
                continue
            # a training row may use any value that was known at *its* decision time
            rows.append(self._features(i, usable, self._ns[i]))
            targets.append(self._target(i, usable))
            bands.append(usable)
        x, y, hz = np.vstack(rows), np.concatenate(targets), np.concatenate(bands)
        lo, hi = np.nanquantile(y, self.clip_quantiles)
        y = np.clip(y, lo, hi)
        if self.clip_features:
            self.feature_bounds = (np.nanquantile(x, 0.01, axis=0), np.nanquantile(x, 0.99, axis=0))
            x = np.clip(x, *self.feature_bounds)
        coef = {}
        for band in BANDS:
            sel = (hz >= band[0]) & (hz < band[1]) & np.isfinite(y)
            xb, yb = x[sel], y[sel]
            # missing features (gaps) are filled with the band's training mean
            means = np.nanmean(xb, axis=0)
            xb = np.where(np.isnan(xb), means, xb)
            scale = np.where(xb[:, 1:].std(axis=0) > 0, xb[:, 1:].std(axis=0), 1.0)
            xs = np.column_stack([xb[:, :1], (xb[:, 1:] - means[1:]) / scale])
            penalty = self.ridge * len(yb) * np.diag([0.0] + [1.0] * (xs.shape[1] - 1))
            beta = np.linalg.solve(xs.T @ xs + penalty, xs.T @ yb)
            if self.robust:  # Huber loss by iteratively reweighted least squares
                for _ in range(20):
                    r = yb - xs @ beta
                    delta = 1.345 * max(np.median(np.abs(r - np.median(r))) / 0.6745, 1e-6)
                    w = np.minimum(1.0, delta / np.maximum(np.abs(r), 1e-12))
                    xw = xs * w[:, None]
                    new = np.linalg.solve(xw.T @ xs + penalty, xw.T @ yb)
                    if np.max(np.abs(new - beta)) < 1e-8:
                        beta = new
                        break
                    beta = new
            coef[band] = np.concatenate([[beta[0] - (beta[1:] * means[1:] / scale).sum()], beta[1:] / scale, means])
        self.coef = coef
        self.fitted_until = pd.Timestamp(cutoff)
        self.n_train_days = int(n_days)
        return True

    # ------------------------------------------------------------- predict
    def predict(self, t: pd.Timestamp, horizon: int) -> np.ndarray:
        """Forecast of intervals t .. t + horizon - 1, made before t."""
        if not self.coef:
            raise RuntimeError("call refit() first")
        if not 1 <= horizon <= DAY:
            raise ValueError(f"horizon must be in [1, {DAY}]")
        i = self._index(t)
        h = np.arange(horizon)
        x = self._features(i, h, self._ns[i])
        if self.feature_bounds is not None:
            x = np.where(np.isnan(x), x, np.clip(x, *self.feature_bounds))
        out = np.empty(horizon)
        n = len(self.features)
        for band, c in self.coef.items():
            sel = (h >= band[0]) & (h < band[1])
            if sel.any():
                beta, means = c[:n], c[n:]
                xb = np.where(np.isnan(x[sel]), means, x[sel])
                out[sel] = xb @ beta
        return self._inverse(i, h, out)

    def _target(self, i: int, horizons: np.ndarray) -> np.ndarray:
        """What the model is fitted to: the real-time price (subclasses: a transform)."""
        return self._rt[i + horizons]

    def _inverse(self, i: int, horizons: np.ndarray, pred: np.ndarray) -> np.ndarray:
        return pred

    def coefficients(self) -> dict[str, dict[str, float]]:
        n = len(self.features)
        return {f"h{lo}-{hi - 1}": dict(zip(self.features, map(float, c[:n]))) for (lo, hi), c in self.coef.items()}


SPREAD_FEATURES = ("intercept", "spread_last", "spread_1h")


class DAAnchoredForecaster(WalkForwardForecaster):
    """The published day-ahead price plus the current real-time minus
    day-ahead spread, decaying with the horizon.

    For each horizon band it fits, with a Huber loss (a few scarcity spikes
    do not set the coefficients):

        RT(k) - DA(k) = a + b * spread of the newest interval + c * spread of the last hour

    so the forecast is the day-ahead price where the spread has faded, and
    follows real time where it has not. Same walk-forward rules as the
    parent: anything not settled or published by the decision time is
    unknown. Chosen among five spread designs on the development window
    2025-12-19 .. 2026-03-18 only (docs/report.md).
    """

    features = SPREAD_FEATURES

    def __post_init__(self) -> None:
        super().__post_init__()
        self.robust = True

    def _features(self, i: int, horizons: np.ndarray, cutoff_ns: int) -> np.ndarray:
        base = super()._features(i, horizons, cutoff_ns)  # intercept, da, lag_1d, lag_7d, last, last_1h, spread
        if i >= 4:
            hour = np.arange(i - 4, i)
            da_hour = np.where(self._da_public[hour] <= cutoff_ns, self._da[hour], np.nan)
            spread_1h = base[0, 5] - np.nanmean(da_hour) if np.isfinite(da_hour).any() else np.nan
        else:
            spread_1h = np.nan
        n = len(horizons)
        return np.column_stack([base[:, 0], base[:, 6], np.full(n, spread_1h)])

    def _target(self, i: int, horizons: np.ndarray) -> np.ndarray:
        k = i + horizons
        published = self._da_public[k] <= self._ns[i]
        return np.where(published, self._rt[k] - self._da[k], np.nan)

    def _inverse(self, i: int, horizons: np.ndarray, pred: np.ndarray) -> np.ndarray:
        k = i + horizons
        da_k = np.where(self._da_public[k] <= self._ns[i], self._da[k], np.nan)
        out = da_k + pred
        # a target whose day-ahead price is not published yet: yesterday's price
        fallback = self._rt[k - DAY]
        return np.where(np.isfinite(out), out, fallback)


class LearnedForecastMPC(ForecastMPC):
    """Rolling optimisation (the MPC of :class:`ForecastMPC`) on the
    walk-forward forecast, refitted at the start of every ``refit_days``-th
    operating day on all history settled by then. Before ``min_days`` of
    history exist it falls back to persistence."""

    name = "Forecast + MPC (learned forecast)"

    def __init__(self, forecaster: WalkForwardForecaster, params: BatteryParams, obs_layout: dict[str, slice],
                 dt_hours: float = 0.25, refit_days: int = 30, min_days: int = 14,
                 hurdle_usd_per_mwh: float = 0.0) -> None:
        super().__init__(params, obs_layout, dt_hours, hurdle_usd_per_mwh=hurdle_usd_per_mwh)
        if abs(dt_hours - 0.25) > 1e-9:
            raise ValueError("the learned forecast is for 15-minute intervals")
        self.model = forecaster
        self.refit_days, self.min_days = int(refit_days), int(min_days)
        self._t: pd.Timestamp | None = None
        self._last_fit_day: dt.date | None = None
        self.fits: list[dict[str, Any]] = []

    def reset(self, obs: np.ndarray, info: dict[str, Any]) -> None:
        day = dt.date.fromisoformat(info["operating_day"])
        due = self._last_fit_day is None or (day - self._last_fit_day).days >= self.refit_days
        if due:
            cutoff, _ = operating_day_bounds_utc(day, self.model.tz)
            if self.model.refit(cutoff, self.min_days):
                self._last_fit_day = day
                self.fits.append({"day": str(day), "train_days": self.model.n_train_days})
        self._t = pd.Timestamp(info["interval_start_utc"])

    def forecast(self, obs: np.ndarray, horizon: int) -> np.ndarray:
        if not self.model.coef:
            return super().forecast(obs, horizon)  # persistence until there is enough history
        return self.model.predict(self._t, horizon)

    def act(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        # reset's info names the interval about to be dispatched; a step's
        # info names the one just settled, so the next is one interval later
        t = pd.Timestamp(info["interval_start_utc"])
        self._t = t + INTERVAL if "price_usd_per_mwh" in info else t
        return super().act(obs, info)
