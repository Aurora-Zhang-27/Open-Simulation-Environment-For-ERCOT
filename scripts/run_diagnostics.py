"""Forecast diagnostics: oracle fundamentals, learning curve, where the loss is.

    python scripts/download_history.py      # once: pre-RTC+B prices and fundamentals
    python scripts/run_diagnostics.py [--config configs/full_year.yaml]

Writes results/<hub>/diagnostics.json and docs/diagnostics.md. See
rtcb_gym/diagnostics.py for what each check means.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from rtcb_gym.battery import BatteryParams
from rtcb_gym.config import REPO_ROOT, load_config, resolve_path
from rtcb_gym.data.clean import to_date
from rtcb_gym.data.store import processed_path, read_prices
from rtcb_gym.diagnostics import (OracleFundamentalsForecaster, day_detail, error_breakdown, forecast_errors,
                                  interval_log, loss_breakdown, make_mpc, paired, summary)
from rtcb_gym.baselines import DayAheadForecastMPC, PerfectForesight
from rtcb_gym.env import RTCBEnv
from rtcb_gym.evaluation import clean_nan
from rtcb_gym.forecast import DAAnchoredForecaster

WINDOWS = {"1 year": 365, "2 years": 730, "3 years": 1095, "5 years": 1825}
STRESS_DAY = dt.date(2026, 1, 26)


def load(cfg_path: str):
    cfg = load_config(resolve_path(cfg_path))
    m, d = cfg["market"], cfg["data"]
    post = resolve_path(d["processed_dir"])
    diag = resolve_path("data/processed/diagnostics")
    rt = read_prices(processed_path(post, m["location"], m["market"]))
    da = read_prices(processed_path(post, m["location"], cfg["day_ahead"]["market"]))
    rt_pre = read_prices(processed_path(diag, m["location"], f"PRE_RTCB_{m['market']}"))
    da_pre = read_prices(processed_path(diag, m["location"], f"PRE_RTCB_{cfg['day_ahead']['market']}"))
    fund = pd.read_parquet(diag / "ercot_fundamentals_hourly.parquet")
    return cfg, rt, da, pd.concat([rt_pre, rt], ignore_index=True), pd.concat([da_pre, da], ignore_index=True), fund


def job(args: tuple[str, str]) -> tuple[str, pd.DataFrame, dict | None, list | None]:
    name, cfg_path = args
    cfg, rt, da, rt_all, da_all, fund = load(cfg_path)
    m, wf = cfg["market"], cfg["walk_forward"]
    params = BatteryParams.from_dict(cfg["battery"])
    first = to_date(m["start_date"]) + dt.timedelta(days=int(wf["warmup_days"]))
    days = [first + dt.timedelta(days=k) for k in range((to_date(m["end_date"]) - first).days + 1)]
    env = RTCBEnv(rt, params, days=days, tz=m["timezone"], sample="sequential", da_prices=da)
    f, hurdle = wf["forecast"], float(wf["da_anchored"]["hurdle_usd_per_mwh"])
    refit, min_days = int(f["refit_days"]), int(f["min_days"])
    model = None
    if name == "perfect foresight (RT only)":
        policy = PerfectForesight(rt, params)
    elif name == "MPC on DA prices":
        policy = DayAheadForecastMPC(params, env.obs_layout)
    elif name == "DA-anchored (post-RTC+B history)":
        model = DAAnchoredForecaster(rt, da, tz=env.tz)
    elif name.startswith("DA-anchored, "):
        model = DAAnchoredForecaster(rt_all, da_all, tz=env.tz, train_window_days=WINDOWS[name.split(", ")[1]])
    elif name == "oracle fundamentals (Huber)":
        model = OracleFundamentalsForecaster(rt, da, tz=env.tz, fundamentals=fund)
    elif name == "oracle fundamentals (least squares)":
        model = OracleFundamentalsForecaster(rt, da, tz=env.tz, fundamentals=fund, fit_mean=True)
    else:
        raise ValueError(name)
    if model is not None:
        policy = make_mpc(model, params, env, hurdle, refit, min_days, name)
    log = interval_log(env, policy, env.days)
    errors = fits = None
    if model is not None:
        # a fresh copy for the error table, refitted on the same schedule
        fresh = type(model)(**{k: getattr(model, k) for k in ("rt", "da", "tz", "train_window_days")},
                            **({"fundamentals": fund, "fit_mean": model.fit_mean}
                               if isinstance(model, OracleFundamentalsForecaster) else {}))
        errors = error_breakdown(forecast_errors(fresh, env.days, refit, min_days, env.tz), env.tz)
        fits = policy.fits
    return name, log, errors, fits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/full_year.yaml")
    args = ap.parse_args()
    cfg, rt, da, *_ = load(args.config)
    hub = cfg["market"]["location"].lower()
    year = json.loads((REPO_ROOT / "results" / hub / "full_year.json").read_text())
    rows = {r["policy"]: r for r in year["rows"]}
    da_rt_bound = rows["Perfect foresight (DA + RT)"]["revenue_usd"]
    names = ["perfect foresight (RT only)", "MPC on DA prices", "DA-anchored (post-RTC+B history)",
             "oracle fundamentals (Huber)", "oracle fundamentals (least squares)",
             *[f"DA-anchored, {w} window" .replace(" window", "") for w in WINDOWS]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = {n: (log, err, fits) for n, log, err, fits in pool.map(job, [(n, args.config) for n in names])}
    bound = out["perfect foresight (RT only)"][0]
    params = BatteryParams.from_dict(cfg["battery"])
    held = [d for d in (dt.date.fromisoformat(x) for x in year["scored_days"])
            if dt.date.fromisoformat(cfg["walk_forward"]["windows"]["held_out"][0]) <= d]
    results = {}
    for n, (log, err, fits) in out.items():
        r = {**summary(log, bound, da_rt_bound, params), "forecast_errors": err, "refits": len(fits or [])}
        if n != "perfect foresight (RT only)":
            r["loss"] = loss_breakdown(log, bound, env_tz(cfg))
            r["vs_MPC_on_DA_prices"] = {"year": paired(log, out["MPC on DA prices"][0]),
                                        "held_out": paired(log, out["MPC on DA prices"][0], held)}
            r["vs_DA_anchored_post"] = {"year": paired(log, out["DA-anchored (post-RTC+B history)"][0]),
                                        "held_out": paired(log, out["DA-anchored (post-RTC+B history)"][0], held)}
        results[n] = r
        print(f"{n}: {r['revenue_usd']:,.0f}  RT-only capture {r['capture_rt_only']:.3f}", flush=True)
    published = rows["Forecast + MPC (DA-anchored)"]["revenue_usd"]
    check = results["DA-anchored (post-RTC+B history)"]["revenue_usd"]
    print(f"consistency: published DA-anchored {published:,.2f}, rerun {check:,.2f}")
    da_series = pd.Series(da["price_usd_per_mwh"].to_numpy(), index=pd.DatetimeIndex(da["interval_start_utc"]))
    detail = day_detail({k: out[k][0] for k in ("MPC on DA prices", "DA-anchored (post-RTC+B history)",
                                                 "oracle fundamentals (least squares)")}, bound, da_series, STRESS_DAY,
                        env_tz(cfg))
    payload = {"hub": cfg["market"]["location"], "scored_days": len(year["scored_days"]),
               "held_out_days": len(held), "da_rt_bound_usd": da_rt_bound,
               "consistency": {"published_da_anchored_usd": published, "rerun_usd": check},
               "results": results, "stress_day": str(STRESS_DAY), "stress_day_by_hour": detail,
               "history_report": json.loads((resolve_path("data/processed/diagnostics")
                                             / f"history_{hub}.report.json").read_text())}
    (REPO_ROOT / "results" / hub / "diagnostics.json").write_text(json.dumps(clean_nan(payload), indent=2, default=str) + "\n")
    print(f"wrote results/{hub}/diagnostics.json")


def env_tz(cfg) -> str:
    return cfg["market"]["timezone"]


if __name__ == "__main__":
    main()
