"""Scenario-based (two-stage stochastic) rolling optimisation against the
deterministic baselines, one year walk-forward, existing data only.

    python scripts/run_stochastic.py [--configs configs/full_year.yaml configs/full_year_hb_houston.yaml]

Same setting as docs/diagnostics.md: day-ahead + real time, 15-minute
intervals, no day-ahead position, the 339 scored days. Writes
results/<hub>/stochastic.json; scripts/make_stochastic_report.py turns it
into docs/stochastic.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rtcb_gym.baselines import DayAheadForecastMPC, PerfectForesight
from rtcb_gym.battery import BatteryParams
from rtcb_gym.config import REPO_ROOT, load_config, resolve_path
from rtcb_gym.data.clean import to_date
from rtcb_gym.data.store import processed_path, read_prices
from rtcb_gym.diagnostics import day_detail, interval_log, loss_breakdown, paired, summary
from rtcb_gym.env import RTCBEnv
from rtcb_gym.evaluation import bootstrap_ci, clean_nan, risk_metrics
from rtcb_gym.stochastic import ScenarioMPC

NAMES = ["perfect foresight (RT only)", "MPC on DA prices", "Scenario MPC (DA-centred)",
         "Scenario MPC (DA-anchored forecast)"]
STRESS_DAY = dt.date(2026, 1, 26)


def setup(cfg_path: str):
    cfg = load_config(resolve_path(cfg_path))
    m, d, wf = cfg["market"], cfg["data"], cfg["walk_forward"]
    post = resolve_path(d["processed_dir"])
    rt = read_prices(processed_path(post, m["location"], m["market"]))
    da = read_prices(processed_path(post, m["location"], cfg["day_ahead"]["market"]))
    params = BatteryParams.from_dict(cfg["battery"])
    first = to_date(m["start_date"]) + dt.timedelta(days=int(wf["warmup_days"]))
    days = [first + dt.timedelta(days=k) for k in range((to_date(m["end_date"]) - first).days + 1)]
    env = RTCBEnv(rt, params, days=days, tz=m["timezone"], sample="sequential", da_prices=da)
    return cfg, rt, da, params, env


def job(args: tuple[str, str]):
    cfg_path, name = args
    cfg, rt, da, params, env = setup(cfg_path)
    f = cfg["walk_forward"]["forecast"]
    if name == "perfect foresight (RT only)":
        policy = PerfectForesight(rt, params)
    elif name == "MPC on DA prices":
        policy = DayAheadForecastMPC(params, env.obs_layout)
    else:
        centre = "da" if "DA-centred" in name else "anchored"
        policy = ScenarioMPC(rt, da, params, env.obs_layout, centre=centre, tz=env.tz,
                             refit_days=int(f["refit_days"]), min_days=int(f["min_days"]))
    log = interval_log(env, policy, env.days)
    return cfg_path, name, log, getattr(policy, "days_without_scenarios", None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["configs/full_year.yaml", "configs/full_year_hb_houston.yaml"])
    args = ap.parse_args()
    jobs = [(c, n) for c in args.configs for n in NAMES]
    with ProcessPoolExecutor(max_workers=4) as pool:
        done = list(pool.map(job, jobs))
    for cfg_path in args.configs:
        cfg, rt, da, params, env = setup(cfg_path)
        hub = cfg["market"]["location"].lower()
        logs = {n: log for c, n, log, _ in done if c == cfg_path}
        no_scen = {n: k for c, n, _, k in done if c == cfg_path and k is not None}
        year = json.loads((REPO_ROOT / "results" / hub / "full_year.json").read_text())
        da_rt_bound = next(r for r in year["rows"] if r["policy"] == "Perfect foresight (DA + RT)")["revenue_usd"]
        held_from = dt.date.fromisoformat(cfg["walk_forward"]["windows"]["held_out"][0])
        held = [d for d in env.days if d >= held_from]
        bound = logs["perfect foresight (RT only)"]
        out = {}
        for n, log in logs.items():
            daily = log.groupby("day")["revenue_usd"].sum()
            r = {**summary(log, bound, da_rt_bound, params), **risk_metrics(daily.to_numpy()),
                 "revenue_ci95_usd": bootstrap_ci(daily.to_numpy())}
            held_log = log[log["day"].isin(held)]
            held_bound = bound[bound["day"].isin(held)]
            r["held_out"] = {
                "capture_rt_only": float(held_log["revenue_usd"].sum() / held_bound["revenue_usd"].sum()),
                "capture_rt_only_ci95": bootstrap_ci(held_log.groupby("day")["revenue_usd"].sum().to_numpy(),
                                                     held_bound.groupby("day")["revenue_usd"].sum().to_numpy()),
            }
            if n != "perfect foresight (RT only)":
                r["loss"] = loss_breakdown(log, bound, env.tz)
                r["vs_MPC_on_DA_prices"] = {"year": paired(log, logs["MPC on DA prices"]),
                                            "held_out": paired(log, logs["MPC on DA prices"], held)}
                r["stress_day_usd"] = float(log[log["day"] == STRESS_DAY]["revenue_usd"].sum())
            out[n] = r
            print(f"{hub} {n}: {r['revenue_usd']:,.0f}  RT-only capture {r['capture_rt_only']:.3f}", flush=True)
        # the published deterministic runs must be reproduced exactly (same env, same days)
        published = next(r for r in year["runs"] if r["policy"] == "MPC on DA prices")["revenue_usd"]
        da_series = __import__("pandas").Series(da["price_usd_per_mwh"].to_numpy(),
                                                index=__import__("pandas").DatetimeIndex(da["interval_start_utc"]))
        detail = day_detail({k: logs[k] for k in NAMES[1:]}, bound, da_series, STRESS_DAY, env.tz)
        payload = {"hub": cfg["market"]["location"], "scored_days": len(env.days), "held_out_days": len(held),
                   "da_rt_bound_usd": da_rt_bound, "days_without_scenarios": no_scen,
                   "consistency": {"published_mpc_on_da_usd": published,
                                   "rerun_usd": out["MPC on DA prices"]["revenue_usd"]},
                   "results": out, "stress_day": str(STRESS_DAY), "stress_day_by_hour": detail}
        (REPO_ROOT / "results" / hub / "stochastic.json").write_text(
            json.dumps(clean_nan(payload), indent=2, default=str) + "\n")
        print(f"{hub}: consistency published {published:,.2f} rerun {out['MPC on DA prices']['revenue_usd']:,.2f}")
        print(f"wrote results/{hub}/stochastic.json")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
