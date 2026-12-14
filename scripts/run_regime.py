"""Regime-conditioned scenario MPC: choose on the development window, then
evaluate once on the full year. Existing data only.

    python scripts/run_regime.py --stage dev      # 8 settings, HB_WEST, 2025-12-19 .. 2026-03-18
    python scripts/run_regime.py --stage final    # the best dev setting, full year, both hubs

The comparison is the deterministic MPC on DA prices and the perfect-
foresight bounds of results/<hub>/full_year.json, on the same days.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from rtcb_gym.battery import BatteryParams
from rtcb_gym.config import REPO_ROOT, load_config, resolve_path
from rtcb_gym.data.clean import to_date
from rtcb_gym.data.store import processed_path, read_prices
from rtcb_gym.env import RTCBEnv
from rtcb_gym.evaluation import bootstrap_ci, clean_nan, risk_metrics, run_policy
from rtcb_gym.stochastic import RegimeScenarioMPC, day_library

CONFIGS = {"HB_WEST": "configs/full_year.yaml", "HB_HOUSTON": "configs/full_year_hb_houston.yaml"}
GRID = list(itertools.product(["level", "profile"], ["post-RTC+B", "with pre-RTC+B"], [10, 20]))
STRESS_DAY = "2026-01-26"


def setup(hub: str):
    cfg = load_config(resolve_path(CONFIGS[hub]))
    m, d, wf = cfg["market"], cfg["data"], cfg["walk_forward"]
    post = resolve_path(d["processed_dir"])
    rt = read_prices(processed_path(post, m["location"], m["market"]))
    da = read_prices(processed_path(post, m["location"], cfg["day_ahead"]["market"]))
    params = BatteryParams.from_dict(cfg["battery"])
    first = to_date(m["start_date"]) + dt.timedelta(days=int(wf["warmup_days"]))
    days = [first + dt.timedelta(days=k) for k in range((to_date(m["end_date"]) - first).days + 1)]
    env = RTCBEnv(rt, params, days=days, tz=m["timezone"], sample="sequential", da_prices=da)
    return cfg, rt, da, params, env


def library(hub: str, pool: str, rt: pd.DataFrame, da: pd.DataFrame, tz: str):
    if pool == "post-RTC+B":
        return day_library(rt, da, tz)
    diag = resolve_path("data/processed/diagnostics")
    rt_pre = read_prices(processed_path(diag, hub, "PRE_RTCB_REAL_TIME_15_MIN"))
    da_pre = read_prices(processed_path(diag, hub, "PRE_RTCB_DAY_AHEAD_HOURLY"))
    return day_library(pd.concat([rt_pre, rt], ignore_index=True), pd.concat([da_pre, da], ignore_index=True), tz)


def job(args):
    hub, similarity, pool, k, window = args
    cfg, rt, da, params, env = setup(hub)
    span = cfg["walk_forward"]["windows"][window] if window != "year" else None
    days = env.days if span is None else [d for d in env.days if to_date(span[0]) <= d <= to_date(span[1])]
    policy = RegimeScenarioMPC(rt, da, params, env.obs_layout, library(hub, pool, rt, da, env.tz),
                               similarity=similarity, k=k, tz=env.tz)
    r = run_policy(env, policy, days)
    pre_share = float(np.mean([p["pre_rtcb_share"] for p in policy.picked])) if policy.picked else 0.0
    return args, [str(d) for d in days], r.daily_revenue_usd, r.n_clipped, policy.days_without_scenarios, pre_share, \
        r.efc_per_day(params.energy_mwh)


def reference(hub: str) -> dict:
    year = json.loads((REPO_ROOT / "results" / hub.lower() / "full_year.json").read_text())
    runs = {r["policy"]: dict(zip(year["scored_days"], r["daily_revenue_usd"])) for r in year["runs"]}
    return {"days": year["scored_days"], "mpc": runs["MPC on DA prices"], "rt_bound": runs["Perfect foresight (RT only)"],
            "da_rt_bound": runs["Perfect foresight (DA + RT)"], "windows": year["config"]["walk_forward"]["windows"]}


def compare(days: list[str], daily: list[float], ref: dict) -> dict:
    x = np.array(daily)
    mpc = np.array([ref["mpc"][d] for d in days])
    rtb = np.array([ref["rt_bound"][d] for d in days])
    dab = np.array([ref["da_rt_bound"][d] for d in days])
    lo, hi = bootstrap_ci(x - mpc)
    return {"days": len(days), "revenue_usd": float(x.sum()), "mpc_on_da_usd": float(mpc.sum()),
            "capture_rt_only": float(x.sum() / rtb.sum()), "capture_rt_only_ci95": bootstrap_ci(x, rtb),
            "capture_da_rt": float(x.sum() / dab.sum()), "capture_da_rt_ci95": bootstrap_ci(x, dab),
            "mpc_capture_rt_only": float(mpc.sum() / rtb.sum()), "mpc_capture_da_rt": float(mpc.sum() / dab.sum()),
            "minus_mpc_usd": float((x - mpc).sum()), "minus_mpc_ci95_usd": [lo, hi],
            "established": bool(lo > 0 or hi < 0), "share_of_days_better": float((x > mpc).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["dev", "final"], required=True)
    args = ap.parse_args()
    out_path = REPO_ROOT / "results" / "hb_west" / "regime.json"
    if args.stage == "dev":
        jobs = [("HB_WEST", s, p, k, "development") for s, p, k in GRID]
        ref = reference("HB_WEST")
        with ProcessPoolExecutor(max_workers=4) as pool:
            done = list(pool.map(job, jobs))
        rows = []
        for (hub, s, p, k, _), days, daily, clipped, none, pre_share, efc in done:
            row = {"similarity": s, "pool": p, "k": k, **compare(days, daily, ref), "clipped": clipped,
                   "days_without_scenarios": none, "pre_rtcb_share_of_scenarios": pre_share, "cycles_per_day": efc}
            rows.append(row)
            print(f"{s:8s} {p:15s} k={k:2d}: {row['revenue_usd']:10,.0f} vs MPC on DA {row['mpc_on_da_usd']:10,.0f} "
                  f"({row['minus_mpc_usd']:+,.0f})", flush=True)
        best = max(rows, key=lambda r: r["revenue_usd"])
        out_path.write_text(json.dumps(clean_nan({"development": {"window": ref["windows"]["development"], "grid": rows,
                                                                  "chosen": {k: best[k] for k in ("similarity", "pool", "k")}}}),
                                       indent=2, default=str) + "\n")
        print("chosen:", best["similarity"], best["pool"], best["k"])
        return
    state = json.loads(out_path.read_text())
    c = state["development"]["chosen"]
    with ProcessPoolExecutor(max_workers=2) as pool:
        done = list(pool.map(job, [(hub, c["similarity"], c["pool"], c["k"], "year") for hub in CONFIGS]))
    final = {}
    for (hub, *_), days, daily, clipped, none, pre_share, efc in done:
        ref = reference(hub)
        held = [d for d in days if d >= ref["windows"]["held_out"][0]]
        dev = [d for d in days if d <= ref["windows"]["development"][1]]
        by = dict(zip(days, daily))
        k = max(1, int(np.ceil(0.05 * len(daily))))
        mpc = np.array([ref["mpc"][d] for d in days])
        final[hub] = {
            "year": compare(days, daily, ref), "held_out": compare(held, [by[d] for d in held], ref),
            "development": compare(dev, [by[d] for d in dev], ref),
            "risk": risk_metrics(daily), "mpc_risk": risk_metrics(mpc),
            "stress_day_usd": by.get(STRESS_DAY), "mpc_stress_day_usd": ref["mpc"].get(STRESS_DAY),
            "clipped": clipped, "days_without_scenarios": none, "pre_rtcb_share_of_scenarios": pre_share,
            "cycles_per_day": efc, "worst_5pct_days": float(np.sort(daily)[:k].mean()),
        }
        y, h = final[hub]["year"], final[hub]["held_out"]
        print(f"{hub}: year {y['minus_mpc_usd']:+,.0f} {[round(v) for v in y['minus_mpc_ci95_usd']]}; "
              f"held-out {h['minus_mpc_usd']:+,.0f} {[round(v) for v in h['minus_mpc_ci95_usd']]}", flush=True)
    state["final"] = {"setting": c, "hubs": final}
    out_path.write_text(json.dumps(clean_nan(state), indent=2, default=str) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
