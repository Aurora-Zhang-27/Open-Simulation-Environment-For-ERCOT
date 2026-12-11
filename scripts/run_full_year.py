"""Score every strategy walk-forward over the year after the RTC+B go-live.

    python scripts/run_full_year.py [--config configs/full_year.yaml]

Needs the data of the config (python scripts/download_data.py --config ...).
Writes results/<hub>/full_year.json and .md; scripts/make_report.py turns
them into docs/report.md and the README summary.
"""

from __future__ import annotations

import argparse
import json

from rtcb_gym.battery import BatteryParams
from rtcb_gym.config import REPO_ROOT, load_config, resolve_path
from rtcb_gym.data.clean import to_date
from rtcb_gym.data.store import data_sha256, processed_path, read_prices
from rtcb_gym.evaluation import clean_nan
from rtcb_gym.report import strategy_table
from rtcb_gym.walk_forward import run


def cooptimized(cfg, rt, da, hashes, params) -> None:
    from rtcb_gym.cooptimize import run_cooptimized
    from rtcb_gym.data import sced
    from rtcb_gym.data.clean import operating_day_bounds_utc
    from rtcb_gym.report import cooptimized_table, frontier_table

    m = cfg["market"]
    raw = resolve_path(cfg["data"]["raw_dir"])
    lo, _ = operating_day_bounds_utc(m["start_date"], m["timezone"])
    _, hi = operating_day_bounds_utc(m["end_date"], m["timezone"])
    ecrs = sced.ecrs_fifteen_minute(sced.read_sced_cache(raw, sced.SCED_MCPC_DATASET, "ECRS"), lo, hi)
    da_ecrs = sced.day_ahead_ecrs_prices(sced.read_sced_cache(raw, sced.DA_AS_DATASET, "DAM"))
    print(f"ECRS: {int(ecrs.notna().sum()):,} of {len(ecrs):,} 15-minute intervals priced; {len(da_ecrs):,} day-ahead hours")
    out = run_cooptimized(rt, da, ecrs, da_ecrs, params, to_date(m["start_date"]), to_date(m["end_date"]),
                          cfg["walk_forward"], cfg["cooptimized"], tz=m["timezone"],
                          da_decision_time=str(cfg["day_ahead"].get("decision_time", "10:00")))
    payload = {"hub": m["location"], "config": cfg, "battery": params.to_dict(), "data_sha256": hashes, **out}
    out_dir = REPO_ROOT / "results" / m["location"].lower()
    (out_dir / "full_year_cooptimized.json").write_text(json.dumps(clean_nan(payload), indent=2, default=str) + "\n")
    days = out["scored_days"]
    (out_dir / "full_year_cooptimized.md").write_text("\n".join([
        f"# RTCB-Gym, one year with ECRS: {m['location']}",
        "",
        f"Operating days {days[0]} .. {days[-1]} ({len(days)} scored). Day-ahead + real time for energy and ECRS, "
        f"15-minute intervals, ECRS rule {out['rule_id']} (discharge side, no deployment).",
        "",
        cooptimized_table(out["rows"]),
        "",
        "Day-ahead positions alone and with co-optimized real-time dispatch:",
        "",
        frontier_table(out["frontier"]),
        "",
        "Data provided by [Grid Status](https://www.gridstatus.io).",
    ]) + "\n")
    print(f"wrote {out_dir / 'full_year_cooptimized.json'} and .md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/full_year.yaml")
    ap.add_argument("--cooptimized", action="store_true",
                    help="energy + ECRS co-optimisation and risk-constrained bidding (needs the ECRS cache)")
    args = ap.parse_args()
    cfg = load_config(resolve_path(args.config))
    m, d, da_cfg = cfg["market"], cfg["data"], cfg["day_ahead"]
    processed = resolve_path(d["processed_dir"])
    rt = read_prices(processed_path(processed, m["location"], m["market"]))
    da = read_prices(processed_path(processed, m["location"], da_cfg["market"]))
    hashes = {"real-time prices": data_sha256(rt), "day-ahead prices": data_sha256(da)}
    for name, digest in hashes.items():
        print(f"{name} sha256: {digest}")
    params = BatteryParams.from_dict(cfg["battery"])
    if args.cooptimized:
        return cooptimized(cfg, rt, da, hashes, params)
    out = run(rt, da, params, to_date(m["start_date"]), to_date(m["end_date"]), cfg["walk_forward"], tz=m["timezone"],
              da_decision_time=str(da_cfg.get("decision_time", "10:00")),
              da_history_days=int(da_cfg.get("history_days", 7)))
    payload = {"hub": m["location"], "config": cfg, "battery": params.to_dict(), "data_sha256": hashes, **out}
    out_dir = REPO_ROOT / "results" / m["location"].lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "full_year.json").write_text(json.dumps(clean_nan(payload), indent=2, default=str) + "\n")
    days = out["scored_days"]
    md = "\n".join([
        f"# RTCB-Gym, one year walk-forward: {m['location']}",
        "",
        f"Operating days {days[0]} .. {days[-1]} ({len(days)} scored). Day-ahead + real time, 15-minute intervals. "
        f"Battery {params.power_mw:g} MW / {params.energy_mwh:g} MWh, {params.rte:.0%} round-trip efficiency, "
        f"${params.degradation_cost_usd_per_mwh:g}/MWh wear cost, every day starts empty. Every strategy uses only "
        "what was known before each day; nothing is tuned on the scored days.",
        "",
        "SHA-256 of the cleaned data:",
        "",
        *[f"- {k}: `{v}`" for k, v in hashes.items()],
        "",
        strategy_table(out["rows"]),
        "",
        "Data provided by [Grid Status](https://www.gridstatus.io).",
    ])
    (out_dir / "full_year.md").write_text(md + "\n")
    print(f"wrote {out_dir / 'full_year.json'} and .md")


if __name__ == "__main__":
    main()
