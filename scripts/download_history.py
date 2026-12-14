"""Download the data for the forecast diagnostics (docs/diagnostics.md).

    python scripts/download_history.py [--config configs/full_year.yaml] [--years 5]

Two kinds of data, both cached under data/raw/ and written under
data/processed/diagnostics/ (git-ignored, Grid Status data):

1. Prices from before RTC+B, the ``--years`` years up to 2025-12-04, at the
   config's hub: real-time 15-minute and day-ahead hourly. They are a
   different market design and are used ONLY to train price forecasters in
   the learning-curve check, never as episode data.
2. System-wide fundamentals for the scored year, hourly: actual load, net
   load, wind and solar (ercot_standardized_hourly), and the latest
   outage-capacity report for each hour
   (ercot_hourly_resource_outage_capacity_reports, publish_time=latest).
   These are what happened, not forecasts: the "oracle" check feeds them in
   on purpose to see how much better the forecast could get.

Rows: about 44,000 a year of prices, 18,000 of fundamentals.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time

import pandas as pd

from rtcb_gym.config import load_config, resolve_path
from rtcb_gym.data.clean import DA_INTERVAL, INTERVAL, RTCB_GO_LIVE, clean_prices, operating_day_bounds_utc
from rtcb_gym.data.fetch import DA_DATASET, DEFAULT_DATASET, fetch_spp, make_client, month_chunks
from rtcb_gym.data.store import data_sha256, processed_path, write_prices

FUNDAMENTALS = {
    "ercot_standardized_hourly": dict(columns=["interval_start_utc", "load.load", "net_load", "fuel_mix.wind",
                                               "fuel_mix.solar", "load_forecast.load_forecast"]),
    "ercot_hourly_resource_outage_capacity_reports": dict(
        publish_time="latest",
        columns=["interval_start_utc", "publish_time_utc", "total_resource_mw", "total_irr_mw",
                 "total_new_equip_resource_mw"]),
}


def fetch_fundamentals(raw_dir, start: dt.date, end: dt.date, tz: str, sleep_sec: float = 2.0) -> pd.DataFrame:
    client, frames = None, {}
    for dataset, kw in FUNDAMENTALS.items():
        cache = raw_dir / "gridstatusio" / dataset / "system"
        cache.mkdir(parents=True, exist_ok=True)
        parts = []
        for c_start, c_end in month_chunks(start, end):
            path = cache / f"{c_start}_{c_end}.parquet"
            if path.exists():
                parts.append(pd.read_parquet(path))
                continue
            client = client or make_client()
            lo, _ = operating_day_bounds_utc(c_start, tz)
            _, hi = operating_day_bounds_utc(c_end, tz)
            print(f"[fetch] {dataset} {c_start} .. {c_end}", flush=True)
            raw = pd.DataFrame(client.get_dataset(dataset, start=lo.isoformat(), end=hi.isoformat(), verbose=False, **kw))
            raw.to_parquet(path, index=False)
            parts.append(raw)
            time.sleep(sleep_sec)
        df = pd.concat(parts, ignore_index=True)
        df["interval_start_utc"] = pd.to_datetime(df["interval_start_utc"], utc=True)
        frames[dataset] = df.drop_duplicates("interval_start_utc", keep="last").set_index("interval_start_utc")
    s, o = frames["ercot_standardized_hourly"], frames["ercot_hourly_resource_outage_capacity_reports"]
    out = pd.DataFrame({
        "load_mw": s["load.load"], "load_forecast_mw": s["load_forecast.load_forecast"],
        "net_load_mw": s["net_load"], "wind_mw": s["fuel_mix.wind"],
        "solar_mw": s["fuel_mix.solar"],
        "outage_mw": o["total_resource_mw"].reindex(s.index),
        "renewable_outage_mw": o["total_irr_mw"].reindex(s.index),
    }).sort_index()
    out.index = pd.DatetimeIndex(out.index).as_unit("ns")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/full_year.yaml")
    ap.add_argument("--years", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(resolve_path(args.config))
    m, d = cfg["market"], cfg["data"]
    raw_dir = resolve_path(d["raw_dir"])
    out_dir = resolve_path("data/processed/diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    first = RTCB_GO_LIVE.replace(year=RTCB_GO_LIVE.year - args.years)
    last = RTCB_GO_LIVE - dt.timedelta(days=1)
    report = {"pre_rtcb_days": [str(first), str(last)]}
    for market, dataset, interval in (("REAL_TIME_15_MIN", DEFAULT_DATASET, INTERVAL),
                                      ("DAY_AHEAD_HOURLY", DA_DATASET, DA_INTERVAL)):
        raw = fetch_spp(m["location"], first, last, raw_dir, dataset=dataset, market=market, tz=m["timezone"],
                        sleep_sec=float(d.get("sleep_sec", 2)), allow_pre_rtcb=True)
        df, rep = clean_prices(raw, m["location"], first, last, market=market, tz=m["timezone"], interval=interval,
                               allow_pre_rtcb=True)
        write_prices(df, processed_path(out_dir, m["location"], f"PRE_RTCB_{market}"))
        report[market] = {**rep.to_dict(), "sha256": data_sha256(df)}
        print(rep.summary())
    fund = fetch_fundamentals(raw_dir, to_day(m["start_date"]), to_day(m["end_date"]), m["timezone"])
    fund.to_parquet(out_dir / "ercot_fundamentals_hourly.parquet")
    report["fundamentals"] = {"hours": len(fund), "missing": fund.isna().sum().to_dict()}
    (out_dir / f"history_{m['location'].lower()}.report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report["fundamentals"], indent=1))


def to_day(x) -> dt.date:
    return dt.date.fromisoformat(str(x))


if __name__ == "__main__":
    main()
