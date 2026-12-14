"""Write docs/diagnostics.md from results/<hub>/diagnostics.json.

Tables come from the result file; the interpretation is
docs/diagnostics_notes.md, pasted in under "What it shows".
"""

from __future__ import annotations

import json

from rtcb_gym.config import REPO_ROOT

HUB = "hb_west"


def pct(x: float) -> str:
    return f"{x:.1%}"


def k(x: float) -> str:
    return f"{x / 1000:+,.0f}k" if abs(x) >= 1000 else f"{x:+,.0f}"


def ci(r: dict) -> str:
    lo, hi = r["capture_rt_only_ci95"]
    return f"{pct(r['capture_rt_only'])} ({lo * 100:.0f}–{hi * 100:.0f})"


def vs(r: dict, key: str, window: str) -> str:
    v = r.get(key, {}).get(window)
    if not v or v["difference_usd"] == 0 and v["ci95_usd"] == [0.0, 0.0]:
        return "—"
    lo, hi = v["ci95_usd"]
    mark = " ✓" if v["established"] else ""
    return f"{k(v['difference_usd'])} ({k(lo)} to {k(hi)}){mark}"


def main() -> None:
    d = json.loads((REPO_ROOT / "results" / HUB / "diagnostics.json").read_text())
    R = d["results"]
    notes_path = REPO_ROOT / "docs" / "diagnostics_notes.md"
    notes = notes_path.read_text().strip() if notes_path.exists() else "_(interpretation pending)_"

    def row(name: str, label: str | None = None) -> str:
        r = R[name]
        return (f"| {label or name} | {r['revenue_usd'] / 1000:,.0f}k | {pct(r['capture_da_rt'])} | {ci(r)} | "
                f"{vs(r, 'vs_MPC_on_DA_prices', 'held_out')} | "
                f"{'' if r['forecast_errors'] is None else format(r['forecast_errors']['mae_usd_per_mwh'], '.1f')} |")

    head = ("| Forecast behind the rolling optimisation | Revenue | Capture, of DA + RT bound | Capture, of RT-only bound "
            "(95% CI) | Minus MPC on DA prices, held-out days (95% CI) | Forecast MAE (USD/MWh) |\n"
            "|---|---:|---:|---:|---:|---:|")
    base = ["MPC on DA prices", "DA-anchored (post-RTC+B history)"]
    oracle = ["oracle fundamentals (Huber)", "oracle fundamentals (least squares)"]
    windows = ["DA-anchored, 1 year", "DA-anchored, 2 years", "DA-anchored, 3 years", "DA-anchored, 5 years"]
    loss_names = ["MPC on DA prices", "DA-anchored (post-RTC+B history)", "oracle fundamentals (least squares)"]
    loss = ["| Strategy | Gap to perfect foresight | In top 5% price intervals | In top 1% | In "
            f"{R[loss_names[0]]['loss']['peak_hours_local']} local | On the worst 10% of days |",
            "|---|---:|---:|---:|---:|---:|"]
    for n in loss_names:
        L = R[n]["loss"]
        loss.append(f"| {n} | {L['gap_usd'] / 1e6:,.2f}M | {pct(L['share_top5pct_price_intervals'])} | "
                    f"{pct(L['share_top1pct_price_intervals'])} | {pct(L['share_peak_hours'])} | "
                    f"{pct(L['share_top10pct_days'])} |")
    err_rows = ["| Forecast | MAE, all | MAE, top 5% prices | MAE, other intervals | Share of error in top 5% | "
                "Mean error in top 5% | Day-ahead price MAE |", "|---|---:|---:|---:|---:|---:|---:|"]
    for n in ["DA-anchored (post-RTC+B history)", *oracle, *windows]:
        e = R[n]["forecast_errors"]
        err_rows.append(f"| {n} | {e['mae_usd_per_mwh']:.1f} | {e['mae_top5pct_price']:.1f} | {e['mae_rest']:.1f} | "
                        f"{pct(e['share_abs_error_top5pct_price'])} | {e['bias_top5pct_price']:+.1f} | "
                        f"{e['mae_da_price']:.1f} |")
    day = ["| Hour | DA price | RT price | Perfect foresight MW | MPC on DA MW | DA-anchored MW | Oracle (LS) MW | "
           "Perfect foresight USD | MPC on DA USD | DA-anchored USD | Oracle (LS) USD |", "|---:|" + "---:|" * 10]
    for h in d["stress_day_by_hour"]:
        day.append(f"| {h['hour']:02d} | {h['da_price']:,.0f} | {h['rt_price']:,.0f} | {h['perfect_foresight_mw']:+.0f} | "
                   f"{h['MPC on DA prices_mw']:+.0f} | {h['DA-anchored (post-RTC+B history)_mw']:+.0f} | "
                   f"{h['oracle fundamentals (least squares)_mw']:+.0f} | {h['perfect_foresight_usd']:,.0f} | "
                   f"{h['MPC on DA prices_usd']:,.0f} | {h['DA-anchored (post-RTC+B history)_usd']:,.0f} | "
                   f"{h['oracle fundamentals (least squares)_usd']:,.0f} |")
    hist = d["history_report"]
    text = "\n".join([
        "# Forecast diagnostics: data or model?",
        "",
        f"{d['hub']}, the {d['scored_days']} scored days of the one-year walk-forward (2025-12-19 .. 2026-11-30), "
        f"{d['held_out_days']} of them in the held-out window (2026-03-19 ..). Day-ahead + real time, 15-minute "
        "intervals, 100 MW / 200 MWh, no day-ahead position: every strategy is rolling optimisation in real time, "
        "so the natural benchmark is perfect foresight in real time only. Both capture definitions are shown. "
        "✓ marks a paired day-by-day difference whose 95% interval excludes zero.",
        "",
        "## What it shows",
        "",
        notes,
        "",
        "## 1. Feeding in the answers (oracle fundamentals)",
        "",
        "The DA-anchored forecast, plus the *realized* net load, load minus ERCOT's load forecast, outage capacity "
        "and a tight-supply hinge for the target interval. These are not known in advance: this is an upper bound "
        "on what better fundamentals forecasts could add, not a strategy.",
        "",
        head, *[row(n) for n in base + oracle],
        "",
        "## 2. Learning curve",
        "",
        "The same DA-anchored forecaster, trained on the last 1, 2, 3 or 5 years before each weekly refit. Only one "
        "year after RTC+B exists, so longer windows reach into the previous market design "
        f"(pre-RTC+B prices {hist['pre_rtcb_days'][0]} .. {hist['pre_rtcb_days'][1]}, used for training only).",
        "",
        head, row("DA-anchored (post-RTC+B history)", "post-RTC+B history only (expanding)"),
        *[row(n, n.replace("DA-anchored, ", "last ")) for n in windows],
        "",
        "## 3. Where the loss is",
        "",
        "The gap is perfect foresight (real time only) minus the strategy, per interval, summed. Shares can exceed "
        "100% elsewhere when a strategy beats perfect foresight's interval revenue in some intervals (it never does "
        "over a day).",
        "",
        *loss,
        "",
        "Forecast error, for forecasts made on the hour for the rest of the day:",
        "",
        *err_rows,
        "",
        f"### {d['stress_day']}, hour by hour",
        "",
        "Hour-average prices (USD/MWh) and power (MW, + discharge), and revenue per hour (USD).",
        "",
        *day,
        "",
        f"Consistency check: the DA-anchored run reproduces the published one-year revenue "
        f"({d['consistency']['published_da_anchored_usd']:,.0f} USD; rerun {d['consistency']['rerun_usd']:,.0f}).",
        "",
        "Reproduce: `python scripts/download_history.py`, `python scripts/run_diagnostics.py`, "
        "`python scripts/make_diagnostics_report.py`. Data provided by [Grid Status](https://www.gridstatus.io).",
    ])
    (REPO_ROOT / "docs" / "diagnostics.md").write_text(text + "\n")
    print("wrote docs/diagnostics.md")


if __name__ == "__main__":
    main()
