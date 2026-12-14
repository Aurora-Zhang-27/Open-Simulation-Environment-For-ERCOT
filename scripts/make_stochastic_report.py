"""Write docs/stochastic.md from results/<hub>/stochastic.json.

Tables come from the result files; the interpretation is
docs/stochastic_notes.md, pasted in under "What it shows".
"""

from __future__ import annotations

import json

from rtcb_gym.config import REPO_ROOT

ORDER = ["MPC on DA prices", "Scenario MPC (DA-centred)", "Scenario MPC (DA-anchored forecast)"]


def pct(x: float) -> str:
    return f"{x:.1%}"


def k(x: float) -> str:
    return f"{x / 1000:+,.0f}k" if abs(x) >= 1000 else f"{x:+,.0f}"


def ci(c: float, lohi: list) -> str:
    return f"{pct(c)} ({lohi[0] * 100:.0f}–{hi(lohi):.0f})"


def hi(lohi: list) -> float:
    return lohi[1] * 100


def vs(r: dict, window: str) -> str:
    v = r.get("vs_MPC_on_DA_prices", {}).get(window)
    if not v or (v["difference_usd"] == 0 and v["ci95_usd"] == [0.0, 0.0]):
        return "—"
    lo, h = v["ci95_usd"]
    return f"{k(v['difference_usd'])} ({k(lo)} to {k(h)}){' ✓' if v['established'] else ''}"


def table(d: dict) -> list[str]:
    R = d["results"]
    lines = ["| Strategy | Revenue | Capture, of DA + RT bound | Capture, of RT-only bound (95% CI) | "
             "Held-out: of RT-only bound | Minus MPC on DA, held-out (95% CI) | Worst day | Worst 5% of days, mean | "
             "Cycles/day | 2026-01-26 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in ORDER:
        r = R[n]
        lines.append(
            f"| {n} | {r['revenue_usd'] / 1000:,.0f}k | {pct(r['capture_da_rt'])} | "
            f"{ci(r['capture_rt_only'], r['capture_rt_only_ci95'])} | "
            f"{ci(r['held_out']['capture_rt_only'], r['held_out']['capture_rt_only_ci95'])} | {vs(r, 'held_out')} | "
            f"{r['worst_day_usd'] / 1000:,.1f}k | {r['cvar_5pct_usd'] / 1000:,.1f}k | {r['cycles_per_day']:.2f} | "
            f"{r['stress_day_usd'] / 1000:,.1f}k |")
    return lines


def main() -> None:
    files = sorted((REPO_ROOT / "results").glob("*/stochastic.json"), key=lambda p: p.parent.name != "hb_west")
    data = [json.loads(p.read_text()) for p in files]
    w = data[0]
    notes_path = REPO_ROOT / "docs" / "stochastic_notes.md"
    notes = notes_path.read_text().strip() if notes_path.exists() else "_(interpretation pending)_"
    loss = ["| Strategy | Gap to perfect foresight | In top 5% price intervals | In top 1% | On the worst 10% of days |",
            "|---|---:|---:|---:|---:|"]
    for n in ORDER:
        L = w["results"][n]["loss"]
        loss.append(f"| {n} | {L['gap_usd'] / 1e6:,.2f}M | {pct(L['share_top5pct_price_intervals'])} | "
                    f"{pct(L['share_top1pct_price_intervals'])} | {pct(L['share_top10pct_days'])} |")
    day = ["| Hour | DA price | RT price | Perfect foresight MW | MPC on DA MW | Scenario (DA) MW | Scenario (anchored) MW |",
           "|---:|---:|---:|---:|---:|---:|---:|"]
    for h in w["stress_day_by_hour"]:
        day.append(f"| {h['hour']:02d} | {h['da_price']:,.0f} | {h['rt_price']:,.0f} | {h['perfect_foresight_mw']:+.0f} | "
                   f"{h['MPC on DA prices_mw']:+.0f} | {h['Scenario MPC (DA-centred)_mw']:+.0f} | "
                   f"{h['Scenario MPC (DA-anchored forecast)_mw']:+.0f} |")
    text = [
        "# Scenario-based rolling optimisation",
        "",
        f"The {w['scored_days']} scored days of the one-year walk-forward (2025-12-19 .. 2026-11-30), "
        f"{w['held_out_days']} of them in the held-out window (2026-03-19 ..), in the setting of "
        "[the diagnostics](diagnostics.md): day-ahead + real time, 15-minute intervals, 100 MW / 200 MWh, no "
        "day-ahead position. Both capture definitions are shown; ✓ marks a paired day-by-day difference whose 95% "
        "interval excludes zero. Existing data only.",
        "",
        "The scenario planner (`rtcb_gym/stochastic.py`) optimises expected revenue over about 30 price paths: "
        "the day's day-ahead prices (or the DA-anchored forecast) plus the real-time spread paths of the last 30 "
        "finished days at the same clock times. The next hour is one decision for all paths, later hours adapt "
        "path by path, so energy kept for a possible spike has value. Both variants were fixed before the run.",
        "",
        "## What it shows",
        "",
        notes,
        "",
        *sum(([f"## {d['hub']}", "", *table(d), ""] for d in data), []),
        "Consistency: the deterministic MPC on DA prices reproduces the published one-year revenue at every hub "
        + "(" + "; ".join(f"{d['hub']} {d['consistency']['rerun_usd']:,.0f} USD" for d in data) + ").",
        "",
        f"## Where the remaining loss is ({w['hub']})",
        "",
        *loss,
        "",
        f"## {w['stress_day']}, hour by hour ({w['hub']})",
        "",
        "Hour-average prices (USD/MWh) and power (MW, + discharge).",
        "",
        *day,
        "",
        "Reproduce: `python scripts/run_stochastic.py`, `python scripts/make_stochastic_report.py` (needs the "
        "full-year data, `configs/full_year*.yaml`). Data provided by [Grid Status](https://www.gridstatus.io).",
    ]
    (REPO_ROOT / "docs" / "stochastic.md").write_text("\n".join(text) + "\n")
    print("wrote docs/stochastic.md")


if __name__ == "__main__":
    main()
