"""Write docs/regime_scenarios.md from results/hb_west/regime.json.

Tables come from the result file; the interpretation is
docs/regime_scenarios_notes.md, pasted in under "What it shows".
"""

from __future__ import annotations

import json

from rtcb_gym.config import REPO_ROOT


def pct(x: float) -> str:
    return f"{x:.1%}"


def k(x: float) -> str:
    return f"{x / 1000:+,.0f}k"


def ci(c: float, lohi: list) -> str:
    return f"{pct(c)} ({lohi[0] * 100:.0f}–{lohi[1] * 100:.0f})"


def diff(r: dict) -> str:
    lo, hi = r["minus_mpc_ci95_usd"]
    return f"{k(r['minus_mpc_usd'])} ({k(lo)} to {k(hi)}){' ✓' if r['established'] else ''}"


def main() -> None:
    s = json.loads((REPO_ROOT / "results" / "hb_west" / "regime.json").read_text())
    dev, final = s["development"], s["final"]
    notes_path = REPO_ROOT / "docs" / "regime_scenarios_notes.md"
    notes = notes_path.read_text().strip() if notes_path.exists() else "_(interpretation pending)_"
    grid = ["| Similarity | Scenario days from | k | Revenue | Minus MPC on DA prices | Share of scenarios before RTC+B | "
            "Cycles/day |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in sorted(dev["grid"], key=lambda r: -r["revenue_usd"]):
        mark = " **(chosen)**" if all(r[x] == dev["chosen"][x] for x in ("similarity", "pool", "k")) else ""
        grid.append(f"| {r['similarity']}{mark} | {r['pool']} | {r['k']} | {r['revenue_usd'] / 1000:,.0f}k | "
                    f"{k(r['minus_mpc_usd'])} | {pct(r['pre_rtcb_share_of_scenarios'])} | {r['cycles_per_day']:.2f} |")
    res = ["| Hub | Window | Days | Regime scenario MPC: of DA + RT bound | of RT-only bound | MPC on DA prices: of DA + RT "
           "/ of RT-only | Minus MPC on DA prices (95% CI) | Better on |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    risk = ["| Hub | Strategy | Worst day | Worst 5% of days, mean | Daily std | Cycles/day | 2026-01-26 |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for hub, h in final["hubs"].items():
        for w in ("held_out", "development", "year"):
            r = h[w]
            res.append(f"| {hub} | {w.replace('_', '-')} | {r['days']} | {ci(r['capture_da_rt'], r['capture_da_rt_ci95'])} | "
                       f"{ci(r['capture_rt_only'], r['capture_rt_only_ci95'])} | {pct(r['mpc_capture_da_rt'])} / "
                       f"{pct(r['mpc_capture_rt_only'])} | {diff(r)} | {pct(r['share_of_days_better'])} |")
        for name, m, sd in (("Regime scenario MPC", h["risk"], h["stress_day_usd"]),
                            ("MPC on DA prices", h["mpc_risk"], h["mpc_stress_day_usd"])):
            cyc = f"{h['cycles_per_day']:.2f}" if name.startswith("Regime") else ""
            risk.append(f"| {hub} | {name} | {m['worst_day_usd'] / 1000:,.1f}k | {m['cvar_5pct_usd'] / 1000:,.1f}k | "
                        f"{m['daily_std_usd'] / 1000:,.1f}k | {cyc} | {sd / 1000:,.1f}k |")
    c = final["setting"]
    text = [
        "# Regime-conditioned scenarios",
        "",
        "The scenario planner of [stochastic.md](stochastic.md), with one change: instead of the last 30 days, "
        "its scenarios are the spread paths of the past finished days whose day-ahead prices looked most like "
        "today's (published the afternoon before). Same setting as before: one-year walk-forward, day-ahead + "
        "real time, 15-minute intervals, 100 MW / 200 MWh, no day-ahead position; both capture definitions; ✓ "
        "marks a paired day-by-day difference whose 95% interval excludes zero. Existing data only.",
        "",
        f"Chosen on the development window ({dev['window'][0]} .. {dev['window'][1]}, HB_WEST) among 8 settings, by "
        f"revenue: **{c['similarity']}** similarity, scenario days from **{c['pool']}** history, **k = {c['k']}**. "
        "The held-out window was run once, with that setting, at both hubs.",
        "",
        "## What it shows",
        "",
        notes,
        "",
        "## Held-out result",
        "",
        *res,
        "",
        "## Risk",
        "",
        *risk,
        "",
        "## Development-window choice (HB_WEST)",
        "",
        "\"level\" compares the day-ahead mean and peak, \"profile\" the 24-hour curve (after an arcsinh transform "
        "that compresses scarcity prices). For reference, the unconditioned scenarios (last 30 days) lost about "
        "356k USD to MPC on DA prices on this window.",
        "",
        *grid,
        "",
        "Reproduce: `python scripts/run_regime.py --stage dev`, `python scripts/run_regime.py --stage final`, "
        "`python scripts/make_regime_report.py`. Data provided by [Grid Status](https://www.gridstatus.io).",
    ]
    (REPO_ROOT / "docs" / "regime_scenarios.md").write_text("\n".join(text) + "\n")
    print("wrote docs/regime_scenarios.md")


if __name__ == "__main__":
    main()
