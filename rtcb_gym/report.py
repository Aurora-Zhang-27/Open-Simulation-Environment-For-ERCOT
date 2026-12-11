"""Tables and the one-page report for the one-year walk-forward results."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

HEADLINE = ("DA schedule + forecast MPC", "Forecast + MPC (learned forecast)", "MPC on DA prices",
            "DA schedule, delivered", "Forecast + MPC (persistence)")
README_START, README_END = "<!-- FULL_YEAR_START -->", "<!-- FULL_YEAR_END -->"


def _k(x: float) -> str:
    return f"{x / 1000:,.0f}k" if abs(x) >= 1000 else f"{x:,.0f}"


def _pct(x: float) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1%}"


def _capture(r: dict[str, Any]) -> str:
    lo, hi = r["capture_ci95"]
    if r["policy"] == r["bound"] or lo is None:
        return _pct(r["capture_rate"])
    return f"{_pct(r['capture_rate'])} ({lo * 100:.0f}–{hi * 100:.0f})"


def strategy_table(rows: list[dict[str, Any]]) -> str:
    """The one table: revenue, capture rate with its interval, risk, wear."""
    lines = [
        "| Strategy | Revenue (USD) | Capture rate (95% CI) | Worst day | Worst 5% of days, mean | "
        "Daily std | Losing days | Battery wear | Cycles/day |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['policy']} | {_k(r['revenue_usd'])} | {_capture(r)} | {_k(r['worst_day_usd'])} | "
            f"{_k(r['cvar_5pct_usd'])} | {_k(r['daily_std_usd'])} | {r['losing_days_share']:.0%} | "
            f"{_k(r['degradation_cost_usd'])} | {r['efc_per_day']:.2f} |")
    return "\n".join(lines)


def month_table(rows: list[dict[str, Any]], policies: tuple[str, ...] = HEADLINE) -> str:
    """Capture rate by month for the main strategies, and the bound's revenue."""
    by = {r["policy"]: r["by_month_usd"] for r in rows}
    bound = rows[0]["by_month_usd"]
    months = list(bound)
    lines = ["| Month | Perfect foresight (USD) | " + " | ".join(policies) + " |",
             "|---|---:|" + "---:|" * len(policies)]
    for mo in months:
        cells = [_pct(by[p][mo] / bound[mo]) if bound[mo] > 0 else "" for p in policies]
        lines.append(f"| {mo} | {_k(bound[mo])} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def accuracy_table(mae: dict[str, dict[str, float]]) -> str:
    names = {"learned": "Learned forecast", "persistence": "Persistence (same interval yesterday)",
             "day_ahead": "Day-ahead price"}
    bands = list(next(iter(mae.values())))
    lines = ["| Forecast | " + " | ".join(f"{b} ahead" for b in bands) + " |", "|---|" + "---:|" * len(bands)]
    for key, label in names.items():
        lines.append(f"| {label} | " + " | ".join(f"{mae[key][b]:.1f}" for b in bands) + " |")
    return "\n".join(lines)


def hub_table(results: dict[str, dict[str, Any]], policies: tuple[str, ...] = HEADLINE) -> str:
    hubs = list(results)
    lines = ["| Strategy | " + " | ".join(hubs) + " |", "|---|" + "---:|" * len(hubs)]
    for p in (results[hubs[0]]["rows"][0]["policy"],) + policies:
        cells = []
        for h in hubs:
            r = next(x for x in results[h]["rows"] if x["policy"] == p)
            cells.append(f"{_k(r['revenue_usd'])}, {_capture(r)}")
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())
