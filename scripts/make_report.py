"""Write docs/report.md and the README summary from results/<hub>/full_year.json.

    python scripts/make_report.py

Every number comes from the result files. The interpretation lives in
docs/report_notes.md, which is pasted in under "What it shows".
"""

from __future__ import annotations

from rtcb_gym.config import REPO_ROOT
from rtcb_gym.report import README_END, README_START, accuracy_table, hub_table, load, month_table, strategy_table

MAIN_HUB = "hb_west"


def main() -> None:
    results = {p.parent.name.upper(): load(p) for p in sorted((REPO_ROOT / "results").glob("*/full_year.json"))}
    results = dict(sorted(results.items(), key=lambda kv: kv[0] != MAIN_HUB.upper()))
    main_hub = next(iter(results))
    r = results[main_hub]
    b, days = r["battery"], r["scored_days"]
    notes_path = REPO_ROOT / "docs" / "report_notes.md"
    notes = notes_path.read_text().strip() if notes_path.exists() else ""
    setup = (
        f"{main_hub}, {days[0]} to {days[-1]}: {len(days)} days, every day after a two-week warm-up "
        f"following the RTC+B go-live (2025-12-05). A {b['power_mw']:g} MW / {b['energy_mwh']:g} MWh battery "
        f"({b['rte']:.0%} round-trip, ${b['degradation_cost_usd_per_mwh']:g}/MWh wear) bids hourly in the day-ahead "
        "market and dispatches every 15 minutes in real time. Walk-forward: each strategy uses only what was "
        "public before the day it trades, and anything it fits is refitted on that history; no parameter is "
        "tuned on the scored days."
    )
    report = "\n".join([
        "# One year of battery strategies in post-RTC+B ERCOT",
        "",
        setup,
        "",
        "## Strategies against perfect foresight",
        "",
        "Capture rate = revenue / perfect foresight (day-ahead + real time) on the same days, an exact upper "
        "bound; the interval is a 95% block bootstrap over days. Risk columns are in USD per day. Battery wear "
        "is already netted out of revenue.",
        "",
        strategy_table(r["rows"]),
        "",
        "## What it shows",
        "",
        notes or "_(interpretation pending)_",
        "",
        "## By month",
        "",
        "Capture rate of the main strategies, month by month.",
        "",
        month_table(r["rows"]),
        "",
        "## Forecast accuracy",
        "",
        "Mean absolute error (USD/MWh) of forecasts made on the hour for later intervals of the same day, "
        "over the scored days.",
        "",
        accuracy_table(r["forecast_mae_usd_per_mwh"]),
        "",
        *([
            "## Second hub",
            "",
            "Revenue and capture rate (95% interval), same setup.",
            "",
            hub_table(results),
            "",
        ] if len(results) > 1 else []),
        "## Limits",
        "",
        "- Historical replay at a trading hub: the battery is a price-taker and is paid the hub price, not its "
        "own node's.",
        "- Energy only in this report (no ancillary services), and wear as a flat cost per MWh.",
        "- One year is one year: the interval reflects which days happened, not a different weather year.",
        "",
        "Reproduce: `python scripts/download_data.py --config configs/full_year.yaml`, "
        "`python scripts/run_full_year.py`, `python scripts/make_report.py` (and the same with "
        "`configs/full_year_hb_houston.yaml`). Data provided by [Grid Status](https://www.gridstatus.io).",
    ])
    (REPO_ROOT / "docs" / "report.md").write_text(report + "\n")

    readme_path = REPO_ROOT / "README.md"
    readme = readme_path.read_text()
    block = "\n".join([
        README_START,
        "## Results: one year",
        "",
        setup + " [One-page report](docs/report.md).",
        "",
        strategy_table(r["rows"]),
        "",
        "Capture rate against perfect foresight (day-ahead + real time), with a 95% interval over days. Risk "
        "columns in USD per day; battery wear is already netted out of revenue.",
        "",
        README_END,
    ])
    if README_START in readme:
        a, z = readme.index(README_START), readme.index(README_END) + len(README_END)
        readme = readme[:a] + block + readme[z:]
    else:
        readme = readme.replace("## Results\n", block + "\n\n## Results\n", 1)
    readme_path.write_text(readme)
    print("wrote docs/report.md and the README summary")


if __name__ == "__main__":
    main()
