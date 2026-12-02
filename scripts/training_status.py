"""Show what the decision model takes from your training data today.

    uv run python scripts/training_status.py
    uv run python scripts/training_status.py --export ~/Downloads/export_123/activities.csv

Reads your Strava bulk export (activities.csv) and the optional plan (data/training_plan.yaml).
Nothing is sent anywhere. Use it to check that your file parsed the way you expect.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.services.training import (
    load_activities,
    load_plan,
    planned_session,
    training_context,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--export", default=settings.strava_export_path)
    ap.add_argument("--plan", default=settings.training_plan_path)
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (default today)")
    args = ap.parse_args()

    today = date.fromisoformat(args.date) if args.date else date.today()
    acts = load_activities(args.export)
    plan = load_plan(args.plan)
    print(f"{len(acts)} activities from {args.export}")
    if acts:
        kinds: dict[str, int] = {}
        for a in acts:
            kinds[a.kind] = kinds.get(a.kind, 0) + 1
        print(
            "  types:",
            ", ".join(f"{k} {n}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1])),
        )
        print(f"  range: {acts[0].when.date()} to {acts[-1].when.date()}")
    print(f"plan: {args.plan} ({'found' if plan else 'none'})")
    print(
        f"  today {today}: {planned_session(plan, today) or '-'}; tomorrow: {planned_session(plan, today + timedelta(days=1)) or '-'}"
    )

    ctx = training_context(today, acts, plan)
    print("\nWhat the model uses today:")
    print(f"  bike pace:  {ctx.bike_speed_mph or 'n/a'} mph ({ctx.rides_used} rides considered)")
    print(
        f"  load ratio: {'n/a' if ctx.acwr is None else f'{ctx.acwr:.2f}'} (7-day vs 28-day weekly)"
    )
    print(f"  riding bonus: {ctx.bike_bonus_minutes:+.0f} min-equivalents")
    for r in ctx.reasons:
        print(f"    - {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
