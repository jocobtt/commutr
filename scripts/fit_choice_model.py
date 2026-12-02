"""Fit the route-scoring weights from your logged choices.

    uv run python scripts/fit_choice_model.py             # report only
    uv run python scripts/fit_choice_model.py --save      # write data/choice_weights.json

Reads data/choice_log.jsonl (recommendations, plus what you actually did, recorded through
POST /api/v1/decisions/{id}/actual). Refuses to fit on fewer than --min-obs usable decisions,
and shrinks toward the default weights (--l2 larger = stays closer).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.routing.choice_model import fit_weights, load_observations, save_weights
from src.routing.scoring import DEFAULT_BETAS, FEATURES


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", default=settings.choice_log_path)
    ap.add_argument("--weights", default=settings.choice_weights_path)
    ap.add_argument("--min-obs", type=int, default=30)
    ap.add_argument("--l2", type=float, default=5.0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    obs = load_observations(args.log)
    print(f"{len(obs)} usable decisions in {args.log}")
    if len(obs) < args.min_obs:
        print(
            f"Need at least {args.min_obs} (record what you did with POST /decisions/<id>/actual)."
        )
        return 1

    r = fit_weights(obs, l2=args.l2)
    print(f"\n{'feature':<15}{'prior':>9}{'fitted':>9}{'x prior':>9}")
    for f in FEATURES:
        print(f"{f:<15}{DEFAULT_BETAS[f]:>9.2f}{r.betas[f]:>9.2f}{r.multipliers[f]:>9.2f}")
    print(f"\nnegative log-likelihood: prior {r.nll_prior:.1f} -> fitted {r.nll_fit:.1f}")
    print(
        f"top-1 agreement with your choices: prior {r.accuracy_prior:.0%} -> fitted {r.accuracy_fit:.0%}"
    )
    if args.save:
        save_weights(r.betas, args.weights)
        print(f"saved {args.weights}")
    else:
        print("(not saved; pass --save)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
