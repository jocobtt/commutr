"""Learn the scoring weights from your own logged choices.

The log stores, per decision, each candidate's feature vector (not the code that made it), what was
recommended and what you actually did. Fitting is a conditional logit with an L2 prior toward the
default weights:

    beta_f = prior_f * exp(theta_f),   loss = -sum log P(actual) + l2 * sum theta_f^2

so with little data the weights stay at the priors, signs can never flip, and a feature that never
varies in the log is left alone. Pure Python (a handful of features, hundreds of rows at most).
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.routing.scoring import DEFAULT_BETAS, DEFAULT_TEMPERATURE, FEATURES, Decision

logger = logging.getLogger(__name__)

DEFAULT_LOG = Path("data/choice_log.jsonl")
DEFAULT_WEIGHTS = Path("data/choice_weights.json")


# --------------------------------------------------------------------------------------------
# Log
# --------------------------------------------------------------------------------------------


def log_decision(decision: Decision, path: Path | str = DEFAULT_LOG, **meta) -> str:
    """Append a decision to the log; returns its id so the actual choice can be recorded later."""
    entry = {
        "id": uuid.uuid4().hex[:12],
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "recommended": decision.chosen.mode,
        "actual": None,
        "candidates": [
            {
                "mode": s.mode,
                "feasible": s.feasible,
                "features": {k: round(v, 4) for k, v in s.features.items()},
            }
            for s in decision.ranked
        ],
        **meta,
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry["id"]


def record_actual(decision_id: str, mode: str, path: Path | str = DEFAULT_LOG) -> bool:
    """Set what was actually done for a logged decision. False if the id is not in the log."""
    p = Path(path)
    if not p.exists():
        return False
    found, out = False, []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("id") == decision_id:
            entry["actual"], found = mode, True
        out.append(json.dumps(entry))
    if found:
        p.write_text("\n".join(out) + "\n")
    return found


def load_observations(path: Path | str = DEFAULT_LOG) -> list[tuple[list[dict], int]]:
    """(feasible candidates' feature dicts, index of the one actually chosen) per usable entry."""
    p = Path(path)
    if not p.exists():
        return []
    obs = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        cands = [c for c in e.get("candidates", []) if c.get("feasible", True)]
        modes = [c["mode"] for c in cands]
        if e.get("actual") in modes and len(cands) > 1:
            obs.append(([c["features"] for c in cands], modes.index(e["actual"])))
    return obs


# --------------------------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------------------------


@dataclass
class FitReport:
    n_obs: int
    betas: dict[str, float]
    multipliers: dict[str, float]
    nll_prior: float
    nll_fit: float
    accuracy_prior: float
    accuracy_fit: float


def _terms(x: dict[str, float], betas: dict[str, float]) -> list[float]:
    return [betas[f] * x.get(f, 0.0) for f in FEATURES]


def _probs(costs: list[float], temperature: float) -> list[float]:
    lo = min(costs)
    w = [math.exp(-(c - lo) / temperature) for c in costs]
    s = sum(w)
    return [x / s for x in w]


def _evaluate(
    obs: list[tuple[list[dict], int]], betas: dict[str, float], temperature: float
) -> tuple[float, float]:
    nll, hits = 0.0, 0
    for cands, chosen in obs:
        costs = [sum(_terms(x, betas)) for x in cands]
        p = _probs(costs, temperature)
        nll -= math.log(max(p[chosen], 1e-12))
        hits += p.index(max(p)) == chosen
    return nll, hits / len(obs)


def fit_weights(
    obs: list[tuple[list[dict], int]],
    prior: dict[str, float] | None = None,
    *,
    l2: float = 5.0,
    temperature: float = DEFAULT_TEMPERATURE,
    iterations: int = 400,
) -> FitReport:
    """MAP estimate of the weights. `l2` is the prior's strength (larger = stays nearer the prior)."""
    if not obs:
        raise ValueError("no observations to fit")
    prior = {**DEFAULT_BETAS, **(prior or {})}
    theta = [0.0] * len(FEATURES)

    def betas_of(th: list[float]) -> dict[str, float]:
        return {f: prior[f] * math.exp(t) for f, t in zip(FEATURES, th, strict=True)}

    def objective_and_grad(th: list[float]) -> tuple[float, list[float]]:
        b = betas_of(th)
        nll = l2 * sum(t * t for t in th)
        grad = [2 * l2 * t for t in th]
        for cands, chosen in obs:
            terms = [_terms(x, b) for x in cands]
            p = _probs([sum(t) for t in terms], temperature)
            nll -= math.log(max(p[chosen], 1e-12))
            for k in range(len(FEATURES)):
                expected = sum(pj * tj[k] for pj, tj in zip(p, terms, strict=True))
                grad[k] += (terms[chosen][k] - expected) / temperature
        return nll, grad

    step = 0.05
    f, g = objective_and_grad(theta)
    for _ in range(iterations):
        if math.sqrt(sum(x * x for x in g)) < 1e-6:
            break
        while step > 1e-12:  # backtracking line search
            trial = [t - step * x for t, x in zip(theta, g, strict=True)]
            ft, gt = objective_and_grad(trial)
            if ft <= f:
                theta, f, g = trial, ft, gt
                step *= 1.3
                break
            step *= 0.5
        else:
            break

    fitted = betas_of(theta)
    nll_prior, acc_prior = _evaluate(obs, prior, temperature)
    nll_fit, acc_fit = _evaluate(obs, fitted, temperature)
    return FitReport(
        n_obs=len(obs),
        betas=fitted,
        multipliers={f: math.exp(t) for f, t in zip(FEATURES, theta, strict=True)},
        nll_prior=nll_prior,
        nll_fit=nll_fit,
        accuracy_prior=acc_prior,
        accuracy_fit=acc_fit,
    )


# --------------------------------------------------------------------------------------------
# Weights file
# --------------------------------------------------------------------------------------------

_cache: dict[str, tuple[float, dict[str, float]]] = {}


def save_weights(betas: dict[str, float], path: Path | str = DEFAULT_WEIGHTS) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"betas": betas, "saved": datetime.now(UTC).isoformat()}, indent=1))


def load_weights(path: Path | str = DEFAULT_WEIGHTS) -> dict[str, float] | None:
    """Fitted betas if a valid weights file exists, else None (callers use the priors)."""
    p = Path(path)
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return None
    hit = _cache.get(str(p))
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        betas = json.loads(p.read_text())["betas"]
        clean = {
            f: float(betas[f]) for f in FEATURES if f in betas and math.isfinite(float(betas[f]))
        }
        # A weight whose sign differs from the prior would invert a tradeoff; refuse the file.
        if any(clean[f] * DEFAULT_BETAS[f] < 0 for f in clean):
            logger.warning("Ignoring %s: a weight has the wrong sign", p)
            return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning("Ignoring unreadable weights file %s: %s", p, e)
        return None
    _cache[str(p)] = (mtime, clean)
    return clean
