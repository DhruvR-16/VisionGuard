"""
Combine the verifiers' evidence into P(claim is true).

Each verifier contributes its net belief (support minus contradiction, in [-1, 1]).
A logistic regression per claim type turns those into a probability. Its weights are
fitted on the dev split only (`python run.py calibrate`) and stored in calibration.json,
so they are measured rather than chosen, and every verdict can be recomputed by hand.
"""

import json
from functools import lru_cache
from math import exp
from typing import Dict, List, Tuple

from visionguard import config
from visionguard.schemas import AtomicClaim, ClaimType, Evidence, Fusion, Polarity

MODES = ("calibrated", "uniform", "single")
DIRECTIONS = {"left of", "right of", "above", "below"}
UNCALIBRATED_SLOPE = 3.0    # used by the two baseline modes, which have nothing fitted


@lru_cache(maxsize=1)
def load_calibration() -> Dict:
    return json.loads(config.CALIBRATION_FILE.read_text())


def _parameters(mode: str, claim: AtomicClaim, sources: List[str]) -> Dict:
    if mode == "uniform":
        return {"bias": 0.0, "weights": {s: UNCALIBRATED_SLOPE / len(sources) for s in sources}}
    if mode == "single":        # the specialist alone
        return {"bias": 0.0, "weights": {s: UNCALIBRATED_SLOPE if i == 0 else 0.0 for i, s in enumerate(sources)}}
    calibration = load_calibration()
    fitted = calibration["types"].get(claim.type.value)
    # The dev split's spatial claims are all about direction, which says nothing about how far to trust "on" or "in".
    covered = claim.type != ClaimType.SPATIAL_RELATION or claim.predicate in DIRECTIONS
    if fitted and covered:
        return fitted
    pooled = calibration["pooled"]      # what the dev split does not cover
    return {"bias": pooled["bias"], "weights": {s: pooled["vqa" if s == "vqa" else "specialist"] for s in sources}}


def fuse(claim: AtomicClaim, evidence: List[Evidence], mode: str = "calibrated") -> Tuple[float, Fusion]:
    if mode not in MODES:
        raise ValueError(f"Unknown fusion mode '{mode}'; choose from {', '.join(MODES)}")
    inputs = {e.source: round(e.net, 4) for e in evidence}
    if not any(e.support or e.contradiction for e in evidence):     # everyone abstained
        return 0.5, Fusion(mode=mode, inputs=inputs, formula="no evidence, so P = 0.5")
    params = _parameters(mode, claim, list(inputs))
    weights = {s: params["weights"][s] for s in inputs}
    p = 1 / (1 + exp(-(params["bias"] + sum(weights[s] * x for s, x in inputs.items()))))
    terms = " ".join(f"{weights[s]:+.2f}*{x:+.2f}" for s, x in inputs.items())
    formula = f"sigmoid({params['bias']:+.2f} {terms}) = {p:.3f}"
    if claim.polarity == Polarity.NEGATIVE:     # verifiers judged the positive form
        p = 1 - p
        formula = f"1 - {formula}, so P = {p:.3f}"
    return p, Fusion(mode=mode, bias=params["bias"], weights=weights, inputs=inputs, formula=formula)
