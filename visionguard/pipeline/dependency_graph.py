"""
Claims entail other claims: "a man is riding a horse" can only be true if there is a man
and a horse. So P(child) may not exceed P(parent), and a missing horse takes down
everything said about it.
"""

from typing import Dict, List

from visionguard.pipeline.uncertainty_engine import decide
from visionguard.schemas import ClaimResult, Polarity


def propagate(results: List[ClaimResult]) -> None:
    """Cap each claim by its weakest premise, in place. Parents always precede their children."""
    seen: Dict[str, ClaimResult] = {}
    for result in results:
        seen[result.claim.claim_id] = result
        parents = [seen[d] for d in result.claim.dependencies if d in seen and seen[d].probability is not None]
        # "The dog is not brown" is about a dog, but denying a relation does not need its target to exist.
        if result.probability is None or not parents or result.claim.polarity == Polarity.NEGATIVE:
            continue
        weakest = min(parents, key=lambda r: r.probability)
        if weakest.probability < result.probability:
            result.explanation = f"Limited by \"{weakest.claim.text}\" (P = {weakest.probability:.2f}). {result.explanation}"
            result.probability = weakest.probability
            result.verdict = decide(result.probability)
