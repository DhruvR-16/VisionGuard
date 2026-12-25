"""
Geometry on detected boxes, for spatial relations, size comparisons and the contact
that any interaction requires. Coordinates are normalised with y pointing down.
"""

from math import exp, sqrt
from typing import List, Optional

from visionguard.pipeline.image_context import ImageContext
from visionguard.schemas import AtomicClaim, Evidence
from visionguard.verifiers.object_verifier import PRESENT

SOURCE = "geometry"


def _sigmoid(x: float) -> float:
    return 1 / (1 + exp(-max(-50.0, min(50.0, x))))


def _area(b: List[float]) -> float:
    return max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))


def _gap(a: List[float], b: List[float]) -> float:
    """Distance between box edges relative to object size; 0 if they touch or overlap."""
    dx, dy = max(0.0, a[0] - b[2], b[0] - a[2]), max(0.0, a[1] - b[3], b[1] - a[3])
    return sqrt(dx * dx + dy * dy) / sqrt((_area(a) + _area(b)) / 2)


def relation_probability(relation: str, a: List[float], b: List[float]) -> Optional[float]:
    """P(a is `relation` b) from two boxes, or None if boxes cannot tell."""
    dx = ((a[0] + a[2]) - (b[0] + b[2])) / 2
    dy = ((a[1] + a[3]) - (b[1] + b[3])) / 2
    mean_w = (a[2] - a[0] + b[2] - b[0]) / 2
    mean_h = (a[3] - a[1] + b[3] - b[1]) / 2
    overlap_x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))

    if relation == "left of":
        return _sigmoid(-6 * dx / mean_w)
    if relation == "right of":
        return _sigmoid(6 * dx / mean_w)
    if relation == "above":
        return _sigmoid(-6 * dy / mean_h)
    if relation in ("below", "under"):
        return _sigmoid(6 * dy / mean_h)
    if relation == "next to":
        return _sigmoid(4 * (0.8 - _gap(a, b)))
    if relation == "on":       # must share horizontal extent and reach down to the target without starting below it
        aligned = overlap_x / max(1e-6, min(a[2] - a[0], b[2] - b[0]))
        return _sigmoid(10 * (aligned - 0.3)) * _sigmoid(10 * (0.35 - _gap(a, b))) * _sigmoid(-6 * (a[1] - b[1] - 0.6 * (b[3] - b[1])) / mean_h)
    if relation == "in":
        return _sigmoid(8 * (overlap_x * overlap_y / _area(a) - 0.6))
    return None                # "behind" / "in front of" need depth, which 2D boxes do not have


def verify_geometry(claim: AtomicClaim, ctx: ImageContext) -> Evidence:
    a, b = ctx.detect(claim.subject)[:1], ctx.detect(claim.target)[:1] if claim.target else []
    if not a or not b:
        return Evidence(source=SOURCE, detections=a + b, reasoning=f"Abstained: could not localise both '{claim.subject}' and '{claim.target}'.")
    a, b = a[0], b[0]

    if claim.predicate in ("larger", "bigger", "smaller"):
        log_ratio = _area(a.box) / _area(b.box)
        p = _sigmoid(4 * (log_ratio - 1)) if claim.predicate != "smaller" else _sigmoid(4 * (1 / log_ratio - 1))
    else:
        p = relation_probability(claim.predicate, a.box, b.box)
    if p is None:
        return Evidence(source=SOURCE, detections=[a, b], reasoning=f"Abstained: 2D boxes cannot decide '{claim.predicate}'.")

    trust = sqrt(min(a.confidence, b.confidence))       # no better than the weaker box
    return Evidence(source=SOURCE, support=trust * p, contradiction=trust * (1 - p), detections=[a, b],
                    reasoning=f"Box geometry gives P('{claim.predicate}') = {p:.2f}, trusted at {trust:.2f}.", details={"p": round(p, 4)})


def verify_contact(claim: AtomicClaim, ctx: ImageContext) -> Evidence:
    """
    Touching boxes are necessary for riding, holding or wearing but never sufficient:
    this can contradict an interaction, and says next to nothing in its favour.
    """
    subjects = [d for d in ctx.detect(claim.subject) if d.confidence >= PRESENT / 2]
    targets = [d for d in ctx.detect(claim.target) if d.confidence >= PRESENT / 2] if claim.target else []
    if not subjects or not targets:
        return Evidence(source=SOURCE, detections=(subjects + targets)[:2], reasoning="Abstained: participants not localised.")
    gap, a, b = min(((_gap(s.box, t.box), s, t) for s in subjects for t in targets), key=lambda x: x[0])
    apart = _sigmoid(8 * (gap - 0.4))
    trust = sqrt(min(a.confidence, b.confidence))
    return Evidence(source=SOURCE, support=0.2 * trust * (1 - apart), contradiction=0.9 * trust * apart, detections=[a, b],
                    reasoning=f"Closest '{claim.subject}' and '{claim.target}' are {gap:.2f} object-widths apart.", details={"gap": round(gap, 4)})
