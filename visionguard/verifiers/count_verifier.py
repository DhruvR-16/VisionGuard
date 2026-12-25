"""
How many are there? Each detection is a coin that lands on "real object" with some
probability; the number of real objects then follows a Poisson-binomial distribution,
and the claimed number is judged by how likely it is compared with the most likely one.
A hard confidence cut-off would instead flip its answer whenever one box crosses it.
"""

from typing import List

import numpy as np

from visionguard.pipeline.image_context import ImageContext
from visionguard.schemas import AtomicClaim, Evidence
from visionguard.verifiers.object_verifier import PRESENT

SOURCE = "counting"
SHARPNESS = 12.0      # slope of the logistic from detector confidence to P(real object)


def count_distribution(confidences: List[float]) -> np.ndarray:
    """P(n objects) for n = 0..len(confidences)."""
    dist = np.array([1.0])
    for c in confidences:
        p = 1 / (1 + np.exp(-SHARPNESS * (c - PRESENT)))
        dist = np.convolve(dist, [1 - p, p])
    return dist


def verify_count(claim: AtomicClaim, ctx: ImageContext) -> Evidence:
    detections = ctx.detect(claim.subject)
    dist = count_distribution([d.confidence for d in detections])
    best = int(dist.argmax())
    if claim.at_least:
        ratio = min(1.0, float(dist[claim.count:].sum()))      # rounding can exceed 1
        wanted = f"at least {claim.count}"
    else:
        ratio = float(dist[claim.count] / dist.max()) if claim.count < len(dist) else 0.0
        wanted = str(claim.count)
    return Evidence(
        source=SOURCE, support=0.9 * ratio, contradiction=0.9 * (1 - ratio),
        reasoning=f"Most likely count of '{claim.subject}' is {best}; the claim says {wanted}.",
        detections=[d for d in detections if d.confidence >= PRESENT], details={"most_likely_count": best, "claimed": claim.count})
