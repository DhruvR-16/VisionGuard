"""
Does the object have this colour or property? CLIP compares contrasting captions on
the detected object's crop, so a red bus in the background cannot make a car red.
"""

from visionguard.pipeline.claim_extractor import COLORS
from visionguard.pipeline.image_context import ImageContext
from visionguard.schemas import AtomicClaim, Evidence
from visionguard.verifiers.object_verifier import PRESENT

SOURCE = "region_clip"
MAX_REGIONS = 3
OPPOSITES = [
    ("young", "old"), ("large", "small"), ("big", "little"), ("tall", "short"), ("open", "closed"), ("wet", "dry"), ("clean", "dirty"),
    ("empty", "full"), ("wooden", "metal"), ("modern", "vintage"), ("bright", "dark"), ("happy", "sad"), ("asleep", "awake"),
]


def alternatives(attribute: str) -> list:
    if attribute in COLORS:
        return sorted(COLORS - {attribute})
    return [b if a == attribute else a for a, b in OPPOSITES if attribute in (a, b)]


def verify_attribute(claim: AtomicClaim, ctx: ImageContext) -> Evidence:
    regions = [d for d in ctx.detect(claim.subject) if d.confidence >= PRESENT / 2][:MAX_REGIONS]
    others = alternatives(claim.attribute)
    if not regions or not others:
        why = f"'{claim.subject}' could not be localised" if not regions else f"no known opposite of '{claim.attribute}' to compare with"
        return Evidence(source=SOURCE, reasoning=f"Abstained: {why}.")

    captions = [f"a photo of a {a} {claim.subject}" for a in [claim.attribute] + others]
    best_ratio, best_region, best_match = -1.0, None, None
    for region in regions:       # "the dog is brown" holds if any detected dog is brown
        probs = ctx.match_text(captions, region.box)
        ratio = probs[0] / max(probs)
        if ratio > best_ratio:
            best_ratio, best_region = ratio, region
            best_match = ([claim.attribute] + others)[probs.index(max(probs))]
    return Evidence(
        source=SOURCE, support=0.9 * best_ratio, contradiction=0.9 * (1 - best_ratio),
        reasoning=f"On the '{claim.subject}' crop CLIP prefers '{best_match}' ('{claim.attribute}' is {best_ratio:.2f} as likely).",
        detections=[best_region], details={"best_match": best_match, "likelihood_ratio": round(best_ratio, 4)})
