"""Does the object carry this text? Tesseract on the object's region, matched by edit similarity."""

import re
from difflib import SequenceMatcher

from visionguard.pipeline.image_context import ImageContext
from visionguard.schemas import AtomicClaim, Evidence
from visionguard.verifiers.object_verifier import PRESENT

SOURCE = "ocr"


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def similarity(a: str, b: str) -> float:
    """Order-aware, so that "POTS" is not a perfect match for "STOP"."""
    return SequenceMatcher(None, _normalise(a), _normalise(b), autojunk=False).ratio()


def verify_text(claim: AtomicClaim, ctx: ImageContext) -> Evidence:
    regions = [d for d in ctx.detect(claim.subject) if d.confidence >= PRESENT][:1]
    words = ctx.read_text(regions[0].box if regions else None)
    words = [w for w in words if w.confidence >= 0.4 and len(_normalise(w.label)) > 1]
    if not words:
        return Evidence(source=SOURCE, detections=regions, reasoning="Abstained: no legible text found.")

    length = len(claim.attribute.split())
    phrases = [words[i:i + length] for i in range(max(1, len(words) - length + 1))]
    best = max(phrases, key=lambda p: similarity(" ".join(w.label for w in p), claim.attribute))
    read = " ".join(w.label for w in best)
    match, trust = similarity(read, claim.attribute), sum(w.confidence for w in best) / len(best)
    support = trust * max(0.0, 2 * match - 1)           # half the letters matching is chance level
    return Evidence(source=SOURCE, support=support, contradiction=0.8 * trust * (1 - max(0.0, 2 * match - 1)), detections=regions,
                    reasoning=f"Closest text to \"{claim.attribute}\" is \"{read}\" ({match:.2f} similar).", details={"read": read})
