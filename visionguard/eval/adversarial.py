"""
Turn a claim into minimally different false ones, for probing the detector by hand.

The label is only as good as the input: if the original claim is true, each variant
should be false. Swaps pick visually distinct replacements, but nothing checks them
against the image, so the benchmark builds its false claims from COCO annotations instead.
"""

import random
from typing import Dict, List

from visionguard.pipeline.claim_extractor import COLORS, NUMBER_WORDS, ClaimExtractor, plural, with_article
from visionguard.schemas import AtomicClaim, ClaimType, Polarity

SWAPS = {
    "person": ["elephant", "traffic light"], "man": ["elephant", "giraffe"], "woman": ["elephant", "giraffe"],
    "dog": ["giraffe", "sheep"], "cat": ["cow", "zebra"], "horse": ["bicycle", "elephant"], "car": ["boat", "airplane"],
    "bus": ["boat", "airplane"], "bicycle": ["horse", "boat"], "umbrella": ["kite", "surfboard"], "chair": ["toilet", "bench"],
}
DEFAULT_SWAPS = ["elephant", "fire hydrant", "surfboard"]
OPPOSITE = {"left of": "right of", "right of": "left of", "above": "below", "below": "above", "under": "on", "on": "under"}
OTHER_ACTIONS = {"riding": "carrying", "holding": "kicking", "wearing": "holding"}
OTHER_TEXT = ["CLOSED", "BAKERY", "EXIT"]


def _relation_text(c: AtomicClaim, predicate: str) -> str:
    phrase = f"to the {predicate}" if predicate in ("left of", "right of") else predicate
    return f"The {c.subject} is {phrase} the {c.target}."


def perturb(text: str, seed: int = 0) -> List[Dict[str, str]]:
    """One variant per applicable operator and claim, as {operator, original, perturbed}."""
    rng, out = random.Random(seed), []

    def add(operator: str, claim: AtomicClaim, perturbed: str) -> None:
        out.append({"operator": operator, "original": claim.text, "perturbed": perturbed})

    for c in ClaimExtractor().extract_claims(text):
        if c.polarity == Polarity.NEGATIVE:
            continue
        if c.type == ClaimType.OBJECT_EXISTENCE:
            add("object_swap", c, f"There is {with_article(rng.choice(SWAPS.get(c.subject, DEFAULT_SWAPS)))}.")
            add("negation", c, f"There is no {c.subject}.")
        elif c.type == ClaimType.OBJECT_COUNT:
            wrong = c.count + 2
            add("count_change", c, f"There are {NUMBER_WORDS.get(wrong, wrong)} {plural(c.subject)}.")
        elif c.type == ClaimType.COLOR:
            add("attribute_swap", c, f"The {c.subject} is {rng.choice(sorted(COLORS - {c.attribute}))}.")
        elif c.type == ClaimType.SPATIAL_RELATION and c.predicate in OPPOSITE:
            add("relation_inversion", c, _relation_text(c, OPPOSITE[c.predicate]))
        elif c.type == ClaimType.INTERACTION and c.predicate in OTHER_ACTIONS and c.target:
            add("action_swap", c, f"The {c.subject} is {OTHER_ACTIONS[c.predicate]} the {c.target}.")
        elif c.type == ClaimType.OCR_TEXT:
            add("text_swap", c, f'The {c.subject} says "{rng.choice([t for t in OTHER_TEXT if t.lower() != c.attribute.lower()])}".')
    return out
