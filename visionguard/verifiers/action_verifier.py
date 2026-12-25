"""
Ask ViLT, a visual question answering model, whether the claim holds. It sees the whole
image and handles any claim type, which makes it the generalist beside the specialists.
"""

from typing import Dict, Tuple

from visionguard.pipeline.claim_extractor import COLORS, plural, with_article
from visionguard.pipeline.image_context import ImageContext
from visionguard.schemas import AtomicClaim, ClaimType, Evidence

SOURCE = "vqa"


def build_question(claim: AtomicClaim) -> str:
    s, t = claim.subject, claim.target
    if claim.type == ClaimType.OBJECT_EXISTENCE:
        return f"Is there {with_article(s)} in the image?"
    if claim.type == ClaimType.OBJECT_COUNT:
        return f"How many {plural(s)} are there?"
    if claim.type == ClaimType.COLOR:
        return f"What color is the {s}?"
    if claim.type == ClaimType.SCENE:
        return f"Is it {claim.attribute}?"
    if claim.type == ClaimType.IDENTITY:
        return f"Is the {s} {with_article(claim.attribute)}?"
    if claim.type == ClaimType.ATTRIBUTE:
        return f"Is the {s} {claim.attribute}?"
    if claim.predicate == "with":
        return f"Does the {s} have {with_article(t)}?"
    if claim.type == ClaimType.COMPARISON:
        return f"Is the {s} {claim.predicate} than the {t}?"
    if claim.type == ClaimType.SPATIAL_RELATION:
        side = f"to the {claim.predicate}" if claim.predicate in ("left of", "right of") else claim.predicate
        return f"Is the {s} {side} the {t}?"
    return f"Is the {s} {claim.predicate}" + (f" {with_article(t)}?" if t else "?")


def _score(claim: AtomicClaim, answers: Dict[str, float]) -> Tuple[float, float, str]:
    """(relative likelihood of the claimed answer, how much the model commits to any answer, best answer)"""
    if claim.type == ClaimType.OBJECT_COUNT:
        options = {str(n): answers.get(str(n), 0.0) for n in range(21)}
        if claim.at_least:
            enough = sum(v for n, v in options.items() if int(n) >= claim.count)
            return enough / max(1e-9, sum(options.values())), max(options.values()), max(options, key=options.get)
        target = str(claim.count)
    elif claim.type == ClaimType.COLOR:
        options = {c: answers.get(c, 0.0) for c in COLORS}
        target = claim.attribute
    else:
        yes, no = answers.get("yes", 0.0), answers.get("no", 0.0)
        return yes / max(1e-9, yes + no), max(yes, no), "yes" if yes > no else "no"
    best = max(options, key=options.get)
    return options.get(target, 0.0) / max(1e-9, options[best]), options[best], best


def verify_with_vqa(claim: AtomicClaim, ctx: ImageContext) -> Evidence:
    question = build_question(claim)
    likelihood, commitment, best = _score(claim, ctx.answer(question))
    return Evidence(
        source=SOURCE, support=commitment * likelihood, contradiction=commitment * (1 - likelihood),
        reasoning=f"Asked \"{question}\": answered '{best}' ({commitment:.2f}).", details={"question": question, "answer": best})
