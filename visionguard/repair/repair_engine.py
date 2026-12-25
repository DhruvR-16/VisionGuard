"""
Remove what the image contradicts and keep the rest.

A sentence without a contradicted claim is kept word for word. Otherwise it is rebuilt
from its claims that survived. Nothing is generated, so repair cannot add a hallucination.
"""

from typing import List

from visionguard.pipeline.claim_extractor import split_sentences
from visionguard.schemas import ClaimResult, ClaimType, RepairedResponse, Verdict


def _rebuild(results: List[ClaimResult]) -> str:
    kept = [r.claim for r in results if r.verdict == Verdict.SUPPORTED]
    # "There is a dog." adds nothing next to "The dog is brown."
    mentioned = {name for c in kept if c.type != ClaimType.OBJECT_EXISTENCE for name in (c.subject, c.target)}
    kept = [c for c in kept if c.type != ClaimType.OBJECT_EXISTENCE or c.subject not in mentioned]
    return " ".join(c.text[0].upper() + c.text[1:].rstrip(".") + "." for c in kept)


def repair(response_text: str, results: List[ClaimResult]) -> RepairedResponse:
    parts = []
    for i, sentence in enumerate(split_sentences(response_text)):
        own = [r for r in results if r.claim.sentence == i]
        if any(r.verdict == Verdict.CONTRADICTED for r in own):
            parts.append(_rebuild(own))
        else:
            parts.append(sentence.strip())
    return RepairedResponse(
        text=" ".join(p for p in parts if p),
        removed=[r.claim.text for r in results if r.verdict == Verdict.CONTRADICTED],
        unverified=[r.claim.text for r in results if r.verdict in (Verdict.INSUFFICIENT_EVIDENCE, Verdict.OUT_OF_SCOPE)],
    )
