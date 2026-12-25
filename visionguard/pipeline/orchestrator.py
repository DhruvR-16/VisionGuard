"""The whole pipeline: text and image in, one verdict per claim and a repaired text out."""

from pathlib import Path
from typing import List, Optional, Union

from PIL import Image

from visionguard.models.registry import get_registry
from visionguard.pipeline.claim_extractor import ClaimExtractor
from visionguard.pipeline.dependency_graph import propagate
from visionguard.pipeline.evidence_fusion import fuse
from visionguard.pipeline.evidence_router import gather_evidence
from visionguard.pipeline.image_context import ImageContext
from visionguard.pipeline.uncertainty_engine import decide
from visionguard.repair.repair_engine import repair
from visionguard.schemas import AnalysisResult, AtomicClaim, ClaimResult, Verdict


class VisionGuard:
    def __init__(self, models=None, fusion_mode: str = "calibrated"):
        self.models = models or get_registry()
        self.fusion_mode = fusion_mode
        self.extractor = ClaimExtractor()

    def verify_claim(self, claim: AtomicClaim, ctx: ImageContext) -> ClaimResult:
        evidence = gather_evidence(claim, ctx)
        if not evidence:
            return ClaimResult(claim=claim, verdict=Verdict.OUT_OF_SCOPE, explanation="Cannot be checked against an image.")
        probability, fusion = fuse(claim, evidence, self.fusion_mode)
        return ClaimResult(claim=claim, verdict=decide(probability), probability=probability, evidence=evidence, fusion=fusion,
                           explanation=" ".join(e.reasoning for e in evidence))

    def verify_text(self, text: str, ctx: ImageContext) -> List[ClaimResult]:
        results = [self.verify_claim(c, ctx) for c in self.extractor.extract_claims(text)]
        propagate(results)
        return results

    def analyze(self, image: Union[str, Path, Image.Image], text: str) -> AnalysisResult:
        return self.analyze_in(ImageContext(image if isinstance(image, Image.Image) else Image.open(image), self.models), text)

    def analyze_in(self, ctx: ImageContext, text: str) -> AnalysisResult:
        results = self.verify_text(text, ctx)
        probability = _weakest(results)
        repaired = None
        if any(r.verdict == Verdict.CONTRADICTED for r in results):
            repaired = repair(text, results)
            repaired.reverified_probability = _weakest(self.verify_text(repaired.text, ctx))
            repaired.reverified_verdict = decide(repaired.reverified_probability)
        return AnalysisResult(response_text=text, verdict=decide(probability), probability=probability, claims=results, repaired=repaired)


def _weakest(results: List[ClaimResult]) -> Optional[float]:
    """A response is only as true as its least likely claim."""
    return min((r.probability for r in results if r.probability is not None), default=None)
