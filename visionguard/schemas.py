"""Data structures shared by the VisionGuard pipeline, API and evaluation."""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, computed_field, model_validator


class ClaimType(str, Enum):
    OBJECT_EXISTENCE = "object_existence"
    OBJECT_COUNT = "object_count"
    COLOR = "color"
    ATTRIBUTE = "attribute"
    ACTION = "action"
    INTERACTION = "interaction"
    SPATIAL_RELATION = "spatial_relation"
    COMPARISON = "comparison"
    OCR_TEXT = "ocr_text"
    SCENE = "scene"
    IDENTITY = "identity"
    EXTERNAL_KNOWLEDGE = "external_knowledge"


class Polarity(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class AtomicClaim(BaseModel):
    """One checkable statement. `text` is for people; verifiers read the structured fields."""

    claim_id: str
    text: str
    type: ClaimType
    polarity: Polarity = Polarity.POSITIVE
    subject: str = ""                      # singular noun phrase, e.g. "fire hydrant"
    predicate: Optional[str] = None        # "riding", "left of", "larger", ...
    target: Optional[str] = None           # second entity of a relation
    attribute: Optional[str] = None        # colour, adjective, scene, or text to read
    count: Optional[int] = None
    at_least: bool = False                 # "several dogs" means count or more
    sentence: int = 0                      # index of the source sentence
    dependencies: List[str] = Field(default_factory=list)


class Detection(BaseModel):
    label: str
    confidence: float
    box: List[float]                       # normalised [x1, y1, x2, y2]


class Evidence(BaseModel):
    """
    What one verifier found, as belief mass for and against the (positive form of the) claim.
    Whatever is not assigned to either side is uncertainty, so the three always sum to 1.
    """

    source: str
    support: float = Field(0.0, ge=0.0, le=1.0)
    contradiction: float = Field(0.0, ge=0.0, le=1.0)
    reasoning: str = ""
    detections: List[Detection] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _mass_is_bounded(self) -> "Evidence":
        if self.support + self.contradiction > 1.0 + 1e-6:
            raise ValueError("support + contradiction must not exceed 1")
        return self

    @computed_field
    @property
    def uncertainty(self) -> float:
        return round(max(0.0, 1.0 - self.support - self.contradiction), 4)

    @property
    def net(self) -> float:
        return self.support - self.contradiction


class Fusion(BaseModel):
    """How the final probability was computed, so every verdict can be recomputed by hand."""

    mode: str
    bias: float = 0.0
    weights: Dict[str, float] = Field(default_factory=dict)
    inputs: Dict[str, float] = Field(default_factory=dict)
    formula: str = ""


class ClaimResult(BaseModel):
    claim: AtomicClaim
    verdict: Verdict
    probability: Optional[float] = None    # P(claim is true); None when out of scope
    explanation: str = ""
    evidence: List[Evidence] = Field(default_factory=list)
    fusion: Optional[Fusion] = None


class RepairedResponse(BaseModel):
    text: str
    removed: List[str] = Field(default_factory=list)       # contradicted claims
    unverified: List[str] = Field(default_factory=list)    # kept, but not confirmed either
    reverified_probability: Optional[float] = None
    reverified_verdict: Optional[Verdict] = None


class AnalysisResult(BaseModel):
    response_text: str
    verdict: Verdict
    probability: Optional[float] = None    # P(every checkable claim is true), limited by the weakest
    claims: List[ClaimResult] = Field(default_factory=list)
    repaired: Optional[RepairedResponse] = None
