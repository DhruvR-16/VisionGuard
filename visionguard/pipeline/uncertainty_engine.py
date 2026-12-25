"""Turn a probability into a verdict, abstaining in the middle."""

from typing import Optional

from visionguard import config
from visionguard.schemas import Verdict


def decide(probability: Optional[float]) -> Verdict:
    if probability is None:
        return Verdict.OUT_OF_SCOPE
    if probability >= config.SUPPORT_THRESHOLD:
        return Verdict.SUPPORTED
    if probability <= config.CONTRADICT_THRESHOLD:
        return Verdict.CONTRADICTED
    return Verdict.INSUFFICIENT_EVIDENCE
