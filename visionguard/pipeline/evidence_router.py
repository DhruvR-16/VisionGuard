"""Pick the verifiers for a claim: the specialist for its type, then the VQA generalist."""

from typing import List

from visionguard.pipeline.image_context import ImageContext
from visionguard.schemas import AtomicClaim, ClaimType, Evidence
from visionguard.verifiers.action_verifier import verify_with_vqa
from visionguard.verifiers.attribute_verifier import verify_attribute
from visionguard.verifiers.count_verifier import verify_count
from visionguard.verifiers.object_verifier import verify_object
from visionguard.verifiers.ocr_verifier import verify_text
from visionguard.verifiers.scene_verifier import verify_scene
from visionguard.verifiers.spatial_verifier import verify_contact, verify_geometry

ROUTES = {
    ClaimType.OBJECT_EXISTENCE: (verify_object, verify_with_vqa),
    ClaimType.OBJECT_COUNT: (verify_count, verify_with_vqa),
    ClaimType.COLOR: (verify_attribute, verify_with_vqa),
    ClaimType.ATTRIBUTE: (verify_attribute, verify_with_vqa),
    ClaimType.SPATIAL_RELATION: (verify_geometry, verify_with_vqa),
    ClaimType.COMPARISON: (verify_geometry, verify_with_vqa),
    ClaimType.INTERACTION: (verify_contact, verify_with_vqa),
    ClaimType.ACTION: (verify_with_vqa,),
    ClaimType.IDENTITY: (verify_with_vqa,),
    ClaimType.SCENE: (verify_scene, verify_with_vqa),
    ClaimType.OCR_TEXT: (verify_text,),
    ClaimType.EXTERNAL_KNOWLEDGE: (),       # no pixel can settle these
}


def gather_evidence(claim: AtomicClaim, ctx: ImageContext) -> List[Evidence]:
    return [verify(claim, ctx) for verify in ROUTES[claim.type]]
