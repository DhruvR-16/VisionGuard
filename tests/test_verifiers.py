import pytest

from visionguard.pipeline.claim_extractor import ClaimExtractor
from visionguard.pipeline.evidence_router import ROUTES, gather_evidence
from visionguard.schemas import ClaimType, Evidence
from visionguard.verifiers.action_verifier import build_question, verify_with_vqa
from visionguard.verifiers.attribute_verifier import verify_attribute
from visionguard.verifiers.count_verifier import count_distribution, verify_count
from visionguard.verifiers.object_verifier import verify_object
from visionguard.verifiers.ocr_verifier import similarity, verify_text
from visionguard.verifiers.scene_verifier import verify_scene
from visionguard.verifiers.spatial_verifier import relation_probability, verify_contact, verify_geometry

LEFT, RIGHT = [0.1, 0.4, 0.3, 0.6], [0.7, 0.4, 0.9, 0.6]


def claim(text):
    """The last claim extracted, which is the one the sentence is about."""
    return ClaimExtractor().extract_claims(text)[-1]


# ---- objects

def test_confident_detection_supports_and_a_miss_contradicts(context):
    seen = verify_object(claim("There is a dog."), context(boxes={"dog": [(0.9, LEFT)]}))
    missed = verify_object(claim("There is a dog."), context())
    assert seen.support > 0.9 and seen.contradiction == 0
    assert missed.contradiction > 0.5 and missed.support == 0


def test_a_miss_is_weaker_evidence_than_a_hit(context):
    hit = verify_object(claim("There is a dog."), context(boxes={"dog": [(0.95, LEFT)]}))
    miss = verify_object(claim("There is a dog."), context())
    assert hit.support > miss.contradiction


def test_a_miss_means_little_for_things_detectors_do_not_box(context):
    """Regression: "snow" and "street" in true captions were called hallucinations."""
    assert verify_object(claim("There is snow."), context()).contradiction < verify_object(claim("There is a dog."), context()).contradiction / 2


# ---- counting

def test_count_distribution_is_a_distribution():
    dist = count_distribution([0.9, 0.8, 0.3])
    assert dist.sum() == pytest.approx(1) and len(dist) == 4


def test_count_matches_detections(context):
    ctx = context(boxes={"dog": [(0.9, LEFT), (0.85, RIGHT)]})
    assert verify_count(claim("There are two dogs."), ctx).net > 0.7
    assert verify_count(claim("There are five dogs."), ctx).net < -0.7


@pytest.mark.parametrize("boxes", [6, 25])       # with many boxes the probabilities sum to slightly more than 1
def test_vague_quantities_are_lower_bounds(context, boxes):
    ctx = context(boxes={"dog": [(0.9 - 0.01 * i, LEFT) for i in range(boxes)]})
    assert verify_count(claim("There are several dogs."), ctx).net > 0.7


# ---- attributes

def test_colour_is_judged_on_the_object(context):
    ctx = context(boxes={"car": [(0.9, LEFT)]}, captions={"red": 1.0})
    assert verify_attribute(claim("The car is red."), ctx).net > 0.7
    assert verify_attribute(claim("The car is blue."), ctx).net < -0.7


def test_attribute_abstains_without_the_object_or_an_opposite(context):
    assert verify_attribute(claim("The car is red."), context()).uncertainty == 1
    assert verify_attribute(claim("The dog is fluffy."), context(boxes={"dog": [(0.9, LEFT)]})).uncertainty == 1


# ---- geometry

@pytest.mark.parametrize("relation, true_pair, false_pair", [
    ("left of", (LEFT, RIGHT), (RIGHT, LEFT)),
    ("right of", (RIGHT, LEFT), (LEFT, RIGHT)),
    ("above", ([0.4, 0.0, 0.6, 0.2], [0.4, 0.7, 0.6, 0.9]), ([0.4, 0.7, 0.6, 0.9], [0.4, 0.0, 0.6, 0.2])),
    ("under", ([0.4, 0.7, 0.6, 0.9], [0.4, 0.0, 0.6, 0.2]), ([0.4, 0.0, 0.6, 0.2], [0.4, 0.7, 0.6, 0.9])),
    ("next to", ([0.1, 0.4, 0.3, 0.6], [0.32, 0.4, 0.5, 0.6]), (LEFT, RIGHT)),
    ("on", ([0.4, 0.3, 0.5, 0.5], [0.2, 0.48, 0.8, 0.9]), ([0.4, 0.0, 0.5, 0.1], [0.2, 0.7, 0.8, 0.9])),
    ("in", ([0.4, 0.4, 0.5, 0.5], [0.2, 0.2, 0.8, 0.8]), (LEFT, RIGHT)),
])
def test_relations(relation, true_pair, false_pair):
    assert relation_probability(relation, *true_pair) > 0.6
    assert relation_probability(relation, *false_pair) < 0.4


def test_depth_relations_abstain(context):
    ctx = context(boxes={"dog": [(0.9, LEFT)], "car": [(0.9, RIGHT)]})
    assert verify_geometry(claim("The dog is behind the car."), ctx).uncertainty == 1


def test_contact_can_refute_but_not_prove_an_interaction(context):
    """Regression: a man standing next to a horse used to count as riding it."""
    touching = context(boxes={"man": [(0.9, LEFT)], "horse": [(0.9, LEFT)]})
    apart = context(boxes={"man": [(0.9, LEFT)], "horse": [(0.9, RIGHT)]})
    riding = claim("A man is riding a horse.")
    assert 0 <= verify_contact(riding, touching).net <= 0.2
    assert verify_contact(riding, apart).net < -0.5


# ---- VQA

@pytest.mark.parametrize("text, question", [
    ("There is an umbrella.", "Is there an umbrella in the image?"),
    ("There are two dogs.", "How many dogs are there?"),
    ("The car is red.", "What color is the car?"),
    ("The cat is left of the dog.", "Is the cat to the left of the dog?"),
    ("The man is riding a horse.", "Is the man riding a horse?"),
])
def test_questions(text, question):
    assert build_question(claim(text)) == question


def test_vqa_reads_the_answer_that_fits_the_claim(context):
    ctx = context(answers={"How many dogs are there?": {"2": 0.8, "3": 0.1}, "What color is the car?": {"red": 0.9, "blue": 0.05}})
    assert verify_with_vqa(claim("There are two dogs."), ctx).net > 0.7
    assert verify_with_vqa(claim("There are three dogs."), ctx).net < -0.5
    assert verify_with_vqa(claim("The car is blue."), ctx).net < -0.7


def test_negated_claims_are_verified_in_their_positive_form(context):
    ctx = context(answers={"Is there a dog in the image?": {"yes": 0.9}})
    assert verify_with_vqa(claim("There is no dog."), ctx).net > 0.7


# ---- text

def test_text_similarity_respects_letter_order():
    """Regression: character overlap scored the anagram 1.0."""
    assert similarity("STOP", "stop!") == 1
    assert similarity("STOP", "POTS") < 0.6


def test_ocr_handles_any_word(context):
    """Regression: only a few hard-coded words were recognised."""
    ctx = context(boxes={"sign": [(0.9, LEFT)]}, words=[("MAIN", 0.9), ("STREET", 0.9)])
    assert verify_text(claim('The sign says "Main Street".'), ctx).net > 0.8
    assert verify_text(claim('The sign says "Broadway".'), ctx).net < 0
    assert verify_text(claim('The sign says "Main Street".'), context()).uncertainty == 1


# ---- scene

def test_scene(context):
    ctx = context(captions={"indoors": 1.0})
    assert verify_scene(claim("The scene is indoors."), ctx).net > 0.7
    assert verify_scene(claim("The scene is outdoors."), ctx).net < -0.7


# ---- shared behaviour

def test_every_claim_type_is_routed():
    assert set(ROUTES) == set(ClaimType)


def test_evidence_masses_cannot_exceed_one():
    with pytest.raises(ValueError):
        Evidence(source="x", support=0.8, contradiction=0.4)


def test_models_are_asked_each_question_once(context):
    ctx = context(boxes={"dog": [(0.9, LEFT)]})
    for text in ("There is a dog.", "There are two dogs."):
        gather_evidence(claim(text), ctx)
    assert ctx.models.calls.count(("detect", "dog")) == 1
