import random

from visionguard.eval.adversarial import perturb
from visionguard.pipeline.claim_extractor import ClaimExtractor

TEXT = 'Two dogs are next to a red car. A man is riding a horse. The cat is left of the box. The sign says "STOP".'


def test_all_operators_fire():
    """Regression: the text operator was documented but missing."""
    assert {p["operator"] for p in perturb(TEXT)} == {
        "object_swap", "negation", "count_change", "attribute_swap", "relation_inversion", "action_swap", "text_swap"}


def test_variants_differ_and_parse_back():
    for p in perturb(TEXT):
        assert p["perturbed"] != p["original"] and ClaimExtractor().extract_claims(p["perturbed"])


def test_counts_are_grammatical():
    """Regression: the old generator produced "three dog is"."""
    assert "There are four dogs." in [p["perturbed"] for p in perturb("There are two dogs.")]


def test_is_deterministic_and_leaves_global_randomness_alone():
    random.seed(1)
    expected = random.random()
    random.seed(1)
    assert perturb(TEXT, seed=3) == perturb(TEXT, seed=3)
    assert random.random() == expected
