import json

import pytest
from PIL import Image

from tests.conftest import FakeModels
from visionguard import config
from visionguard.models import ModelRegistry, ModelUnavailableError
from visionguard.pipeline.claim_extractor import ClaimExtractor
from visionguard.pipeline.evidence_fusion import fuse, load_calibration
from visionguard.pipeline.image_context import ImageContext
from visionguard.pipeline.orchestrator import VisionGuard
from visionguard.pipeline.uncertainty_engine import decide
from visionguard.schemas import Evidence, Verdict

MAN, HORSE, FAR = [0.4, 0.1, 0.6, 0.6], [0.3, 0.3, 0.7, 0.9], [0.0, 0.0, 0.1, 0.1]
IMAGE = Image.new("RGB", (200, 100))


def scene(**objects):
    """Models that agree with each other about which objects are there."""
    return FakeModels(boxes={k: [(0.95, b)] for k, b in objects.items()},
                      answers={f"Is there a {k} in the image?": {"yes": 0.99} for k in objects}
                      | {f"Is there a {k} in the image?": {"no": 0.99} for k in ("elephant", "horse", "dog") if k not in objects}
                      | {"Is the man riding a horse?": {"yes": 0.99}})


def claim(text):
    return ClaimExtractor().extract_claims(text)[-1]


def verdicts(result):
    return {r.claim.text.rstrip("."): r.verdict for r in result.claims}


# ---- fusion and verdicts

def test_negation_is_the_complement():
    evidence = [Evidence(source="detector", support=0.9), Evidence(source="vqa", support=0.8)]
    p, _ = fuse(claim("There is a dog."), evidence)
    q, _ = fuse(claim("There is no dog."), evidence)
    assert p + q == pytest.approx(1) and p > 0.6


@pytest.mark.parametrize("mode", ["calibrated", "uniform", "single"])
def test_total_abstention_is_not_a_verdict(mode):
    p, _ = fuse(claim("The car is red."), [Evidence(source="region_clip"), Evidence(source="vqa")], mode)
    assert p == 0.5 and decide(p) == Verdict.INSUFFICIENT_EVIDENCE


def test_unknown_fusion_mode_is_an_error():
    with pytest.raises(ValueError):
        fuse(claim("There is a dog."), [], "weighted")


def test_formula_reproduces_the_probability():
    p, fusion = fuse(claim("There is a dog."), [Evidence(source="detector", support=0.9), Evidence(source="vqa", support=0.8)])
    assert f"{p:.3f}" in fusion.formula and set(fusion.weights) == {"detector", "vqa"}


def test_calibration_never_rewards_contradiction():
    calibration = load_calibration()
    for fitted in calibration["types"].values():
        assert all(w >= 0 for w in fitted["weights"].values())


def test_thresholds():
    assert [decide(p) for p in (0.9, 0.5, 0.1, None)] == [
        Verdict.SUPPORTED, Verdict.INSUFFICIENT_EVIDENCE, Verdict.CONTRADICTED, Verdict.OUT_OF_SCOPE]


# ---- dependencies

def test_a_missing_object_takes_down_claims_about_it():
    """Regression: the dependency graph existed but never linked any claims."""
    result = VisionGuard(models=scene(man=MAN)).analyze(IMAGE, "A man is riding a horse.")
    riding = next(r for r in result.claims if "riding" in r.claim.text)
    horse = next(r for r in result.claims if r.claim.subject == "horse")
    assert riding.probability <= horse.probability and riding.verdict == Verdict.CONTRADICTED
    assert "Limited by" in riding.explanation


# ---- whole pipeline

def test_true_response_is_supported_and_left_alone():
    result = VisionGuard(models=scene(man=MAN, horse=HORSE)).analyze(IMAGE, "A man is riding a horse.")
    assert result.verdict == Verdict.SUPPORTED and result.repaired is None


def test_repair_drops_only_the_false_part():
    models = scene(man=MAN, dog=FAR)
    result = VisionGuard(models=models).analyze(IMAGE, "There is a dog. There is an elephant. There is a man.")
    assert result.verdict == Verdict.CONTRADICTED
    assert result.repaired.text == "There is a dog. There is a man."
    assert result.repaired.reverified_verdict == Verdict.SUPPORTED


def test_repair_keeps_the_true_part_of_a_mixed_sentence():
    result = VisionGuard(models=scene(man=MAN)).analyze(IMAGE, "A man is riding a horse.")
    assert "man" in result.repaired.text and "horse" not in result.repaired.text


def test_external_knowledge_is_out_of_scope_and_does_not_count():
    result = VisionGuard(models=scene(man=MAN)).analyze(IMAGE, "There is a man. The photo was taken in 2015 in Paris.")
    assert Verdict.OUT_OF_SCOPE in verdicts(result).values() and result.verdict == Verdict.SUPPORTED


def test_empty_response():
    result = VisionGuard(models=scene()).analyze(IMAGE, "")
    assert result.claims == [] and result.verdict == Verdict.OUT_OF_SCOPE


# ---- models

def test_a_missing_model_is_an_error_not_a_score(monkeypatch):
    """Regression: every loading failure was replaced by a constant 0.5."""
    models = ModelRegistry()
    monkeypatch.setattr(models, "_load_clip", lambda: (_ for _ in ()).throw(OSError("no weights")))
    with pytest.raises(ModelUnavailableError, match="no weights"):
        VisionGuard(models=models).analyze(IMAGE, "There is a dog.")


def test_recorded_outputs_replace_the_models():
    live = ImageContext(IMAGE, scene(man=MAN))
    before = VisionGuard(models=live.models).analyze_in(live, "There is a man.")
    replayed = ImageContext(None, None, json.loads(json.dumps(live.outputs)))
    assert VisionGuard(models=live.models).analyze_in(replayed, "There is a man.") == before
    with pytest.raises(KeyError):
        replayed.detect("zebra")


def test_weights_and_photos_stay_out_of_git():
    ignored = (config.PROJECT_ROOT / ".gitignore").read_text().split()
    assert "models/" not in ignored       # it used to hide visionguard/models/ and break every clone
    assert "*.pt" in ignored and "/data/images_coco/" in ignored
