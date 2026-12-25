import json
from collections import Counter

import numpy as np
import pytest

from visionguard import config
from visionguard.eval import benchmark


@pytest.fixture(scope="module")
def claims():
    return {split: benchmark.load_claims(split) for split in ("dev", "test")}


def test_splits_share_no_photo(claims):
    """Regression: the old benchmark repeated ten drawings and put copies in every split."""
    dev, test = ({c["image"] for c in claims[s]} for s in ("dev", "test"))
    assert not dev & test
    photos = [i["file_name"] for i in json.loads(benchmark.IMAGES_FILE.read_text())]
    assert len(photos) == len(set(photos)) == 250


def test_labels_are_balanced(claims):
    for split in claims.values():
        assert 0.48 < np.mean([c["label"] == "SUPPORTED" for c in split]) < 0.52


def test_every_claim_is_understood(claims):
    """The parser must return the claim the benchmark means, or the score would measure something else."""
    extractor = benchmark.VisionGuard(models=object()).extractor
    for c in claims["dev"] + claims["test"]:
        found = [(a.type.value, a.polarity.value) for a in extractor.extract_claims(c["claim"])]
        assert (c["claim_type"], c["polarity"]) in found, c["claim"]


def test_calibration_file_is_what_the_dev_split_gives(tmp_path, monkeypatch):
    committed = json.loads(config.CALIBRATION_FILE.read_text())
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "calibration.json")
    fitted = benchmark.calibrate()
    benchmark.load_calibration.cache_clear()
    for name, params in committed["types"].items():
        assert fitted["types"][name]["weights"] == pytest.approx(params["weights"], abs=2e-3)


def test_published_results_are_reproducible():
    """results/test.json must be what the committed code gives on the committed recordings."""
    published = json.loads((config.RESULTS_DIR / "test.json").read_text())
    test = benchmark.Replay("test")
    accuracy = float(((test.pipeline() >= 0.5) == test.truth).mean())
    assert accuracy == pytest.approx(published["methods"]["VisionGuard"]["accuracy"], abs=1e-4)


def test_bootstrap_resamples_whole_photos():
    groups = np.array(["a", "a", "b", "c", "c", "c"])
    for sample in benchmark._resamples(groups, 20):
        counts = Counter(sample.tolist())
        assert counts[0] == counts[1] and counts[3] == counts[4] == counts[5]


def test_risk_coverage_answers_confident_claims_first():
    p, y = np.array([0.99, 0.9, 0.55, 0.45]), np.array([True, True, False, True])
    curve = benchmark._risk_coverage(p, y)
    assert curve[9]["accuracy"] == 1.0 and curve[-1]["accuracy"] == 0.5


def test_calibration_error():
    y = np.array([True] * 8 + [False] * 2)
    assert benchmark._calibration_error(np.full(10, 0.8), y) == pytest.approx(0)
    assert benchmark._calibration_error(np.full(10, 0.3), y) == pytest.approx(0.5)
