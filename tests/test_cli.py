import json
import sys

import pytest

from tests.conftest import FakeModels
from visionguard import cli, config
from visionguard.models import ModelUnavailableError

SAMPLE = str(config.SAMPLES_DIR / "couch.jpg")


@pytest.fixture
def run(monkeypatch, capsys):
    fake = FakeModels(boxes={"dog": [(0.95, [0.1, 0.1, 0.5, 0.5])]}, answers={
        "Is there a dog in the image?": {"yes": 0.99}, "Is there a cat in the image?": {"no": 0.99}})
    monkeypatch.setattr("visionguard.pipeline.orchestrator.get_registry", lambda: fake)

    def call(*args):
        monkeypatch.setattr(sys, "argv", ["visionguard", *args])
        cli.main()
        return capsys.readouterr().out
    return call


def test_analyze(run):
    out = run("analyze", "--image", SAMPLE, "--text", "There is a dog. There is a cat.")
    assert "Response: CONTRADICTED" in out and "Repaired: There is a dog." in out


def test_analyze_json(run):
    result = json.loads(run("analyze", "--image", SAMPLE, "--text", "There is a dog.", "--json"))
    assert result["verdict"] == "SUPPORTED"


def test_missing_model_ends_with_a_message(run, monkeypatch):
    def unavailable():
        raise ModelUnavailableError("no weights")
    monkeypatch.setattr("visionguard.pipeline.orchestrator.get_registry", unavailable)
    with pytest.raises(SystemExit, match="no weights"):
        run("analyze", "--image", SAMPLE, "--text", "There is a dog.")


def test_adversarial(run):
    assert "There is no dog." in run("adversarial", "--text", "There is a dog.")


def test_evaluate_writes_the_published_numbers(run, monkeypatch, tmp_path):
    published = json.loads((config.RESULTS_DIR / "test.json").read_text())
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    assert "VisionGuard" in run("evaluate")
    fresh = json.loads((tmp_path / "test.json").read_text())
    for name, metrics in published["methods"].items():
        assert fresh["methods"][name]["accuracy"] == pytest.approx(metrics["accuracy"], abs=2e-3)
        assert fresh["methods"][name]["auroc"] == pytest.approx(metrics["auroc"], abs=2e-3)
    assert fresh["responses"] == pytest.approx(published["responses"], abs=2e-2)


def test_download_fetches_only_missing_photos(run, monkeypatch, tmp_path):
    photos = [i["file_name"] for i in json.loads((config.BENCHMARK_DIR / "images.json").read_text())]
    monkeypatch.setattr(config, "BENCHMARK_IMAGES_DIR", tmp_path)
    monkeypatch.setattr(config, "REAL_OUTPUTS_IMAGES_DIR", tmp_path / "other")
    (tmp_path / "other").mkdir()
    for photo in json.loads((config.REAL_OUTPUTS_DIR / "photos.json").read_text()):
        (tmp_path / "other" / photo["file_name"]).write_bytes(b"x")
    for name in photos[1:]:
        (tmp_path / name).write_bytes(b"x")
    fetched = []

    class Response:
        content = b"photo"

        def raise_for_status(self):
            pass
    monkeypatch.setattr("requests.get", lambda url, timeout: fetched.append(url) or Response())
    assert "1 downloaded now" in run("download-data")
    assert len(fetched) == 1 and (tmp_path / photos[0]).read_bytes() == b"photo"
