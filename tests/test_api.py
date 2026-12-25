import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tests.conftest import FakeModels
from visionguard import config
from visionguard.api.main import app
from visionguard.models import ModelUnavailableError

client = TestClient(app)


def png():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def models(monkeypatch):
    fake = FakeModels(boxes={"dog": [(0.95, [0.1, 0.1, 0.5, 0.5])]}, answers={
        "Is there a dog in the image?": {"yes": 0.99}, "Is there a cat in the image?": {"no": 0.99}})
    monkeypatch.setattr("visionguard.pipeline.orchestrator.get_registry", lambda: fake)
    return fake


def test_analyze_upload(models):
    r = client.post("/api/analyze", data={"text": "There is a dog. There is a cat."}, files={"image": ("x.png", png())})
    body = r.json()
    assert r.status_code == 200
    assert [c["verdict"] for c in body["claims"]] == ["SUPPORTED", "CONTRADICTED"]
    assert body["repaired"]["text"] == "There is a dog."
    assert body["claims"][0]["evidence"][0]["detections"][0]["box"] == [0.1, 0.1, 0.5, 0.5]


def test_every_sample_exists_and_can_be_analysed(models):
    samples = client.get("/api/samples").json()
    assert samples
    for s in samples:
        assert client.get(f"/samples/{s['file']}").status_code == 200
        assert client.post("/api/analyze", data={"text": s["response"], "sample": s["file"]}).status_code == 200


@pytest.mark.parametrize("sample", [None, "../../README.md", "nope.jpg"])
def test_an_image_is_required(models, sample):
    data = {"text": "There is a dog."} | ({"sample": sample} if sample else {})
    assert client.post("/api/analyze", data=data).status_code == 400


def test_bad_uploads_are_rejected(models, monkeypatch):
    post = lambda data: client.post("/api/analyze", data={"text": "There is a dog."}, files={"image": ("x.png", data)}).status_code  # noqa: E731
    assert post(b"not an image") == 400
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 10)
    assert post(png()) == 413


def test_text_is_required_and_bounded(models):
    for text in ("", "x" * 3000):
        assert client.post("/api/analyze", data={"text": text, "sample": "bus.jpg"}).status_code == 422


def test_missing_models_are_reported(monkeypatch):
    """Regression: the API used to answer with invented scores."""
    def unavailable():
        raise ModelUnavailableError("Could not load the clip model")
    monkeypatch.setattr("visionguard.pipeline.orchestrator.get_registry", unavailable)
    r = client.post("/api/analyze", data={"text": "There is a dog."}, files={"image": ("x.png", png())})
    assert r.status_code == 503 and "clip" in r.json()["detail"]


def test_dashboard_and_health():
    assert "VisionGuard" in client.get("/").text
    assert client.get("/api/health").json()["status"] == "ok"


def test_adversarial():
    body = client.post("/api/adversarial", json={"text": "The car is red."}).json()
    assert "attribute_swap" in {p["operator"] for p in body}
