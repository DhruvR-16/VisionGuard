import json

import pytest
from fastapi.testclient import TestClient

from visionguard import config
from visionguard.eval import benchmark, real_outputs
from visionguard.eval.labelling import app

client = TestClient(app)
TEXT = "There is a dog. There is a cat. There is a car. There is a bus. There is a boat. There is a horse."
THINGS = ["dog", "cat", "car", "bus", "boat", "horse"]
PRESENT = {"dog", "car", "boat"}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Three test photos after the development photos, with models that see exactly the PRESENT things."""
    monkeypatch.setattr(config, "REAL_OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    names = [f"{i}.jpg" for i in range(real_outputs.NUM_DEV + 3)]
    (tmp_path / "responses.json").write_text(json.dumps({"responses": {n: TEXT for n in names}}))
    (tmp_path / "photos.json").write_text(json.dumps([{"file_name": n, "author": "A", "source": "S"} for n in names]))
    outputs = {}
    for thing in THINGS:
        there = thing in PRESENT
        outputs[f"detect|{thing}"] = [[0.9, [0.1, 0.1, 0.5, 0.5]]] if there else []
        outputs[f"answer|Is there a {thing} in the image?"] = {"yes": 0.99} if there else {"no": 0.99}
        outputs[f"answer|Is it true that there is a {thing}?"] = {"yes": 0.6}
        outputs[f"similarity|There is a {thing}."] = 20.0
    benchmark.save_recording(tmp_path / "model_outputs.json.gz", {"images": {n: outputs for n in names[real_outputs.NUM_DEV:]}})
    return tmp_path


def correct(claims):
    return {c: "true" if any(t in c for t in PRESENT) else "false" for c in claims}


def label_everything(change=lambda labels: labels):
    for item in real_outputs.items():
        assert client.post("/api/labels", json={"photo": item["photo"], "claims": change(correct(item["claims"]))}).status_code == 200


def test_the_page_never_shows_a_verdict_or_a_development_photo(folder):
    body = client.get("/api/items").json()
    assert len(body["items"]) == 3
    for item in body["items"]:
        assert set(item) == {"photo", "response", "claims", "author", "source"}
        assert int(item["photo"][:-4]) >= real_outputs.NUM_DEV
        assert len(item["claims"]) == real_outputs.CLAIMS_PER_PHOTO
    assert client.get("/").status_code == 200


def test_the_same_claims_are_asked_every_time(folder):
    assert real_outputs.items() == real_outputs.items()


def test_labels_are_kept_across_saves(folder):
    label_everything()
    assert len(real_outputs.load_labels()) == 3
    assert client.get("/api/items").json()["labels"] == real_outputs.load_labels()


@pytest.mark.parametrize("entry,status", [
    ({"photo": "../../etc/passwd", "claims": {}}, 404),
    ({"photo": f"{real_outputs.NUM_DEV}.jpg", "claims": {"There is a dog.": "maybe"}}, 422),
])
def test_bad_labels_are_refused(folder, entry, status):
    assert client.post("/api/labels", json=entry).status_code == status
    assert real_outputs.load_labels() == {}


def test_right_verdicts_score_perfectly(folder):
    label_everything()
    r = real_outputs.evaluate()
    assert r["photos"] == 3 and r["claims"] == 3 * real_outputs.CLAIMS_PER_PHOTO
    assert r["methods"]["VisionGuard"]["auroc"] == 1.0
    assert r["false_claims_flagged"]["value"] == 1.0 and r["true_claims_flagged"]["value"] == 0.0


def test_wrong_verdicts_score_zero(folder):
    """The score must follow the labels, not the model."""
    label_everything(lambda labels: {c: "false" if v == "true" else "true" for c, v in labels.items()})
    r = real_outputs.evaluate()
    assert r["methods"]["VisionGuard"]["auroc"] == 0.0
    assert r["false_claims_flagged"]["value"] == 0.0 and r["true_claims_flagged"]["value"] == 1.0


def test_garbled_claims_are_counted_but_not_scored(folder):
    def garble_one(labels):
        first = next(iter(labels))
        return {**labels, first: "garbled"}
    label_everything(garble_one)
    r = real_outputs.evaluate()
    assert r["labels"]["garbled"] == 3 and r["claims"] == 3 * (real_outputs.CLAIMS_PER_PHOTO - 1)


def test_unfinished_photos_are_left_out(folder):
    label_everything()
    labels = real_outputs.load_labels()
    labels[f"{real_outputs.NUM_DEV}.jpg"].popitem()
    (folder / "labels.json").write_text(json.dumps(labels))
    assert real_outputs.evaluate()["photos"] == 2


def test_scoring_needs_labels(folder):
    with pytest.raises(SystemExit, match="label"):
        real_outputs.evaluate()
