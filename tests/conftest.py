"""A stand-in for the model registry, so tests run offline in seconds and control exactly what the 'models' see."""

import pytest
from PIL import Image

from visionguard.pipeline.image_context import ImageContext
from visionguard.schemas import Detection


class FakeModels:
    def __init__(self, boxes=None, answers=None, captions=None, words=None):
        self.boxes = boxes or {}          # phrase -> [(confidence, box), ...]
        self.answers = answers or {}      # question -> {answer: score}
        self.captions = captions or {}    # substring -> CLIP weight
        self.words = words or []          # [(text, confidence), ...]
        self.calls = []

    def detect(self, image, phrase):
        self.calls.append(("detect", phrase))
        return [Detection(label=phrase, confidence=c, box=b) for c, b in self.boxes.get(phrase, [])]

    def answer(self, image, question):
        self.calls.append(("answer", question))
        return self.answers.get(question, {})

    def match_text(self, image, texts):
        weights = [next((w for s, w in self.captions.items() if s in t), 0.01) for t in texts]
        return [w / sum(weights) for w in weights]

    def read_text(self, image):
        return [Detection(label=t, confidence=c, box=[0, 0, 1, 1]) for t, c in self.words]


@pytest.fixture
def context():
    def make(**kwargs):
        return ImageContext(Image.new("RGB", (200, 100)), FakeModels(**kwargs))
    return make
