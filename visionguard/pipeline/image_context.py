"""
One image and everything the models said about it.

Verifiers reach the models only through this class. Outputs are kept by key, so no
question is asked twice, and saved outputs can stand in for the models: the evaluation
replays them through the unchanged pipeline without weights, a GPU or the photos.
"""

from typing import Any, Callable, Dict, List, Optional

from PIL import Image

from visionguard.schemas import Detection

MIN_OCR_WIDTH = 800       # Tesseract needs letters some 20-30 px tall


class ImageContext:
    def __init__(self, image: Optional[Image.Image], models, outputs: Optional[Dict[str, Any]] = None):
        self.image = image.convert("RGB") if image else None
        self.models = models
        self.outputs = {} if outputs is None else outputs       # JSON-serialisable

    def remember(self, key: str, compute: Callable[[], Any]) -> Any:
        if key not in self.outputs:
            if self.models is None:
                raise KeyError(f"No recorded model output for '{key}'")
            self.outputs[key] = compute()
        return self.outputs[key]

    def detect(self, phrase: str) -> List[Detection]:
        """Boxes for a free-text phrase, most confident first."""
        found = self.remember(f"detect|{phrase}", lambda: [[d.confidence, d.box] for d in self.models.detect(self.image, phrase)])
        return [Detection(label=phrase, confidence=c, box=b) for c, b in found]

    def answer(self, question: str) -> Dict[str, float]:
        """Scores of the answers the VQA model considers."""
        return self.remember(f"answer|{question}", lambda: self.models.answer(self.image, question))

    def match_text(self, texts: List[str], box: Optional[List[float]] = None) -> List[float]:
        """CLIP probability of each caption against the others, for the whole image or one region."""
        return self.remember(f"match|{box}|{'|'.join(texts)}", lambda: self.models.match_text(self.crop(box) if box else self.image, texts))

    def read_text(self, box: Optional[List[float]] = None) -> List[Detection]:
        """Words in the image or in one region, which is enlarged if small."""
        def compute():
            image = self.crop(box) if box else self.image
            if image.width < MIN_OCR_WIDTH:
                image = image.resize((MIN_OCR_WIDTH, round(image.height * MIN_OCR_WIDTH / image.width)), Image.LANCZOS)
            return [[d.label, d.confidence, d.box] for d in self.models.read_text(image)]
        return [Detection(label=t, confidence=c, box=b) for t, c, b in self.remember(f"read|{box}", compute)]

    def crop(self, box: List[float], padding: float = 0.05) -> Image.Image:
        w, h = self.image.size
        pad_x, pad_y = padding * (box[2] - box[0]), padding * (box[3] - box[1])
        x1, y1 = int(max(0.0, box[0] - pad_x) * w), int(max(0.0, box[1] - pad_y) * h)
        x2, y2 = int(min(1.0, box[2] + pad_x) * w), int(min(1.0, box[3] + pad_y) * h)
        return self.image.crop((x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)))
