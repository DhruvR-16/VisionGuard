"""
Lazy loading and inference for the four pretrained backends:
YOLO-World (open-vocabulary detection), CLIP (image-text matching), ViLT (visual
question answering) and Tesseract (OCR).

A backend that cannot load raises ModelUnavailableError. It never substitutes a
default score: a made-up 0.5 is indistinguishable from evidence further down.

Inputs are padded to fixed shapes. Apple's Metal backend compiles a new graph for each
new shape, which otherwise costs far more than inference itself.
"""

import threading
from functools import lru_cache
from typing import Any, Dict, List

import torch
from PIL import Image

from visionguard import config
from visionguard.schemas import Detection

DETECTION_FLOOR = 0.05   # keep weak boxes; verifiers decide what they are worth
VILT_MAX_TOKENS = 40


class ModelUnavailableError(RuntimeError):
    """A pretrained backend could not be loaded."""


class _ClipTextEncoder:
    """
    Gives YOLO-World its text embeddings from the CLIP model we already hold.

    Ultralytics otherwise installs OpenAI's `clip` package from GitHub and downloads a
    second copy of the same ViT-B/32 weights (354 MB).
    """

    def __init__(self, model, tokenizer, device: str):
        self.model, self.tokenizer, self.device = model, tokenizer, device

    def tokenize(self, texts: List[str]) -> torch.Tensor:
        return self.tokenizer(texts, padding="max_length", return_tensors="pt").input_ids.to(self.device)

    @torch.no_grad()
    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        # Attend up to and including the end-of-text token, which is also the largest token id.
        eot = tokens.argmax(dim=-1, keepdim=True)
        mask = (torch.arange(tokens.shape[1], device=tokens.device)[None] <= eot).long()
        features = self.model.get_text_features(input_ids=tokens, attention_mask=mask)
        return features / features.norm(p=2, dim=-1, keepdim=True)


class ModelRegistry:
    """Loads each model on first use. Calls are serialised because YOLO-World is stateful."""

    def __init__(self):
        self.device = config.get_device()
        self._lock = threading.RLock()
        self._models: Dict[str, Any] = {}

    def _get(self, name: str):
        if name not in self._models:
            try:
                self._models[name] = getattr(self, f"_load_{name}")()
            except Exception as e:
                raise ModelUnavailableError(f"Could not load the {name} model: {e}") from e
        return self._models[name]

    def _load_clip(self):
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(config.CLIP_MODEL, use_safetensors=False).to(self.device).eval()
        return model, CLIPProcessor.from_pretrained(config.CLIP_MODEL)

    def _load_vqa(self):
        from transformers import ViltForQuestionAnswering, ViltProcessor

        model = ViltForQuestionAnswering.from_pretrained(config.VQA_MODEL, use_safetensors=False)
        return model.to(self.device).eval(), ViltProcessor.from_pretrained(config.VQA_MODEL)

    def _load_detector(self):
        from ultralytics import YOLOWorld

        clip, processor = self._get("clip")
        detector = YOLOWorld(str(config.DETECTOR_WEIGHTS))
        detector.to(self.device)
        detector.model.clip_model = _ClipTextEncoder(clip, processor.tokenizer, self.device)
        return detector

    def detect(self, image: Image.Image, phrase: str) -> List[Detection]:
        """Boxes matching a free-text phrase, most confident first."""
        with self._lock:
            detector = self._get("detector")
            detector.set_classes([phrase])
            result = detector.predict(image, conf=DETECTION_FLOOR, iou=0.5, rect=False, device=self.device, verbose=False)[0]
        boxes = result.boxes
        found = [
            Detection(label=phrase, confidence=round(float(c), 4), box=[round(float(v), 4) for v in xyxyn])
            for c, xyxyn in zip(boxes.conf.cpu(), boxes.xyxyn.cpu())
        ]
        return sorted(found, key=lambda d: -d.confidence)

    @torch.no_grad()
    def match_text(self, image: Image.Image, texts: List[str]) -> List[float]:
        """CLIP probability of each caption, relative to the other captions given."""
        return torch.tensor(self.clip_logits(image, texts)).softmax(dim=0).tolist()

    @torch.no_grad()
    def clip_logits(self, image: Image.Image, texts: List[str]) -> List[float]:
        with self._lock:
            model, processor = self._get("clip")
            inputs = processor(text=texts, images=image, return_tensors="pt", padding="max_length", truncation=True).to(self.device)
            return model(**inputs).logits_per_image[0].cpu().tolist()

    @torch.no_grad()
    def answer(self, image: Image.Image, question: str) -> Dict[str, float]:
        """ViLT's scores for the answers it gives any credence. They are independent sigmoids, as it was trained."""
        with self._lock:
            model, processor = self._get("vqa")
            inputs = processor(image, question, return_tensors="pt", padding="max_length", truncation=True, max_length=VILT_MAX_TOKENS)
            scores = model(**inputs.to(self.device)).logits[0].sigmoid().cpu().tolist()
        return {model.config.id2label[i]: round(s, 5) for i, s in enumerate(scores) if s > 1e-3}

    def read_text(self, image: Image.Image) -> List[Detection]:
        """Words found by Tesseract."""
        try:
            import pytesseract

            data = pytesseract.image_to_data(image, config="--psm 11", output_type=pytesseract.Output.DICT)
        except (ImportError, OSError) as e:   # TesseractNotFoundError is an OSError
            raise ModelUnavailableError(f"Tesseract OCR is not available: {e}") from e
        w, h = image.size
        return [
            Detection(label=t.strip(), confidence=float(c) / 100,
                      box=[x / w, y / h, (x + bw) / w, (y + bh) / h])
            for t, c, x, y, bw, bh in zip(data["text"], data["conf"], data["left"], data["top"], data["width"], data["height"])
            if t.strip() and float(c) > 0
        ]


@lru_cache(maxsize=1)
def get_registry() -> ModelRegistry:
    return ModelRegistry()
