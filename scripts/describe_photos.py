#!/usr/bin/env python3
"""
Let a real vision-language model describe the photos in data/real_outputs/photos.json.

    python scripts/describe_photos.py

Writes data/real_outputs/responses.json. Decoding is greedy and the prompt is the one common in
work on hallucination, so nothing here was tuned to make the test easier or harder.
"""

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from visionguard import config  # noqa: E402

MODEL, REVISION = "HuggingFaceTB/SmolVLM-500M-Instruct", "753c1752602b5e739af7a7fa6947a635051897a3"
PROMPT = "Please describe this image in detail."
MAX_NEW_TOKENS = 160
IMAGE_SIZE = 1024       # the photos' own size; the default first enlarges them to 2048


def whole_sentences(text: str) -> str:
    """Drop a last sentence that the token limit cut off."""
    end = max(text.rfind(mark) for mark in ".!?")
    return text[:end + 1].strip() if end >= 0 else text.strip()


def main():
    device = config.get_device()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, size={"longest_edge": IMAGE_SIZE})
    model = AutoModelForVision2Seq.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32 if device == "cpu" else torch.float16)
    model = model.to(device).eval()
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(chat, add_generation_prompt=True)

    responses = {}
    for i, photo in enumerate(json.loads((config.REAL_OUTPUTS_DIR / "photos.json").read_text())):
        image = Image.open(config.REAL_OUTPUTS_IMAGES_DIR / photo["file_name"]).convert("RGB")
        inputs = processor(text=prompt, images=[image], return_tensors="pt").to(device, model.dtype)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        text = processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        responses[photo["file_name"]] = whole_sentences(text)
        print(f"{i + 1}. {responses[photo['file_name']]}", flush=True)

    out = {"model": MODEL, "revision": REVISION, "prompt": PROMPT, "max_new_tokens": MAX_NEW_TOKENS, "image_size": IMAGE_SIZE, "responses": responses}
    (config.REAL_OUTPUTS_DIR / "responses.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
