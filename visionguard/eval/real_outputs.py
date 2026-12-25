"""
The test on real model output. SmolVLM described 100 photos that are not in COCO, and a
person marks each claim in its descriptions true or false.

  record    run VisionGuard on every description and save the raw model outputs (needs weights and photos)
  label     a local page for marking the claims; it never shows a verdict, so labels stay independent
  evaluate  compare the verdicts with the labels (needs only the recording)

Photos come in random order, so the ones labelled so far are always a random sample. The
first NUM_DEV are for improving the parser and are not part of the test. Descriptions are long,
so a few random claims are labelled per photo: many photos say more than many claims about few.
"""

import gzip
import json
import random
from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np

from visionguard import config
from visionguard.eval import benchmark
from visionguard.pipeline.claim_extractor import ClaimExtractor
from visionguard.pipeline.evidence_router import ROUTES
from visionguard.pipeline.image_context import ImageContext
from visionguard.pipeline.orchestrator import VisionGuard
from visionguard.schemas import Verdict

NUM_DEV, CLAIMS_PER_PHOTO = 30, 4
LABELS = ("true", "false", "unclear", "garbled")       # garbled: the parser misread the sentence


def _file(name: str):
    return config.REAL_OUTPUTS_DIR / name


def load_responses(split: str = "test") -> Dict[str, str]:
    responses = list(json.loads(_file("responses.json").read_text())["responses"].items())
    return dict(responses[:NUM_DEV] if split == "dev" else responses[NUM_DEV:])


def load_labels() -> Dict[str, Dict[str, str]]:
    """photo -> claim text -> label"""
    return json.loads(_file("labels.json").read_text()) if _file("labels.json").exists() else {}


def checkable_claims(text: str) -> List[str]:
    return list(dict.fromkeys(c.text for c in ClaimExtractor().extract_claims(text) if ROUTES[c.type]))


def items() -> List[Dict]:
    """What there is to label: each description with a random few of its claims, in the order of the text."""
    out = []
    for name, text in load_responses().items():
        claims = checkable_claims(text)
        if not claims:
            continue
        chosen = random.Random(name).sample(range(len(claims)), min(CLAIMS_PER_PHOTO, len(claims)))
        out.append({"photo": name, "response": text, "claims": [claims[i] for i in sorted(chosen)]})
    return out


def record() -> None:
    from PIL import Image

    from visionguard.models.registry import get_registry

    models = get_registry()
    guard, outputs = VisionGuard(models=models), {}
    for i, item in enumerate(items()):
        ctx = ImageContext(Image.open(config.REAL_OUTPUTS_IMAGES_DIR / item["photo"]), models)
        guard.verify_text(item["response"], ctx)
        for claim in item["claims"]:
            benchmark.clip_similarity(ctx, claim)
            benchmark.sentence_judge(ctx, claim)
        outputs[item["photo"]] = ctx.outputs
        if i % 25 == 24:
            print(f"real outputs: {i + 1} photos", flush=True)
    benchmark.save_recording(_file("model_outputs.json.gz"), {"device": models.device, "images": outputs})


def evaluate() -> Dict:
    labels, everything = load_labels(), items()
    done = [i for i in everything if set(i["claims"]) <= set(labels.get(i["photo"], {}))]
    with gzip.open(_file("model_outputs.json.gz"), "rt") as f:
        recording = json.load(f)["images"]
    guard = VisionGuard(models=recording)       # never called: every output is on file
    rows, marks = [], Counter()
    for item in done:
        name = item["photo"]
        ctx = ImageContext(None, None, recording[name])
        by_text = {r.claim.text: r for r in guard.verify_text(item["response"], ctx)}
        for text in item["claims"]:
            label = labels[name][text]
            marks[label] += 1
            if label in ("true", "false"):
                rows.append((name, by_text[text], label == "true", benchmark.clip_similarity(ctx, text), benchmark.sentence_judge(ctx, text)))
    truth = np.array([r[2] for r in rows])
    if truth.all() or not truth.any():
        raise SystemExit("Label some claims first, true and false ones: python run.py label")

    dev = benchmark.Replay("dev")
    methods = {
        "CLIP similarity": benchmark._platt(dev.baseline(benchmark.clip_similarity), dev.truth, np.array([r[3] for r in rows])),
        "ViLT judging the sentence": benchmark._platt(dev.baseline(benchmark.sentence_judge), dev.truth, np.array([r[4] for r in rows])),
        "VisionGuard": np.array([r[1].probability for r in rows]),
    }
    flagged = np.array([r[1].verdict == Verdict.CONTRADICTED for r in rows])
    by_type = defaultdict(list)
    for r, f in zip(rows, flagged.tolist()):
        by_type[r[1].claim.type.value].append((r[2], f))
    resamples = benchmark._resamples(np.array([r[0] for r in rows]), benchmark.BOOTSTRAPS)

    def interval(metric):
        return [round(float(v), 4) for v in np.nanpercentile([metric(i) for i in resamples], [2.5, 97.5])]

    def share(of, among):
        """Share of the claims in `among` that are also in `of`; nan when a resample has none."""
        def metric(i):
            return (of[i] & among[i]).sum() / among[i].sum() if among[i].any() else np.nan
        return {"value": round(float(metric(np.arange(len(truth)))), 4), "ci": interval(metric)}

    result = {
        "photos": len(done), "photos_total": len(everything), "labels": dict(marks), "claims": len(rows),
        "share_false": round(float((~truth).mean()), 4),
        "methods": {n: benchmark._summary(p, truth, resamples) for n, p in methods.items()},
        "false_claims_flagged": share(flagged, ~truth),
        "true_claims_flagged": share(flagged, truth),
        "flags_that_are_right": share(~truth, flagged),
        "by_type": {t: {"claims": len(v), "false": sum(not a for a, _ in v), "false_flagged": sum(f and not a for a, f in v),
                        "true_flagged": sum(f and a for a, f in v)} for t, v in sorted(by_type.items())},
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "real_outputs.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
