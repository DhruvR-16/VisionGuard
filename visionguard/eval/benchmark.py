"""
The benchmark, in three steps:

  record     run the models on every photo and save their raw outputs (minutes, needs weights and photos)
  calibrate  fit the fusion weights on the dev split                   (seconds, needs only the recordings)
  evaluate   score all methods on the test split                       (seconds, needs only the recordings)

Evaluation replays the recordings through the same VisionGuard class the API uses, so
the numbers describe the shipped code rather than a separate reimplementation.
"""

import gzip
import json
import random
import time
from collections import defaultdict
from typing import Callable, Dict, List

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline

from visionguard import config
from visionguard.pipeline.dependency_graph import propagate
from visionguard.pipeline.evidence_fusion import load_calibration
from visionguard.pipeline.image_context import ImageContext
from visionguard.pipeline.orchestrator import VisionGuard
from visionguard.schemas import ClaimResult, Verdict

SEED = 7
BOOTSTRAPS = 2000
CLAIMS_FILE = config.BENCHMARK_DIR / "claims.jsonl"
IMAGES_FILE = config.BENCHMARK_DIR / "images.json"


# ---------------------------------------------------------------- data

def load_claims(split: str) -> List[Dict]:
    with open(CLAIMS_FILE) as f:
        return [c for c in map(json.loads, f) if c["split"] == split]


def load_captions(split: str) -> Dict[str, str]:
    """One human-written caption per photo."""
    return {im["file_name"]: im["caption"] for im in json.loads(IMAGES_FILE.read_text()) if im["split"] == split}


def _recording_file(split: str):
    return config.BENCHMARK_DIR / f"model_outputs_{split}.json.gz"


def load_recording(split: str) -> Dict:
    with gzip.open(_recording_file(split), "rt") as f:
        return json.load(f)


def save_recording(path, payload: Dict) -> None:
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:       # no timestamp: same outputs, same file
        f.write(json.dumps(payload, separators=(",", ":")).encode())


# ---------------------------------------------------------------- baselines that read the raw sentence

def clip_similarity(ctx: ImageContext, text: str) -> float:
    return ctx.remember(f"similarity|{text}", lambda: ctx.models.clip_logits(ctx.image, [text])[0]) / 10   # roughly unit scale


def sentence_judge(ctx: ImageContext, text: str) -> float:
    scores = ctx.answer(f"Is it true that {text[0].lower()}{text[1:].rstrip('.')}?")
    return scores.get("yes", 0.0) - scores.get("no", 0.0)


# ---------------------------------------------------------------- record

def record(split: str) -> None:
    """Outputs already on file are kept, so after a change to the parser only new questions reach the models."""
    from PIL import Image

    from visionguard.models.registry import get_registry

    models = get_registry()
    guard = VisionGuard(models=models, fusion_mode="uniform")
    known = load_recording(split)["images"] if _recording_file(split).exists() else {}
    claims = defaultdict(list)
    for c in load_claims(split):
        claims[c["image"]].append(c["claim"])
    outputs, seconds = {}, []
    for i, (name, caption) in enumerate(load_captions(split).items()):
        image = Image.open(config.BENCHMARK_IMAGES_DIR / name)
        cold = ImageContext(image, models)
        start = time.perf_counter()
        guard.analyze_in(cold, caption)
        seconds.append(round(time.perf_counter() - start, 3))
        ctx = ImageContext(image, models, {**known.get(name, {}), **cold.outputs})
        for text in claims[name]:
            guard.verify_text(text, ctx)
            clip_similarity(ctx, text)
            sentence_judge(ctx, text)
        outputs[name] = ctx.outputs
        if i % 25 == 24:
            print(f"{split}: {i + 1} photos", flush=True)
    save_recording(_recording_file(split), {"device": models.device, "caption_seconds": seconds, "images": outputs})


# ---------------------------------------------------------------- replay

class Replay:
    """The benchmark claims of one split, with the pipeline's evidence for each."""

    def __init__(self, split: str):
        recording = load_recording(split)
        self.claims = load_claims(split)
        self.contexts = {name: ImageContext(None, None, outputs) for name, outputs in recording["images"].items()}
        self.caption_seconds, self.device = recording["caption_seconds"], recording["device"]
        self.truth = np.array([c["label"] == "SUPPORTED" for c in self.claims])
        self.groups = np.array([c["image"] for c in self.claims])
        guard = VisionGuard(models=self, fusion_mode="uniform")
        self.main = [self._main(guard.verify_text(c["claim"], self.contexts[c["image"]]), c) for c in self.claims]

    @staticmethod
    def _main(results: List[ClaimResult], c: Dict) -> ClaimResult:
        """The claim a benchmark sentence is about, as opposed to the existence claims it implies."""
        return [r for r in results if r.claim.type.value == c["claim_type"] and r.claim.polarity.value == c["polarity"]][-1]

    def baseline(self, score: Callable) -> np.ndarray:
        return np.array([score(self.contexts[c["image"]], c["claim"]) for c in self.claims])

    def pipeline(self, mode: str = "calibrated", dependencies: bool = True) -> np.ndarray:
        guard, out = VisionGuard(models=self, fusion_mode=mode), []
        for c in self.claims:
            ctx = self.contexts[c["image"]]
            results = [guard.verify_claim(a, ctx) for a in guard.extractor.extract_claims(c["claim"])]
            if dependencies:
                propagate(results)
            out.append(self._main(results, c).probability)
        return np.array(out)


# ---------------------------------------------------------------- calibrate

def _fit(x: np.ndarray, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=1000).fit(x, y)


def _fit_weights(x: np.ndarray, y: np.ndarray):
    """(bias, weights), where a verifier whose weight comes out negative, which can only be noise, is left out."""
    model = _fit(x, y)
    model = _fit(x * (model.coef_[0] > 0), y)
    return round(float(model.intercept_[0]), 4), [round(float(w), 4) for w in model.coef_[0]]


def _platt(dev_score: np.ndarray, dev_truth: np.ndarray, test_score: np.ndarray) -> np.ndarray:
    return _fit(dev_score[:, None], dev_truth).predict_proba(test_score[:, None])[:, 1]


def _training_rows(dev: Replay):
    """Positive claims only: a negated claim repeats the evidence of its positive twin."""
    rows = [(r, t) for r, t, c in zip(dev.main, dev.truth, dev.claims) if c["polarity"] == "positive"]
    by_type = defaultdict(list)
    for result, truth in rows:
        by_type[result.claim.type.value].append(([e.net for e in result.evidence], truth))
    return by_type


def calibrate() -> Dict:
    dev = Replay("dev")
    by_type = _training_rows(dev)
    sources = {r.claim.type.value: [e.source for e in r.evidence] for r in dev.main}
    types = {}
    for name, rows in sorted(by_type.items()):
        bias, weights = _fit_weights(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))
        types[name] = {"n": len(rows), "bias": bias, "weights": dict(zip(sources[name], weights))}
    everything = [r for rows in by_type.values() for r in rows]
    bias, weights = _fit_weights(np.array([r[0] for r in everything]), np.array([r[1] for r in everything]))
    result = {
        "fitted_on": "positive claims of the dev split, L2 logistic regression (C=1)",
        "types": types,
        "pooled": {"n": len(everything), "bias": bias, "specialist": weights[0], "vqa": weights[1]},      # for types without dev data
    }
    config.CALIBRATION_FILE.write_text(json.dumps(result, indent=2) + "\n")
    load_calibration.cache_clear()
    return result


def _one_verifier(dev: Replay, test: Replay, index: int) -> np.ndarray:
    """One verifier alone, calibrated per claim type exactly as fusion is."""
    models = {name: _fit(np.array([[r[0][index]] for r in rows]), np.array([r[1] for r in rows]))
              for name, rows in _training_rows(dev).items()}
    out = []
    for r in test.main:
        p = models[r.claim.type.value].predict_proba([[r.evidence[index].net]])[0, 1]
        out.append(1 - p if r.claim.polarity.value == "negative" else p)
    return np.array(out)


def _blind(dev: Replay, test: Replay) -> np.ndarray:
    """Never sees the image: whatever it scores above chance is a give-away in the wording of the claims."""
    model = make_pipeline(CountVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
    model.fit([c["claim"] for c in dev.claims], dev.truth)
    return model.predict_proba([c["claim"] for c in test.claims])[:, 1]


# ---------------------------------------------------------------- metrics

def _accuracy(p, y):
    return float(((p >= 0.5) == y).mean())


def _calibration_error(p, y, bins=10):
    index = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((index == b).mean() * abs(p[index == b].mean() - y[index == b].mean()) for b in range(bins) if (index == b).any()))


def _summary(p: np.ndarray, y: np.ndarray, resamples: List[np.ndarray]) -> Dict:
    def interval(metric):
        values = [metric(p[i], y[i]) for i in resamples if y[i].any() and not y[i].all()]
        return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]
    return {
        "n": len(y), "accuracy": round(_accuracy(p, y), 4), "accuracy_ci": interval(_accuracy),
        "auroc": round(float(roc_auc_score(y, p)), 4), "auroc_ci": interval(lambda a, b: roc_auc_score(b, a)),
        "hallucination_f1": round(float(f1_score(~y, p < 0.5)), 4),
        "calibration_error": round(_calibration_error(p, y), 4), "brier": round(float(((p - y) ** 2).mean()), 4),
    }


def _resamples(groups: np.ndarray, n: int) -> List[np.ndarray]:
    """Bootstrap whole photos, because claims about the same photo are not independent."""
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    return [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(n)]


def _risk_coverage(p: np.ndarray, y: np.ndarray) -> List[Dict]:
    """Accuracy when answering only the most confident share of claims."""
    order = np.argsort(-np.abs(p - 0.5), kind="stable")
    correct = ((p >= 0.5) == y)[order]
    return [{"coverage": c / 20, "accuracy": round(float(correct[:max(1, round(len(y) * c / 20))].mean()), 4)} for c in range(1, 21)]


# ---------------------------------------------------------------- whole responses

def _responses(test: Replay) -> List[Dict]:
    """For each photo, three true benchmark claims, with and without one false claim slipped in."""
    rng, by_image, out = random.Random(SEED), defaultdict(list), []
    for c in test.claims:
        by_image[c["image"]].append(c)
    for name, claims in by_image.items():
        true = [c["claim"] for c in claims if c["label"] == "SUPPORTED" and c["polarity"] == "positive"]
        false = [c for c in claims if c["label"] == "CONTRADICTED" and c["polarity"] == "positive"]
        if len(true) < 3 or not false:
            continue
        true, injected = rng.sample(true, 3), rng.choice(false)
        corrupted = list(true)
        corrupted.insert(rng.randrange(4), injected["claim"])
        out.append({"image": name, "true": true, "injected": injected["claim"], "corrupted": corrupted})
    return out


def _evaluate_responses(test: Replay) -> Dict:
    guard, rows = VisionGuard(models=test), _responses(test)
    p_clean, p_corrupted, removed, kept, total, verified = [], [], 0, 0, 0, 0
    for r in rows:
        ctx = test.contexts[r["image"]]
        p_clean.append(guard.analyze_in(ctx, " ".join(r["true"])).probability)
        result = guard.analyze_in(ctx, " ".join(r["corrupted"]))
        p_corrupted.append(result.probability)
        text = result.repaired.text if result.repaired else result.response_text
        removed += r["injected"] not in text
        kept += sum(t in text for t in r["true"])
        total += len(r["true"])
        verified += bool(result.repaired and result.repaired.reverified_verdict == Verdict.SUPPORTED)
    y = np.array([True] * len(rows) + [False] * len(rows))
    return {
        "responses": len(rows), "detection_auroc": round(float(roc_auc_score(y, np.array(p_clean + p_corrupted))), 4),
        "false_claims_removed": round(removed / len(rows), 4), "true_claims_kept": round(kept / total, 4),
        "clean_responses_flagged": round(float(np.mean([p <= config.CONTRADICT_THRESHOLD for p in p_clean])), 4),
    }


def _evaluate_captions(test: Replay, split: str) -> Dict:
    """Human captions should be true, so contradicted claims in them are false alarms (or parser errors)."""
    guard, counts, by_type = VisionGuard(models=test), defaultdict(int), defaultdict(lambda: [0, 0])
    for name, caption in load_captions(split).items():
        for r in guard.verify_text(caption, test.contexts[name]):
            counts[r.verdict.value] += 1
            by_type[r.claim.type.value][0] += r.verdict == Verdict.CONTRADICTED
            by_type[r.claim.type.value][1] += 1
    total = sum(counts.values())
    return {"claims": total, "verdicts": dict(counts), "contradicted_rate": round(counts["CONTRADICTED"] / total, 4),
            "contradicted_by_type": {k: {"contradicted": a, "claims": n} for k, (a, n) in sorted(by_type.items())}}


# ---------------------------------------------------------------- evaluate

def evaluate(split: str = "test") -> Dict:
    dev, test = Replay("dev"), Replay(split)
    y = test.truth
    methods = {
        "Text only (blind)": _blind(dev, test),
        "CLIP similarity": _platt(dev.baseline(clip_similarity), dev.truth, test.baseline(clip_similarity)),
        "ViLT judging the sentence": _platt(dev.baseline(sentence_judge), dev.truth, test.baseline(sentence_judge)),
        "Specialists only": _one_verifier(dev, test, 0),
        "Structured VQA only": _one_verifier(dev, test, 1),
        "VisionGuard": test.pipeline(),
    }
    ablations = {
        "Equal weights": test.pipeline("uniform"),
        "Without dependency propagation": test.pipeline(dependencies=False),
    }
    resamples = _resamples(test.groups, BOOTSTRAPS)
    ours = methods["VisionGuard"]
    types = np.array([c["claim_type"] + (" (negated)" if c["polarity"] == "negative" else "") for c in test.claims])
    perturbations = np.array([c["perturbation"] or "" for c in test.claims])

    differences = {}
    for name, p in {**methods, **ablations}.items():
        if name != "VisionGuard":
            values = [_accuracy(ours[i], y[i]) - _accuracy(p[i], y[i]) for i in resamples]
            differences[name] = {"accuracy_gain": round(_accuracy(ours, y) - _accuracy(p, y), 4),
                                 "ci": [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]}

    decided = (ours >= config.SUPPORT_THRESHOLD) | (ours <= config.CONTRADICT_THRESHOLD)
    seconds = sorted(test.caption_seconds)
    result = {
        "split": split, "photos": len(set(test.groups)), "claims": len(y), "share_true": round(float(y.mean()), 4),
        "bootstrap": f"{BOOTSTRAPS} resamples of whole photos, 95% percentile intervals",
        "methods": {n: _summary(p, y, resamples) for n, p in methods.items()},
        "ablations": {n: _summary(p, y, resamples) for n, p in ablations.items()},
        "visionguard_minus": differences,
        "accuracy_by_type": {t: {"n": int((types == t).sum()), **{n: round(_accuracy(p[types == t], y[types == t]), 4) for n, p in methods.items()}}
                             for t in sorted(set(types))},
        "false_claims_caught": {k: {"n": int((perturbations == k).sum()), "recall": round(float((ours[perturbations == k] < 0.5).mean()), 4)}
                                for k in sorted(set(perturbations) - {""})},
        "with_abstention": {"answered": round(float(decided.mean()), 4), "accuracy_when_answered": round(_accuracy(ours[decided], y[decided]), 4)},
        "risk_coverage": {n: _risk_coverage(p, y) for n, p in methods.items()},
        "responses": _evaluate_responses(test),
        "human_captions": _evaluate_captions(test, split),
        "latency": {"device": test.device, "median_seconds_per_caption": seconds[len(seconds) // 2], "p95_seconds": seconds[int(len(seconds) * 0.95)]},
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / f"{split}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
