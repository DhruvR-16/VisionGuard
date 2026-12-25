"""Command line interface."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from visionguard import __version__, config

MARKS = {"SUPPORTED": "✓", "CONTRADICTED": "✗", "INSUFFICIENT_EVIDENCE": "?", "OUT_OF_SCOPE": "–"}


def analyze(args) -> None:
    from visionguard.pipeline.orchestrator import VisionGuard

    result = VisionGuard(fusion_mode=args.fusion).analyze(args.image, args.text)
    if args.json:
        print(result.model_dump_json(indent=2))
        return
    for r in result.claims:
        p = "    " if r.probability is None else f"{r.probability:.2f}"
        print(f"{MARKS[r.verdict.value]} {p}  {r.claim.text}\n          {r.explanation}")
    print(f"\nResponse: {result.verdict.value}")
    if result.repaired:
        print(f"Repaired: {result.repaired.text or '(nothing left)'}")


def download_data(args) -> None:
    """Fetch the photos listed in the two manifests from the hosts of COCO and Open Images."""
    import requests

    def fetch(job) -> None:
        url, path = job
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        path.write_bytes(response.content)

    for manifest, folder in ((config.BENCHMARK_DIR / "images.json", config.BENCHMARK_IMAGES_DIR),
                             (config.REAL_OUTPUTS_DIR / "photos.json", config.REAL_OUTPUTS_IMAGES_DIR)):
        folder.mkdir(parents=True, exist_ok=True)
        photos = json.loads(manifest.read_text())
        missing = [(p["url"], folder / p["file_name"]) for p in photos if not (folder / p["file_name"]).exists()]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(fetch, missing))
        print(f"{len(photos)} photos in {folder} ({len(missing)} downloaded now)")


def record(args) -> None:
    from visionguard.eval import benchmark, real_outputs

    for split in ("dev", "test"):
        benchmark.record(split)
    real_outputs.record()


def calibrate(args) -> None:
    from visionguard.eval import benchmark

    print(json.dumps(benchmark.calibrate(), indent=2))


def evaluate(args) -> None:
    from visionguard.eval import benchmark

    result = benchmark.evaluate(args.split)
    print(f"{result['claims']} claims about {result['photos']} photos ({args.split} split)\n")
    print(f"{'':32}{'accuracy':>10}{'95% CI':>16}{'AUROC':>8}{'ECE':>7}")
    for name, m in {**result["methods"], **result["ablations"]}.items():
        low, high = m["accuracy_ci"]
        print(f"{name:32}{m['accuracy']:>10.3f}{f'{low:.3f}-{high:.3f}':>16}{m['auroc']:>8.3f}{m['calibration_error']:>7.3f}")
    print(f"\nEverything else is in {config.RESULTS_DIR / (args.split + '.json')}")


def label(args) -> None:
    import uvicorn

    print(f"Open http://127.0.0.1:{args.port}")
    uvicorn.run("visionguard.eval.labelling:app", host="127.0.0.1", port=args.port, log_level="warning")


def evaluate_real(args) -> None:
    from visionguard.eval import real_outputs

    r = real_outputs.evaluate()
    print(f"{r['claims']} claims from {r['photos']} of {r['photos_total']} descriptions; {r['share_false']:.0%} are false. Labels: {r['labels']}\n")
    for name, m in r["methods"].items():
        print(f"{name:32}AUROC {m['auroc']:.3f} ({m['auroc_ci'][0]:.3f}-{m['auroc_ci'][1]:.3f})")
    print()
    for name in ("false_claims_flagged", "true_claims_flagged", "flags_that_are_right"):
        print(f"{name.replace('_', ' '):32}{r[name]['value']:.0%} ({r[name]['ci'][0]:.0%}-{r[name]['ci'][1]:.0%})")
    print(f"\nEverything else is in {config.RESULTS_DIR / 'real_outputs.json'}")


def adversarial(args) -> None:
    from visionguard.eval.adversarial import perturb

    for p in perturb(args.text, args.seed):
        print(f"{p['operator']:20}{p['perturbed']}")


def serve(args) -> None:
    import uvicorn

    uvicorn.run("visionguard.api.main:app", host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="visionguard", description="Claim-level hallucination detection for vision-language models.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("analyze", help="check a response against an image and repair it")
    p.add_argument("--image", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--fusion", choices=["calibrated", "uniform", "single"], default="calibrated")
    p.add_argument("--json", action="store_true", help="print the full result with all evidence")
    p.set_defaults(run=analyze)

    p = commands.add_parser("serve", help="start the API and dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=serve)

    p = commands.add_parser("evaluate", help="score all methods from the recorded model outputs (no models needed)")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.set_defaults(run=evaluate)

    commands.add_parser("calibrate", help="refit the fusion weights on the dev split").set_defaults(run=calibrate)
    commands.add_parser("download-data", help="download the COCO and Open Images photos").set_defaults(run=download_data)
    commands.add_parser("record", help="rerun all models on all photos").set_defaults(run=record)

    p = commands.add_parser("label", help="mark the claims of a real model true or false, in the browser")
    p.add_argument("--port", type=int, default=8001)
    p.set_defaults(run=label)
    commands.add_parser("evaluate-real", help="score VisionGuard on the claims labelled so far").set_defaults(run=evaluate_real)

    p = commands.add_parser("adversarial", help="generate false variants of a claim")
    p.add_argument("--text", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=adversarial)

    args = parser.parse_args()
    if args.command == "analyze":
        from visionguard.models import ModelUnavailableError
        try:
            args.run(args)
        except ModelUnavailableError as e:
            sys.exit(f"error: {e}")
    else:
        args.run(args)


if __name__ == "__main__":
    main()
