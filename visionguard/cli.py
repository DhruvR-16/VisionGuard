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
    """Fetch the benchmark photos listed in images.json from the COCO server."""
    import requests

    config.BENCHMARK_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    images = json.loads((config.BENCHMARK_DIR / "images.json").read_text())
    missing = [i for i in images if not (config.BENCHMARK_IMAGES_DIR / i["file_name"]).exists()]

    def fetch(image) -> None:
        response = requests.get(image["url"], timeout=30)
        response.raise_for_status()
        (config.BENCHMARK_IMAGES_DIR / image["file_name"]).write_bytes(response.content)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, missing))
    print(f"{len(images)} photos in {config.BENCHMARK_IMAGES_DIR} ({len(missing)} downloaded now)")


def record(args) -> None:
    from visionguard.eval import benchmark

    for split in ("dev", "test"):
        benchmark.record(split)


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
    commands.add_parser("download-data", help="download the 250 COCO photos of the benchmark (41 MB)").set_defaults(run=download_data)
    commands.add_parser("record", help="rerun all models on the benchmark photos").set_defaults(run=record)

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
