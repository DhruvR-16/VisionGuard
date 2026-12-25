"""FastAPI service: analyse a response against an image, and serve the dashboard."""

import io
import json
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from visionguard import __version__, config
from visionguard.eval.adversarial import perturb
from visionguard.models import ModelUnavailableError
from visionguard.pipeline.orchestrator import VisionGuard
from visionguard.schemas import AnalysisResult

MAX_TEXT = 2000

app = FastAPI(title="VisionGuard", version=__version__, description="Claim-level hallucination detection for vision-language models.")


def _samples() -> List[Dict[str, Any]]:
    return json.loads((config.SAMPLES_DIR / "samples.json").read_text())


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/api/samples")
def samples() -> List[Dict[str, Any]]:
    return _samples()


@app.get("/api/results")
def results() -> Dict[str, Any]:
    """The stored benchmark results; nothing is computed on request."""
    path = config.RESULTS_DIR / "test.json"
    if not path.exists():
        raise HTTPException(404, "No results yet. Run: python run.py evaluate")
    return json.loads(path.read_text())


def _open_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise HTTPException(400, "The file is not an image that can be read.") from e


@app.post("/api/analyze")
async def analyze(
    text: str = Form(min_length=1, max_length=MAX_TEXT),
    image: Optional[UploadFile] = File(None),
    sample: Optional[str] = Form(None),
) -> AnalysisResult:
    """Send either an image file or the name of a sample from /api/samples."""
    if image is not None:
        data = await image.read(config.MAX_UPLOAD_BYTES + 1)
        if len(data) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"Images are limited to {config.MAX_UPLOAD_BYTES // 2**20} MB.")
    elif sample in {s["file"] for s in _samples()}:       # a whitelist, so the name cannot escape the folder
        data = (config.SAMPLES_DIR / sample).read_bytes()
    else:
        raise HTTPException(400, "Provide an image, or the name of an existing sample.")
    try:
        return await run_in_threadpool(lambda: VisionGuard().analyze(_open_image(data), text))
    except ModelUnavailableError as e:
        raise HTTPException(503, str(e)) from e


class PerturbRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    seed: int = 0


@app.post("/api/adversarial")
def adversarial(request: PerturbRequest) -> List[Dict[str, str]]:
    return perturb(request.text, request.seed)


app.mount("/samples", StaticFiles(directory=config.SAMPLES_DIR), name="samples")
app.mount("/", StaticFiles(directory=config.PROJECT_ROOT / "visionguard" / "static", html=True), name="static")
