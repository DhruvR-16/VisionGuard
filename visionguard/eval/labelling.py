"""The labelling page. A separate app, so the public API has no endpoint that writes files."""

import json
import threading
from typing import Any, Dict, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from visionguard import config
from visionguard.eval import real_outputs

app = FastAPI(title="VisionGuard labelling")
_saving = threading.Lock()


class PhotoLabels(BaseModel):
    photo: str
    claims: Dict[str, Literal[real_outputs.LABELS]]


@app.get("/api/items")
def items() -> Dict[str, Any]:
    credits = {p["file_name"]: p for p in json.loads((config.REAL_OUTPUTS_DIR / "photos.json").read_text())}
    return {"items": [{**i, "author": credits[i["photo"]]["author"], "source": credits[i["photo"]]["source"]} for i in real_outputs.items()],
            "labels": real_outputs.load_labels()}


@app.post("/api/labels")
def save(entry: PhotoLabels) -> None:
    if entry.photo not in real_outputs.load_responses():
        raise HTTPException(404, "Unknown photo.")
    path = config.REAL_OUTPUTS_DIR / "labels.json"
    draft = path.with_suffix(".tmp")
    with _saving:
        draft.write_text(json.dumps({**real_outputs.load_labels(), entry.photo: entry.claims}, indent=1, ensure_ascii=False) + "\n")
        draft.replace(path)       # in one step, so an interrupted save cannot lose earlier labels


@app.get("/")
def page() -> FileResponse:
    return FileResponse(config.PROJECT_ROOT / "visionguard" / "eval" / "label.html")


app.mount("/photos", StaticFiles(directory=config.REAL_OUTPUTS_IMAGES_DIR, check_dir=False), name="photos")
app.mount("/static", StaticFiles(directory=config.PROJECT_ROOT / "visionguard" / "static"), name="static")
