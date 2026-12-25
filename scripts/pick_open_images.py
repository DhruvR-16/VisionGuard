#!/usr/bin/env python3
"""
Pick the photos for the test on real model output: a random sample of Open Images.

    python scripts/pick_open_images.py validation-images-with-rotation.csv annotations_trainval2017.zip

The first file is the Open Images V4 validation index, the second the COCO annotations.
Photos that are also in COCO are left out, because ViLT was fine-tuned on COCO photos.
The sample is random on purpose: choosing photos by hand would choose the difficulty.
Writes data/real_outputs/photos.json; `python run.py download-data` fetches the photos.
"""

import argparse
import csv
import json
import random
import re
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "real_outputs" / "photos.json"
SEED, NUM_PHOTOS = 7, 100


def flickr_id(url: str) -> str:
    """Static Flickr URLs end in <photo id>_<secret>_<size>.jpg."""
    return re.search(r"/(\d+)_[0-9a-z]+", url).group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("index", type=Path)
    parser.add_argument("coco_zip", type=Path)
    args = parser.parse_args()

    in_coco = set()
    with zipfile.ZipFile(args.coco_zip) as z:
        for split in ("train2017", "val2017"):
            in_coco |= {flickr_id(im["flickr_url"]) for im in json.loads(z.read(f"annotations/captions_{split}.json"))["images"]}

    with open(args.index, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["License"].endswith("/by/2.0/") and r["Rotation"] == "0.0" and flickr_id(r["OriginalURL"]) not in in_coco]
    random.Random(SEED).shuffle(rows)
    photos = [{
        "file_name": f"{r['ImageID']}.jpg", "url": f"https://open-images-dataset.s3.amazonaws.com/validation/{r['ImageID']}.jpg",
        "source": r["OriginalLandingURL"], "author": r["Author"], "title": r["Title"], "license": "CC BY 2.0",
    } for r in rows[:NUM_PHOTOS]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(photos, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(photos)} of {len(rows)} eligible photos; {len(in_coco)} COCO photos checked for overlap")


if __name__ == "__main__":
    main()
