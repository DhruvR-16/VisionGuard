#!/usr/bin/env python3
"""
Build the VisionGuard claim benchmark from COCO val2017 annotations.

Every label is derived from annotations made by COCO's human annotators: instance
boxes (existence, count, spatial, negation) or agreement between the five human
captions (colour, interaction). Nothing here is labelled by a model or a random
number generator; randomness is only used to sample which claims to keep.

Words are balanced between true and false claims. Otherwise "there is a chair" could be
judged by how often chairs are mentioned falsely, without looking at the photo. The
evaluation reports a text-only baseline to show what is left of that.

    python scripts/build_coco_benchmark.py path/to/annotations_trainval2017.zip

Writes data/benchmark/{claims.jsonl,images.json}. Photos are not redistributed;
`python run.py download-data` fetches them from the COCO host.
"""

import argparse
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmark"
SEED = 7
NUM_IMAGES = {"dev": 100, "test": 150}

COLORS = ["red", "blue", "green", "yellow", "black", "white", "brown", "orange", "pink", "purple", "gray"]
# Too close to call one of them false when captions name the other.
SIMILAR_COLORS = [{"red", "pink"}, {"red", "orange"}, {"red", "purple"}, {"red", "brown"}, {"pink", "purple"}, {"blue", "purple"},
                  {"orange", "yellow"}, {"orange", "brown"}, {"yellow", "brown"}, {"brown", "black"}, {"gray", "white"}, {"gray", "black"},
                  {"yellow", "white"}, {"yellow", "green"}, {"blue", "green"}, {"brown", "gray"}, {"blue", "gray"}]
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
IRREGULAR_PLURALS = {"person": "people", "sheep": "sheep", "mouse": "mice", "knife": "knives", "skis": "skis", "scissors": "scissors"}

# Words annotators use in captions for a COCO category (used to reject noisy negatives).
SYNONYMS = {
    "person": ["person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children", "kid", "player",
               "guy", "lady", "rider", "skier", "surfer", "crowd", "baby", "someone", "skateboarder", "snowboarder"],
    "bicycle": ["bicycle", "bike", "cyclist"], "motorcycle": ["motorcycle", "motorbike", "bike", "scooter"],
    "airplane": ["airplane", "plane", "jet", "aircraft"], "couch": ["couch", "sofa"], "tv": ["tv", "television", "monitor", "screen"],
    "cell phone": ["phone", "cellphone"], "dining table": ["table", "desk"], "potted plant": ["plant", "flower"],
    "refrigerator": ["refrigerator", "fridge"], "car": ["car", "vehicle", "taxi", "cab", "suv", "van"], "laptop": ["laptop", "computer"],
    "cow": ["cow", "cattle", "bull", "calf"], "boat": ["boat", "ship", "canoe", "kayak"], "sports ball": ["ball"],
    "handbag": ["handbag", "purse", "bag"], "suitcase": ["suitcase", "luggage", "bag"], "backpack": ["backpack", "bag"],
    "wine glass": ["glass"], "cup": ["cup", "mug", "glass"], "donut": ["donut", "doughnut"], "truck": ["truck", "van"],
}
RIDEABLE = ["horse", "bicycle", "motorcycle", "skateboard", "surfboard", "elephant"]
RIDING = re.compile(r"\brid(?:e|es|ing|den)\b")
# Any hint that someone may be on the object disqualifies a "not riding" example.
MAYBE_RIDING = re.compile(
    r"\b(rid\w*|rode|jockeys?|mounted|atop|surf\w*|skat\w*|bik(?:er|ers|ing)|cycl\w*|motorcyclists?|bicyclists?|polo|"
    r"rac(?:e|es|ing)|tricks?|jump\w*|wave|waves|on|sitting|sits|seated|driv\w*|straddl\w*)\b"
)
# Dropped after looking at every "not riding" photo: a mirror selfie probably taken while on the motorcycle.
AMBIGUOUS_RIDING = {"000000284698.jpg"}
# COCO categories that make unnatural or ambiguous claims.
SKIP = {"sports ball", "hair drier", "dining table", "skis", "scissors"}


def plural(noun: str) -> str:
    if noun in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[noun]
    if noun.endswith(("s", "ch", "sh", "x")):
        return noun + "es"
    return noun + "s"


def article(noun: str) -> str:
    return "an" if noun[0] in "aeiou" else "a"


def mentioned(category: str, captions: list) -> bool:
    text = " ".join(captions)
    return any(re.search(rf"\b{w}(?:s|es)?\b", text) for w in SYNONYMS.get(category, [category]))


def load_coco(zip_path: Path) -> list:
    """Return one record per image with its boxes and captions."""
    with zipfile.ZipFile(zip_path) as z:
        inst = json.loads(z.read("annotations/instances_val2017.json"))
        caps = json.loads(z.read("annotations/captions_val2017.json"))
    names = {c["id"]: c["name"] for c in inst["categories"]}
    licenses = {lic["id"]: lic["name"] for lic in inst["licenses"]}
    images = {
        im["id"]: {
            "image_id": im["id"], "file_name": im["file_name"], "width": im["width"], "height": im["height"],
            "url": im["coco_url"], "flickr_url": im["flickr_url"], "license": licenses[im["license"]],
            "boxes": defaultdict(list), "crowd": set(), "captions": [],
        }
        for im in inst["images"]
    }
    for a in inst["annotations"]:
        rec, name = images[a["image_id"]], names[a["category_id"]]
        if a["iscrowd"]:
            rec["crowd"].add(name)
        else:
            x, y, w, h = a["bbox"]
            rec["boxes"][name].append([x / rec["width"], y / rec["height"], (x + w) / rec["width"], (y + h) / rec["height"]])
    for a in caps["annotations"]:
        images[a["image_id"]]["captions"].append(a["caption"].strip().lower())
    return list(images.values())


def area(b: list) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def color_facts(rec: dict) -> list:
    """(category, colour) pairs that at least two captions agree on and none dispute."""
    out = []
    for cat, boxes in rec["boxes"].items():
        if cat == "person" or len(boxes) != 1 or cat in rec["crowd"] or area(boxes[0]) < 0.03:
            continue
        nouns = "|".join(SYNONYMS.get(cat, [cat]))
        votes = Counter()
        for cap in rec["captions"]:
            cap = cap.replace("grey", "gray")
            # "red and white bus" is two-tone, so such mentions count for both and get rejected below.
            for m in re.finditer(rf"\b((?:(?:{'|'.join(COLORS)})(?:,| and)? )+)(?:\w+ )?(?:{nouns})\b", cap):
                for c in set(re.findall("|".join(COLORS), m.group(1))):
                    votes[c] += 1
        if len(votes) == 1 and votes.most_common(1)[0][1] >= 2:
            out.append((cat, votes.most_common(1)[0][0]))
    return out


def riding_facts(rec: dict) -> list:
    """(category, is_riding) where captions clearly say so, or give no hint of it at all."""
    out = []
    people = rec["boxes"].get("person", [])
    if not people or max(map(area, people)) < 0.01:
        return out
    for cat in RIDEABLE:
        boxes = rec["boxes"].get(cat, [])
        if not boxes or max(map(area, boxes)) < 0.01:
            continue
        nouns = SYNONYMS.get(cat, [cat])
        hits = sum(bool(RIDING.search(c)) and any(n in c for n in nouns) for c in rec["captions"])
        if hits >= 3:
            out.append((cat, True))
        elif not any(MAYBE_RIDING.search(c) for c in rec["captions"]):
            out.append((cat, False))
    return out


def count_facts(rec: dict) -> list:
    """Categories with 1-5 instances, all large enough to be countable by eye."""
    return [
        (cat, len(boxes)) for cat, boxes in rec["boxes"].items()
        if cat not in SKIP and cat not in rec["crowd"] and 1 <= len(boxes) <= 5 and min(map(area, boxes)) >= 0.01
    ]


def spatial_facts(rec: dict) -> list:
    """Pairs of unique objects with a clear left/right or above/below separation."""
    unique = [(c, b[0]) for c, b in rec["boxes"].items()
              if c not in SKIP and c not in rec["crowd"] and len(b) == 1 and area(b[0]) >= 0.015]
    out = []
    for (a, ba), (b, bb) in combinations(sorted(unique), 2):
        dx = (ba[0] + ba[2] - bb[0] - bb[2]) / 2
        dy = (ba[1] + ba[3] - bb[1] - bb[3]) / 2
        gap_x = max(ba[0], bb[0]) - min(ba[2], bb[2])
        gap_y = max(ba[1], bb[1]) - min(ba[3], bb[3])
        if abs(dx) > 0.2 and gap_x > -0.03:
            out.append((a, b, "to the left of" if dx < 0 else "to the right of"))
        elif abs(dy) > 0.2 and gap_y > -0.03:
            out.append((a, b, "above" if dy < 0 else "below"))
    return out


INVERSE = {"to the left of": "to the right of", "to the right of": "to the left of", "above": "below", "below": "above"}


class Builder:
    def __init__(self, records: list, rng: random.Random):
        self.rng = rng
        self.records = records
        self.cooccur = defaultdict(Counter)
        for r in records:
            for a in r["boxes"]:
                for b in r["boxes"]:
                    if a != b:
                        self.cooccur[a][b] += 1
        self.toggle = Counter()   # alternates true/false per claim type so labels stay balanced
        self.balance = Counter()  # (claim type, word) -> uses in true claims minus uses in false claims

    def _want_true(self, key: str) -> bool:
        self.toggle[key] += 1
        return self.toggle[key] % 2 == 1

    def _pick(self, key: str, options: list, truth: bool, words=lambda option: [option]):
        """The option whose words most need another true (or false) claim to be balanced; ties are random."""
        options = list(options)
        self.rng.shuffle(options)
        sign = 1 if truth else -1
        choice = min(options, key=lambda o: sign * sum(self.balance[key, w] for w in words(o)))
        for w in words(choice):
            self.balance[key, w] += sign
        return choice

    def _hard_absent(self, rec: dict) -> list:
        """POPE-style adversarial negatives: absent, but usually seen with what is present."""
        scores = Counter()
        for cat in rec["boxes"]:
            scores.update(self.cooccur[cat])
        ranked = [c for c, _ in scores.most_common()
                  if c not in rec["boxes"] and c not in rec["crowd"] and c not in SKIP and not mentioned(c, rec["captions"])]
        return ranked[:10]

    def claims_for(self, rec: dict) -> list:
        out = []

        def add(claim_type, text, label, perturbation=None, polarity="positive"):
            out.append({"claim_type": claim_type, "polarity": polarity, "claim": text,
                        "label": "SUPPORTED" if label else "CONTRADICTED", "perturbation": None if label else perturbation})

        present = sorted(c for c, b in rec["boxes"].items() if c not in SKIP and max(map(area, b)) >= 0.01)
        absent = self._hard_absent(rec)
        if present:
            cat = self._pick("existence", present, True)
            add("object_existence", f"There is {article(cat)} {cat} in the image.", True)
        if absent:
            cat = self._pick("existence", absent, False)
            add("object_existence", f"There is {article(cat)} {cat} in the image.", False, "object_swap")

        if present and absent:
            truth = self._want_true("negation")
            cat = self._pick("negation", absent if truth else present, truth)
            add("object_existence", f"There is no {cat} in the image.", truth, "negation", polarity="negative")

        counts = count_facts(rec)
        if counts:
            truth = self._want_true("count")
            options = sorted((cat, m) for cat, n in counts for m in ([n] if truth else [n - 1, n + 1, n + 2]) if m >= 1)
            cat, claimed = self._pick("count", options, truth, words=lambda o: o)
            noun = cat if claimed == 1 else plural(cat)
            verb = "is" if claimed == 1 else "are"
            add("object_count", f"There {verb} {NUMBER_WORDS[claimed]} {noun} in the image.", truth, "count_change")

        spatial = spatial_facts(rec)
        if spatial:
            truth = self._want_true("spatial")
            options = [(x, r, y) for a, b, rel in spatial for x, r, y in ((a, rel, b), (b, INVERSE[rel], a))]
            if not truth:
                options = [(x, INVERSE[r], y) for x, r, y in options]
            a, rel, b = self._pick("spatial", options, truth, words=lambda o: (o[0] + " " + o[1], o[1] + " " + o[2]))
            add("spatial_relation", f"The {a} is {rel} the {b}.", truth, "relation_inversion")

        colors = color_facts(rec)
        if colors:
            truth = self._want_true("color")
            options = sorted(colors)
            if not truth:
                in_captions = {c for c in COLORS if any(c in cap for cap in rec["captions"])}
                options = [(cat, c) for cat, color in options for c in COLORS
                           if c != color and c not in in_captions and {c, color} not in SIMILAR_COLORS]
            cat, color = self._pick("color", options, truth, words=lambda o: o)
            add("color", f"The {cat} is {color}.", truth, "attribute_swap")

        for cat, is_riding in riding_facts(rec)[:1]:
            if rec["file_name"] in AMBIGUOUS_RIDING:
                continue
            add("interaction", f"A person is riding {article(cat)} {cat}.", is_riding, "false_interaction")
        return out

    def select_images(self, total: int) -> list:
        """Cover the rare claim types first, then fill up with images that support many types."""
        pool = [r for r in self.records if r["boxes"]]
        self.rng.shuffle(pool)
        riding = [r for r in pool if any(v for _, v in riding_facts(r))]
        co_present = [r for r in pool if any(not v for _, v in riding_facts(r))]
        colored = [r for r in pool if color_facts(r)]
        rich = [r for r in pool if spatial_facts(r) and any(n > 1 for _, n in count_facts(r))]
        chosen, seen = [], set()
        for group, quota in ((riding, 36), (co_present, 36), (colored, 90), (rich, total)):
            taken = 0
            for r in group:
                if taken == quota or len(chosen) == total:
                    break
                if r["image_id"] not in seen:
                    seen.add(r["image_id"])
                    chosen.append(r)
                    taken += 1
        self.rng.shuffle(chosen)
        return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("annotations_zip", type=Path)
    args = parser.parse_args()

    builder = Builder(load_coco(args.annotations_zip), random.Random(SEED))
    images = builder.select_images(sum(NUM_IMAGES.values()))

    claims, manifest = [], []
    for i, rec in enumerate(images):
        split = "dev" if i < NUM_IMAGES["dev"] else "test"
        if i == NUM_IMAGES["dev"]:
            builder.balance.clear()      # balancing across splits would make test claims mirror the dev claims
        for c in builder.claims_for(rec):
            claims.append({"claim_id": f"vg-{len(claims) + 1:04d}", "split": split, "image": rec["file_name"], **c})
        manifest.append({k: rec[k] for k in ("file_name", "url", "flickr_url", "license", "width", "height")}
                        | {"split": split, "caption": sorted(rec["captions"], key=len)[len(rec["captions"]) // 2]})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "claims.jsonl").write_text("".join(json.dumps(c) + "\n" for c in claims))
    (OUT_DIR / "images.json").write_text(json.dumps(manifest, indent=1) + "\n")

    print(f"{len(images)} images, {len(claims)} claims")
    table = Counter((c["split"], c["claim_type"] + ("/negated" if c["polarity"] == "negative" else ""), c["label"]) for c in claims)
    for (split, kind, label), n in sorted(table.items()):
        print(f"  {split:5} {kind:26} {label:13} {n}")


if __name__ == "__main__":
    main()
