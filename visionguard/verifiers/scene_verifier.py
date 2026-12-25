"""What kind of scene is it? CLIP on the whole image, comparing mutually exclusive descriptions."""

from visionguard.pipeline.image_context import ImageContext
from visionguard.schemas import AtomicClaim, Evidence

SOURCE = "scene_clip"
CONTRASTS = [("outdoors", "indoors"), ("sunny", "cloudy", "rainy", "snowy", "foggy"), ("daytime", "nighttime")]
SAME_AS = {"outdoor": "outdoors", "indoor": "indoors"}


def verify_scene(claim: AtomicClaim, ctx: ImageContext) -> Evidence:
    scene = SAME_AS.get(claim.attribute, claim.attribute)
    options = next((c for c in CONTRASTS if scene in c), None)
    if options is None:
        return Evidence(source=SOURCE, reasoning=f"Abstained: nothing to contrast '{scene}' with.")
    probs = dict(zip(options, ctx.match_text([f"a photo taken in a {o} setting" for o in options])))
    ratio = probs[scene] / max(probs.values())
    return Evidence(source=SOURCE, support=0.9 * ratio, contradiction=0.9 * (1 - ratio),
                    reasoning=f"CLIP finds '{max(probs, key=probs.get)}' most likely.", details={o: round(p, 4) for o, p in probs.items()})
