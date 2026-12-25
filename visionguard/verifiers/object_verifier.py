"""Is the object there? Open-vocabulary detection with YOLO-World."""

from visionguard.pipeline.image_context import ImageContext
from visionguard.schemas import AtomicClaim, Evidence

SOURCE = "detector"
PRESENT = 0.25        # detector confidence at which presence and absence are equally likely
MAX_ABSENCE = 0.7     # finding nothing is weaker evidence than finding something: objects get missed
MAX_ABSENCE_OPEN = 0.2     # and it means little for things a detector rarely boxes at all, such as snow or a street

# COCO's categories, on which open-vocabulary detectors are strong, and common words for people.
WELL_DETECTED = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
    "man", "woman", "boy", "girl", "child",
}


def verify_object(claim: AtomicClaim, ctx: ImageContext) -> Evidence:
    detections = ctx.detect(claim.subject)
    confidence = detections[0].confidence if detections else 0.0
    if confidence >= PRESENT:
        support, contradiction = 0.5 + 0.5 * (confidence - PRESENT) / (1 - PRESENT), 0.0
        reasoning = f"Detected '{claim.subject}' with confidence {confidence:.2f}."
    else:
        known = claim.subject in WELL_DETECTED or claim.subject.split()[-1] in WELL_DETECTED
        support, contradiction = 0.0, (MAX_ABSENCE if known else MAX_ABSENCE_OPEN) * (PRESENT - confidence) / PRESENT
        reasoning = f"Best '{claim.subject}' detection is {confidence:.2f}, below {PRESENT}."
    return Evidence(source=SOURCE, support=support, contradiction=contradiction, reasoning=reasoning,
                    detections=[d for d in detections if d.confidence >= PRESENT][:5], details={"confidence": confidence})
