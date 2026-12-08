from typing import TypedDict

DEFAULT_LOW_THRESHOLD = 0.40
DEFAULT_HIGH_THRESHOLD = 0.60

MANIFEST_COLUMNS = [
    "image_id",
    "group_id",
    "filepath",
    "true_label",
    "generator",
    "degradation",
]


class PredictionResult(TypedDict):
    model: str
    prob_ai: float
    latency_ms: float


def classify_with_uncertainty(
    prob_ai: float,
    low_thresh: float = DEFAULT_LOW_THRESHOLD,
    high_thresh: float = DEFAULT_HIGH_THRESHOLD,
) -> str:
    if prob_ai >= high_thresh:
        return "AI / Deepfake"
    if prob_ai <= low_thresh:
        return "Ảnh thật"
    return "Chưa đủ cơ sở kết luận"
