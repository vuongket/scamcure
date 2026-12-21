import json
from pathlib import Path
from typing import Mapping, Protocol, Sequence, TypedDict, runtime_checkable

from PIL import Image

DEFAULT_LOW_THRESHOLD = 0.40
DEFAULT_HIGH_THRESHOLD = 0.60
DEFAULT_THRESHOLDS_PATH = Path(__file__).resolve().parent / "configs" / "thresholds.json"

LABEL_AI_SIGNAL = "Có dấu hiệu ảnh AI"
LABEL_NO_AI_SIGNAL = "Chưa phát hiện dấu hiệu AI theo mô hình này"
LABEL_UNCERTAIN = "Chưa đủ cơ sở kết luận"

MANIFEST_COLUMNS = [
    "image_id",
    "group_id",
    "filepath",
    "true_label",
    "generator",
    "degradation",
    "split",
    "format",
    "width",
    "height",
]


class PredictionResult(TypedDict):
    model: str
    score: float
    latency_ms: float


@runtime_checkable
class BaseDetector(Protocol):
    name: str

    def predict_single(self, image: Image.Image) -> PredictionResult:
        ...

    def predict_batch(self, images: Sequence[Image.Image]) -> list[PredictionResult]:
        ...


def load_thresholds(
    config_path: str | Path = DEFAULT_THRESHOLDS_PATH,
) -> dict[str, tuple[float, float]]:
    path = Path(config_path)
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    thresholds: dict[str, tuple[float, float]] = {}
    for model_name, values in raw.items():
        if isinstance(values, dict):
            thresholds[model_name] = (float(values["low"]), float(values["high"]))
        elif isinstance(values, (list, tuple)) and len(values) == 2:
            thresholds[model_name] = (float(values[0]), float(values[1]))
    return thresholds


def classify_with_uncertainty(
    score: float,
    model_name: str | None = None,
    thresholds: Mapping[str, tuple[float, float]] | None = None,
    low_thresh: float = DEFAULT_LOW_THRESHOLD,
    high_thresh: float = DEFAULT_HIGH_THRESHOLD,
) -> str:
    if model_name is not None:
        resolved = thresholds if thresholds is not None else load_thresholds()
        if model_name in resolved:
            low_thresh, high_thresh = resolved[model_name]

    if score >= high_thresh:
        return LABEL_AI_SIGNAL
    if score <= low_thresh:
        return LABEL_NO_AI_SIGNAL
    return LABEL_UNCERTAIN

