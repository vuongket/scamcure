import random
import time
from typing import Sequence

from PIL import Image

from contracts import BaseDetector, PredictionResult


class MockDetector(BaseDetector):
    def __init__(self, model_name: str = "MockDetector", seed: int | None = None) -> None:
        self.name = model_name
        self._rng = random.Random(seed)

    def predict_single(self, image: Image.Image) -> PredictionResult:
        start = time.perf_counter()
        _ = image.convert("RGB")
        score = round(self._rng.uniform(0.0, 1.0), 4)
        latency_ms = round((time.perf_counter() - start) * 1000 + 10.0, 2)
        return {
            "model": self.name,
            "score": score,
            "latency_ms": latency_ms,
        }

    def predict_batch(self, images: Sequence[Image.Image]) -> list[PredictionResult]:
        return [self.predict_single(image) for image in images]


def predict_single(image: Image.Image, model_name: str = "MockDetector") -> PredictionResult:
    return MockDetector(model_name=model_name).predict_single(image)

