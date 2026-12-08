import random
import time
from PIL import Image
from contracts import PredictionResult


def predict_single(image: Image.Image, model_name: str = "MockDetector") -> PredictionResult:
    start = time.perf_counter()
    _ = image.convert("RGB")
    prob = round(random.uniform(0.0, 1.0), 4)
    latency_ms = round((time.perf_counter() - start) * 1000 + 10.0, 2)
    return {
        "model": model_name,
        "prob_ai": prob,
        "latency_ms": latency_ms,
    }
