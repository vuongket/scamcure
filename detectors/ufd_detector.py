"""Bộ phát hiện ảnh AI nền tảng UniversalFakeDetect (`UFDDetector`).

Tham chiếu kiến trúc gốc:
- Repo: https://github.com/WisconsinAIVision/UniversalFakeDetect
- Backbone: OpenAI `CLIP:ViT-L/14` đóng băng hoàn toàn (KHÔNG fine-tune để giữ khả năng
  tổng quát hóa sang các generator chưa từng thấy ở tập `test`).
- Đầu phân loại: `torch.nn.Linear(768, 1)` nạp trọng số pretrained `fc_weights.pth`,
  đưa qua `sigmoid` tạo **Điểm nghi ngờ** (`score` trong `[0.0, 1.0]`, KHÔNG phải xác suất
  đã hiệu chỉnh).

Quy ước đo `latency_ms`:
- Thực hiện warm-up 1 lượt suy luận giả lập ngay trong `__init__` (mặc định `warmup=True`)
  để loại bỏ chi phí khởi tạo CUDA kernel / cuDNN ở lần gọi đầu tiên.
- Nếu chạy trên GPU (`cuda`), bắt buộc gọi `torch.cuda.synchronize()` trước khi bấm giờ
  và trước khi dừng đồng hồ.
- Thời gian `latency_ms` BAO GỒM cả bước tiền xử lý chuẩn của CLIP (chuyển RGB,
  resize cạnh ngắn về 224 bằng Bicubic, center-crop 224x224, chuẩn hóa mean/std CLIP),
  chuyển tensor lên thiết bị và suy luận mô hình. Với `predict_batch` gồm `B` ảnh,
  `latency_ms` của mỗi kết quả là thời gian trung bình trên 1 ảnh (`total_batch_ms / B`).
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from PIL import Image

from contracts import BaseDetector, PredictionResult

OFFICIAL_FC_WEIGHTS_URL = (
    "https://raw.githubusercontent.com/WisconsinAIVision/"
    "UniversalFakeDetect/main/pretrained_weights/fc_weights.pth"
)
CLIP_ARCH_NAME = "ViT-L/14"
CLIP_EMBED_DIM = 768
REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DRIVE_WEIGHTS_CANDIDATES = (
    Path("/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/weights"),
    Path("/content/drive/MyDrive/ScamCure Product/weights"),
    Path("/content/drive/MyDrive/ScamCure/weights"),
)


def resolve_default_ufd_weights_path() -> Path:
    """Ưu tiên lưu/đọc `fc_weights.pth` trên Google Drive chung nếu đang mount trên Colab."""
    for candidate_dir in COLAB_DRIVE_WEIGHTS_CANDIDATES:
        if candidate_dir.exists():
            return candidate_dir / "fc_weights.pth"
    return REPO_ROOT / "weights" / "fc_weights.pth"


def ensure_ufd_weights(
    weights_path: str | Path | None = None,
    auto_download: bool = True,
    url: str = OFFICIAL_FC_WEIGHTS_URL,
) -> Path:
    """Đảm bảo file `fc_weights.pth` tồn tại trên đĩa; tự tải (~4 KB) nếu chưa có."""
    path = Path(weights_path) if weights_path is not None else resolve_default_ufd_weights_path()
    if path.exists():
        return path

    if not auto_download:
        raise FileNotFoundError(
            f"Không tìm thấy trọng số UniversalFakeDetect tại '{path}'. "
            f"Hãy tải `fc_weights.pth` từ {url} hoặc bật `auto_download=True`."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pth.part")
    try:
        urllib.request.urlretrieve(url, str(tmp_path))
        tmp_path.replace(path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Không thể tự động tải `fc_weights.pth` từ '{url}' về '{path}': {exc}"
        ) from exc

    return path


def _load_fc_state_dict(weights_file: Path) -> dict[str, torch.Tensor]:
    """Đọc `fc_weights.pth` an toàn trên các phiên bản PyTorch và chuẩn hóa tên key."""
    try:
        raw_state: Any = torch.load(weights_file, map_location="cpu", weights_only=True)
    except TypeError:
        raw_state = torch.load(weights_file, map_location="cpu")

    if isinstance(raw_state, dict) and "state_dict" in raw_state and isinstance(
        raw_state["state_dict"], dict
    ):
        raw_state = raw_state["state_dict"]

    if not isinstance(raw_state, dict):
        raise ValueError(f"Định dạng checkpoint không hợp lệ trong '{weights_file}'.")

    cleaned: dict[str, torch.Tensor] = {}
    for key, val in raw_state.items():
        short_key = key
        for prefix in ("module.fc.", "fc.", "module."):
            if short_key.startswith(prefix):
                short_key = short_key[len(prefix) :]
        if short_key in {"weight", "bias"}:
            cleaned[short_key] = val

    if set(cleaned.keys()) != {"weight", "bias"}:
        raise ValueError(
            f"Checkpoint '{weights_file}' thiếu key 'weight'/'bias' cho tầng Linear "
            f"(các key đọc được: {list(raw_state.keys())})."
        )
    return cleaned


class UFDDetector(BaseDetector):
    """Bộ phát hiện UniversalFakeDetect (`CLIP:ViT-L/14` đóng băng + `fc_weights.pth`).

    Thuộc tính `name` luôn là `"UFD"` để khớp trực tiếp với `configs/thresholds.json`.
    `latency_ms` đo thời gian toàn trình (bao gồm tiền xử lý CLIP + suy luận) với
    đồng bộ GPU `torch.cuda.synchronize()`.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        device: str | torch.device | None = None,
        auto_download: bool = True,
        clip_download_root: str | Path | None = None,
        warmup: bool = True,
    ) -> None:
        try:
            import clip  # Gói OpenAI CLIP (`git+https://github.com/openai/CLIP.git`)
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Chưa cài gói OpenAI `clip`. Hãy chạy `pip install -r requirements_colab.txt` "
                "hoặc `pip install git+https://github.com/openai/CLIP.git`."
            ) from exc

        self.name: str = "UFD"
        if device is None or str(device).strip().lower() == "auto":
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_device = torch.device(device)
        self.device: torch.device = resolved_device

        self.weights_path: Path = ensure_ufd_weights(
            weights_path=weights_path,
            auto_download=auto_download,
        )

        # Quan trọng: nạp CLIP ở device="cpu" trước để giữ trọng số float32 chuẩn giống
        # repo gốc UniversalFakeDetect (tránh lỗi lệch dtype fp16 vs fp32 với tầng Linear),
        # sau đó mới chuyển toàn bộ sang `self.device`.
        dl_root = str(clip_download_root) if clip_download_root is not None else None
        clip_model, clip_preprocess = clip.load(
            CLIP_ARCH_NAME,
            device="cpu",
            download_root=dl_root,
        )
        clip_model.eval()
        for param in clip_model.parameters():
            param.requires_grad_(False)

        fc_layer = nn.Linear(CLIP_EMBED_DIM, 1)
        fc_layer.load_state_dict(_load_fc_state_dict(self.weights_path), strict=True)
        fc_layer.eval()
        for param in fc_layer.parameters():
            param.requires_grad_(False)

        self._clip_model = clip_model.to(self.device)
        self._fc = fc_layer.to(self.device)
        # Tiền xử lý chuẩn của CLIP: Resize(224, BICUBIC) -> CenterCrop(224) -> RGB -> ToTensor -> Normalize
        self._preprocess = clip_preprocess
        self._last_single_cache: tuple[int, tuple[int, int], bytes, torch.Tensor] | None = None

        if warmup:
            self.warmup(num_runs=1)

    def _sync_device(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _preprocess_single(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB")
        return self._preprocess(rgb)

    def warmup(self, num_runs: int = 1) -> None:
        """Chạy nháp để khởi động CUDA/cuDNN trước khi đo `latency_ms` thực tế."""
        dummy = Image.new("RGB", (256, 256), color=(128, 128, 128))
        with torch.inference_mode():
            for _ in range(max(1, num_runs)):
                tensor = self._preprocess_single(dummy).unsqueeze(0).to(self.device)
                features = self._clip_model.encode_image(tensor).float()
                _ = torch.sigmoid(self._fc(features))
        self._sync_device()

    @staticmethod
    def _image_fingerprint(image: Image.Image) -> tuple[int, tuple[int, int], bytes]:
        thumb = image.resize((16, 16), Image.Resampling.NEAREST).convert("RGB")
        return (id(image), image.size, thumb.tobytes())

    def encode_single_feature(self, image: Image.Image) -> torch.Tensor:
        """Trích xuất vector đặc trưng CLIP (1, 768) cho 1 ảnh, có cache 1 ảnh gần nhất để chia sẻ với CLIP_LP."""
        fp = self._image_fingerprint(image)
        cached = self._last_single_cache
        if cached is not None and cached[1] == fp[1] and cached[2] == fp[2]:
            return cached[3]

        with torch.inference_mode():
            tensor = self._preprocess_single(image).unsqueeze(0).to(self.device)
            features = self._clip_model.encode_image(tensor).float()
        self._last_single_cache = (fp[0], fp[1], fp[2], features)
        return features

    def encode_batch_features(self, images: Sequence[Image.Image]) -> torch.Tensor:
        """Trích xuất ma trận đặc trưng CLIP (B, 768) cho 1 lô ảnh."""
        with torch.inference_mode():
            batch_tensor = torch.stack([self._preprocess_single(img) for img in images], dim=0).to(
                self.device
            )
            return self._clip_model.encode_image(batch_tensor).float()

    def predict_single(self, image: Image.Image) -> PredictionResult:
        """Dự đoán Điểm nghi ngờ (`score`) cho 1 ảnh PIL.

        `latency_ms` tính cả tiền xử lý CLIP và thời gian suy luận trên thiết bị.
        """
        self._sync_device()
        start = time.perf_counter()

        with torch.inference_mode():
            tensor = self._preprocess_single(image).unsqueeze(0).to(self.device)
            features = self._clip_model.encode_image(tensor).float()
            fp = self._image_fingerprint(image)
            self._last_single_cache = (fp[0], fp[1], fp[2], features)
            logit = self._fc(features).squeeze(-1)
            score = float(torch.sigmoid(logit).item())

        self._sync_device()
        latency_ms = (time.perf_counter() - start) * 1000.0

        return {
            "model": self.name,
            "score": round(score, 6),
            "latency_ms": round(latency_ms, 2),
        }

    def predict_batch(self, images: Sequence[Image.Image]) -> list[PredictionResult]:
        """Dự đoán Điểm nghi ngờ (`score`) theo lô (batch) ảnh PIL.

        `latency_ms` trả về cho mỗi phần tử là thời gian trung bình trên 1 ảnh trong batch
        (`total_batch_ms / len(images)`), bao gồm cả bước tiền xử lý CLIP.
        """
        if not images:
            return []

        self._sync_device()
        start = time.perf_counter()

        with torch.inference_mode():
            batch_tensor = torch.stack([self._preprocess_single(img) for img in images], dim=0)
            batch_tensor = batch_tensor.to(self.device)
            features = self._clip_model.encode_image(batch_tensor).float()
            logits = self._fc(features).squeeze(-1)
            scores = torch.sigmoid(logits).detach().cpu().tolist()

        self._sync_device()
        total_ms = (time.perf_counter() - start) * 1000.0
        per_image_ms = total_ms / len(images)

        if isinstance(scores, float):
            scores = [scores]

        return [
            {
                "model": self.name,
                "score": round(float(sc), 6),
                "latency_ms": round(per_image_ms, 2),
            }
            for sc in scores
        ]
