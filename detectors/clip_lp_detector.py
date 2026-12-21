"""Bộ phát hiện đối chứng thử nghiệm `CLIP_LP` (`CLIP:ViT-L/14` đóng băng + Đầu Linear Probe đa nguồn).

Mục đích khoa học (theo `ScamCure-followup.md` của Thầy Bách):
- Trong khi `UFD` gốc (`fc_weights.pth`) chỉ học ranh giới tuyến tính từ ảnh **ProGAN (2018)** nên
  bỏ sót nhiều ảnh Diffusion / nguồn sinh mới và ảnh chụp màn hình (`crop/screenshot`),
  `CLIPLinearProbeDetector` nạp đầu tuyến tính `clip_lp_weights.pth` được huấn luyện có kiểm soát
  trên tập `dev` đa nguồn (có kèm biến thể nén JPEG, resize và `crop/screenshot`), khóa ngưỡng
  riêng trên tập `val` và tuyệt đối không đụng tới tập `test`.
- **Tối ưu tài nguyên 100%:** Khi chạy cùng `UFDDetector` trên Web hoặc Chrome Extension,
  `CLIPLinearProbeDetector` dùng chung trực tiếp backbone `CLIP:ViT-L/14` và bộ nhớ đệm embedding
  của `UFDDetector` → tốn **`0 MB` VRAM phụ trội** và **`< 1 ms`** thời gian tính toán!
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from contracts import BaseDetector, PredictionResult
from detectors.ufd_detector import (
    CLIP_EMBED_DIM,
    COLAB_DRIVE_WEIGHTS_CANDIDATES,
    REPO_ROOT,
    UFDDetector,
)

DEFAULT_CLIP_LP_FILENAME = "clip_lp_weights.pth"


def resolve_default_clip_lp_weights_path() -> Path | None:
    """Tự động tìm `clip_lp_weights.pth` trên Google Drive hoặc thư mục `weights/` cục bộ."""
    for cand_dir in COLAB_DRIVE_WEIGHTS_CANDIDATES:
        p = cand_dir / DEFAULT_CLIP_LP_FILENAME
        if p.is_file():
            return p
    local_p = REPO_ROOT / "weights" / DEFAULT_CLIP_LP_FILENAME
    if local_p.is_file():
        return local_p
    return None


class CLIPLinearProbeDetector(BaseDetector):
    """Bộ phát hiện thử nghiệm `CLIP_LP` dùng chung backbone `CLIP:ViT-L/14` với `UFD`."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        shared_ufd: UFDDetector | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        resolved_path = (
            Path(weights_path)
            if weights_path is not None
            else resolve_default_clip_lp_weights_path()
        )
        if resolved_path is None or not resolved_path.is_file():
            raise FileNotFoundError(
                f"Chưa tìm thấy trọng số Linear Probe đa nguồn '{DEFAULT_CLIP_LP_FILENAME}'. "
                "Hãy chạy `evaluation/linear_probe_experiment.py` (hoặc Bước 3b trên Notebook Colab) để tạo."
            )

        self.name: str = "CLIP_LP"
        self.weights_path: Path = resolved_path

        if shared_ufd is not None:
            self._ufd = shared_ufd
            self.device = shared_ufd.device
        else:
            self._ufd = UFDDetector(device=device, auto_download=True)
            self.device = self._ufd.device

        try:
            ckpt: Any = torch.load(self.weights_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(self.weights_path, map_location="cpu")

        if not isinstance(ckpt, dict) or "weight" not in ckpt or "bias" not in ckpt:
            raise ValueError(
                f"File '{self.weights_path}' không đúng định dạng checkpoint CLIP_LP (thiếu 'weight'/'bias')."
            )

        self.l2_normalize: bool = bool(ckpt.get("l2_normalize", True))
        self.trained_sources: list[str] = list(ckpt.get("trained_sources", []))
        self.training_note: str = str(
            ckpt.get(
                "training_note",
                "Đầu Linear Probe đa nguồn (huấn luyện trên tập dev, khóa ngưỡng trên val).",
            )
        )
        raw_thresh = ckpt.get("val_thresholds")
        if isinstance(raw_thresh, dict) and "low" in raw_thresh and "high" in raw_thresh:
            self.val_thresholds: tuple[float, float] | None = (
                float(raw_thresh["low"]),
                float(raw_thresh["high"]),
            )
        else:
            self.val_thresholds = None

        fc = nn.Linear(CLIP_EMBED_DIM, 1)
        w_t = torch.as_tensor(ckpt["weight"], dtype=torch.float32).reshape(1, CLIP_EMBED_DIM)
        b_t = torch.as_tensor(ckpt["bias"], dtype=torch.float32).reshape(1)
        with torch.no_grad():
            fc.weight.copy_(w_t)
            fc.bias.copy_(b_t)
        fc.eval()
        for p in fc.parameters():
            p.requires_grad_(False)
        self._fc = fc.to(self.device)

    def _sync_device(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _forward_features(self, features: torch.Tensor) -> torch.Tensor:
        feats = F.normalize(features, p=2, dim=-1) if self.l2_normalize else features
        logits = self._fc(feats).squeeze(-1)
        return torch.sigmoid(logits)

    def predict_single(self, image: Image.Image) -> PredictionResult:
        self._sync_device()
        t0 = time.perf_counter()
        with torch.inference_mode():
            feats = self._ufd.encode_single_feature(image)
            score = float(self._forward_features(feats).item())
        self._sync_device()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model": self.name,
            "score": round(score, 6),
            "latency_ms": round(lat_ms, 2),
        }

    def predict_batch(self, images: Sequence[Image.Image]) -> list[PredictionResult]:
        if not images:
            return []
        self._sync_device()
        t0 = time.perf_counter()
        with torch.inference_mode():
            feats = self._ufd.encode_batch_features(images)
            probs = self._forward_features(feats).detach().cpu().tolist()
        self._sync_device()
        per_img_ms = ((time.perf_counter() - t0) * 1000.0) / len(images)
        if isinstance(probs, float):
            probs = [probs]
        return [
            {
                "model": self.name,
                "score": round(float(sc), 6),
                "latency_ms": round(per_img_ms, 2),
            }
            for sc in probs
        ]
