"""Bộ phát hiện ảnh giả đối chiếu NPR — Neighboring Pixel Relationships (`NPRDetector`).

Tham chiếu kiến trúc & giao thức gốc:
- Bài báo: "Rethinking the Up-Sampling Operations in CNN-based Generative Network
  for Generalizable Deepfake Detection" (Tan et al., CVPR 2024).
- Repo gốc: https://github.com/chuangchuangtan/NPR-DeepfakeDetection
- Trọng số pretrained: `NPR.pth` (chỉ huấn luyện trên 4 lớp ProGAN, đánh giá tổng quát hóa).

Điểm kỹ thuật quan trọng (tách biệt hoàn toàn khỏi tiền xử lý CLIP của `UFD`):
- Toán tử NPR khai thác trực tiếp sự phụ thuộc cục bộ giữa các pixel lân cận `2x2` sinh ra
  bởi tầng up-sampling: `NPR = x - NearestUpsample2x(NearestDownsample0.5x(x))`.
- Do cực kỳ nhạy với phép nội suy pixel (bicubic/bilinear resize sẽ làm xáo trộn quan hệ `2x2`),
  luồng tiền xử lý mặc định (`preprocess_mode="native_crop"`, bám sát hướng dẫn GenImage của
  nhóm tác giả NPR) **KHÔNG resize ảnh**:
  1. Chuyển sang RGB.
  2. Nếu cạnh ngắn `< 224`, ghép lặp ảnh (`translate_duplicate`) để đủ kích thước mà không nội suy.
  3. Cắt tâm `CenterCrop(224)` ở đúng tỷ lệ pixel gốc `1:1`.
  4. Chuẩn hóa theo `mean`/`std` của **ImageNet** (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`).

Quy ước đo `latency_ms`:
- Chạy warm-up 1 lượt ngay trong `__init__` (khi `warmup=True`).
- Gọi `torch.cuda.synchronize()` trước khi bắt đầu và trước khi dừng đồng hồ trên GPU.
- `latency_ms` BAO GỒM cả bước tiền xử lý riêng của NPR và suy luận mô hình
  (`total_batch_ms / len(images)` khi chạy `predict_batch`).
"""

from __future__ import annotations

import math
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from contracts import BaseDetector, PredictionResult

OFFICIAL_NPR_WEIGHTS_URL = (
    "https://raw.githubusercontent.com/chuangchuangtan/"
    "NPR-DeepfakeDetection/main/NPR.pth"
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_CROP_SIZE = 224
REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DRIVE_WEIGHTS_CANDIDATES = (
    Path("/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/weights"),
    Path("/content/drive/MyDrive/ScamCure Product/weights"),
    Path("/content/drive/MyDrive/ScamCure/weights"),
)


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


def _conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=1,
        stride=stride,
        bias=False,
    )


class _NPRBottleneck(nn.Module):
    """Khối Bottleneck chuẩn trong `networks/resnet.py` của repo NPR."""

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = _conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = _conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = _conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class NPRResNet50(nn.Module):
    """Kiến trúc ResNet-NPR rút gọn (chỉ gồm `conv1`, `layer1`, `layer2`, `fc1(512 -> 1)`).

    Khớp chính xác 100% cấu trúc trọng số trong `NPR.pth` của Chuangchuang Tan et al.
    """

    def __init__(self, num_classes: int = 1) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(_NPRBottleneck, 64, blocks=3, stride=1)
        self.layer2 = self._make_layer(_NPRBottleneck, 128, blocks=4, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, num_classes)

    def _make_layer(
        self,
        block: type[_NPRBottleneck],
        planes: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers: list[nn.Module] = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    @staticmethod
    def _nearest_DownUp(img: torch.Tensor, factor: float = 0.5) -> torch.Tensor:
        down = F.interpolate(
            img,
            scale_factor=factor,
            mode="nearest",
            recompute_scale_factor=True,
        )
        return F.interpolate(
            down,
            scale_factor=1.0 / factor,
            mode="nearest",
            recompute_scale_factor=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cắt bỏ 1 pixel lẻ (nếu có) để phép lấy mẫu 0.5x -> 2.0x luôn khớp kích thước
        _, _, h, w = x.shape
        if h % 2 == 1:
            x = x[:, :, :-1, :]
        if w % 2 == 1:
            x = x[:, :, :, :-1]

        npr = x - self._nearest_DownUp(x, factor=0.5)

        out = self.conv1(npr * (2.0 / 3.0))
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)

        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc1(out)
        return out


def translate_duplicate(image: Image.Image, min_size: int = DEFAULT_CROP_SIZE) -> Image.Image:
    """Ghép lặp ảnh (tile) nếu cạnh ngắn `< min_size` để tránh dùng phép nội suy resize."""
    width, height = image.size
    if min(width, height) >= min_size:
        return image

    new_w = width * math.ceil(min_size / max(1, width))
    new_h = height * math.ceil(min_size / max(1, height))
    tiled = Image.new("RGB", (new_w, new_h))
    for x_off in range(0, new_w, width):
        for y_off in range(0, new_h, height):
            tiled.paste(image, (x_off, y_off))
    return tiled


def resolve_default_npr_weights_path() -> Path:
    """Ưu tiên lưu/đọc `NPR.pth` trên Google Drive chung nếu đang mount trên Colab."""
    for candidate_dir in COLAB_DRIVE_WEIGHTS_CANDIDATES:
        if candidate_dir.exists():
            return candidate_dir / "NPR.pth"
    return REPO_ROOT / "weights" / "NPR.pth"


def ensure_npr_weights(
    weights_path: str | Path | None = None,
    auto_download: bool = True,
    url: str = OFFICIAL_NPR_WEIGHTS_URL,
) -> Path:
    """Đảm bảo `NPR.pth` (~16.6 MB) tồn tại trên đĩa; tự tải từ repo gốc nếu chưa có."""
    path = Path(weights_path) if weights_path is not None else resolve_default_npr_weights_path()
    if path.exists():
        return path

    if not auto_download:
        raise FileNotFoundError(
            f"Không tìm thấy trọng số NPR tại '{path}'. "
            f"Hãy tải `NPR.pth` từ {url} hoặc bật `auto_download=True`."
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
            f"Không thể tự động tải `NPR.pth` từ '{url}' về '{path}': {exc}"
        ) from exc

    return path


def _load_npr_state_dict(weights_file: Path) -> dict[str, torch.Tensor]:
    """Đọc `NPR.pth` (hoặc `model_epoch_last_3090.pth`), tự bóc key `'model'` và `'module.'`."""
    try:
        raw: Any = torch.load(weights_file, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001
        raw = torch.load(weights_file, map_location="cpu")

    if isinstance(raw, dict):
        if "model" in raw and isinstance(raw["model"], dict):
            raw = raw["model"]
        elif "state_dict" in raw and isinstance(raw["state_dict"], dict):
            raw = raw["state_dict"]

    if not isinstance(raw, dict):
        raise ValueError(f"Định dạng checkpoint NPR không hợp lệ: '{weights_file}'.")

    cleaned: dict[str, torch.Tensor] = {}
    for key, val in raw.items():
        clean_key = key[len("module.") :] if key.startswith("module.") else key
        cleaned[clean_key] = val

    return cleaned


class NPRDetector(BaseDetector):
    """Bộ phát hiện đối chiếu `NPR` (Neighboring Pixel Relationships - CVPR 2024).

    Thuộc tính `name` luôn là `"NPR"` để khớp trực tiếp với `configs/thresholds.json`.
    `latency_ms` đo thời gian toàn trình (bao gồm tiền xử lý riêng của NPR + suy luận)
    với đồng bộ GPU `torch.cuda.synchronize()`.
    """

    VALID_PREPROCESS_MODES = ("native_crop", "native_full", "resize_256")

    def __init__(
        self,
        weights_path: str | Path | None = None,
        device: str | torch.device | None = None,
        auto_download: bool = True,
        preprocess_mode: str = "native_crop",
        crop_size: int = DEFAULT_CROP_SIZE,
        warmup: bool = True,
    ) -> None:
        if preprocess_mode not in self.VALID_PREPROCESS_MODES:
            raise ValueError(
                f"preprocess_mode '{preprocess_mode}' không hợp lệ. "
                f"Chọn một trong: {self.VALID_PREPROCESS_MODES}."
            )
        if crop_size <= 0 or crop_size % 2 != 0:
            raise ValueError(f"crop_size của NPR phải là số chẵn dương, nhận được {crop_size}.")

        self.name: str = "NPR"
        self.preprocess_mode: str = preprocess_mode
        self.crop_size: int = crop_size

        if device is None or str(device).strip().lower() == "auto":
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_device = torch.device(device)
        self.device: torch.device = resolved_device

        self.weights_path: Path = ensure_npr_weights(
            weights_path=weights_path,
            auto_download=auto_download,
        )

        model = NPRResNet50(num_classes=1)
        state_dict = _load_npr_state_dict(self.weights_path)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self._model = model.to(self.device)

        # Luồng tiền xử lý riêng của NPR (dùng chuẩn ImageNet, KHÔNG dùng chuẩn CLIP)
        self._to_tensor_norm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        self._center_crop = transforms.CenterCrop(self.crop_size)
        self._resize_256 = transforms.Resize(
            (256, 256),
            interpolation=InterpolationMode.BILINEAR,
        )

        if warmup:
            self.warmup(num_runs=1)

    def _sync_device(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _preprocess_single(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB")
        if self.preprocess_mode == "native_crop":
            padded = translate_duplicate(rgb, min_size=self.crop_size)
            cropped = self._center_crop(padded)
            return self._to_tensor_norm(cropped)
        if self.preprocess_mode == "resize_256":
            resized = self._resize_256(rgb)
            return self._to_tensor_norm(resized)
        # Chế độ "native_full": giữ nguyên kích thước ảnh gốc 100%
        return self._to_tensor_norm(rgb)

    def warmup(self, num_runs: int = 1) -> None:
        """Chạy nháp để khởi động CUDA/cuDNN trước khi đo `latency_ms`."""
        dummy = Image.new("RGB", (256, 256), color=(128, 128, 128))
        with torch.inference_mode():
            for _ in range(max(1, num_runs)):
                tensor = self._preprocess_single(dummy).unsqueeze(0).to(self.device)
                _ = torch.sigmoid(self._model(tensor))
        self._sync_device()

    def predict_single(self, image: Image.Image) -> PredictionResult:
        """Dự đoán Điểm nghi ngờ (`score`) cho 1 ảnh PIL.

        `latency_ms` tính cả bước tiền xử lý riêng của NPR và suy luận trên thiết bị.
        """
        self._sync_device()
        start = time.perf_counter()

        with torch.inference_mode():
            tensor = self._preprocess_single(image).unsqueeze(0).to(self.device)
            logit = self._model(tensor).squeeze(-1)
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
        (`total_batch_ms / len(images)`), bao gồm cả bước tiền xử lý của NPR.
        """
        if not images:
            return []

        self._sync_device()
        start = time.perf_counter()

        with torch.inference_mode():
            tensors = [self._preprocess_single(img) for img in images]
            same_shape = len({tuple(t.shape) for t in tensors}) == 1
            if same_shape:
                batch_tensor = torch.stack(tensors, dim=0).to(self.device)
                logits = self._model(batch_tensor).squeeze(-1)
                raw_scores = torch.sigmoid(logits).detach().cpu().tolist()
                scores = [raw_scores] if isinstance(raw_scores, float) else list(raw_scores)
            else:
                # Fallback an toàn khi dùng `preprocess_mode="native_full"` với ảnh khác kích thước
                scores = [
                    float(torch.sigmoid(self._model(t.unsqueeze(0).to(self.device)).squeeze(-1)).item())
                    for t in tensors
                ]

        self._sync_device()
        total_ms = (time.perf_counter() - start) * 1000.0
        per_image_ms = total_ms / len(images)

        return [
            {
                "model": self.name,
                "score": round(float(sc), 6),
                "latency_ms": round(per_image_ms, 2),
            }
            for sc in scores
        ]
