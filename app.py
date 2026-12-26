"""Ứng dụng web Gradio — Dự án `scamcure` (Mốc 3 Hoàn Thiện: Đối chiếu song song `UFD` vs `NPR`).

Tính năng sản phẩm hoàn chỉnh (tuân thủ `contracts.py` và kỷ luật khoa học của dự án):
1. Kiểm tra 1 ảnh (Song song `UFD` vs `NPR`):
   - Hiển thị riêng **Điểm nghi ngờ** (`score`, tuyệt đối không ghi là xác suất), kết luận 3 mức
     theo ngưỡng đã khóa trên tập `val` (`configs/thresholds.json`), và `latency_ms` cho từng mô hình.
   - Hiển thị trạng thái **Đồng thuận / Bất đồng** giữa mô hình ngữ nghĩa CLIP (`UFD`) và
     mô hình tương quan pixel cục bộ (`NPR`), kèm tùy chọn quan sát phổ tần số FFT 2D tham khảo.
2. Kiểm tra nhiều ảnh (Batch) & Tải báo cáo `.csv`:
   - Chạy `predict_batch` cho cả hai mô hình, thống kê phân bố kết luận, tỷ lệ đồng thuận
     và cho phép tải trực tiếp file báo cáo `.csv`.
3. So sánh Trước / Sau biến đổi (Nén JPEG & Resize):
   - Tích hợp cả nút mô phỏng nhanh (JPEG 90 / 75 / 50, Resize 50%) lẫn thanh trượt tùy chỉnh
     bằng Pillow để quan sát trực quan độ bền của `UFD` và `NPR` trên cùng một bức ảnh.
"""

from __future__ import annotations

import argparse
import csv
import io
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from contracts import (
    BaseDetector,
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    LABEL_AI_SIGNAL,
    LABEL_NO_AI_SIGNAL,
    LABEL_UNCERTAIN,
    classify_with_uncertainty,
    load_thresholds,
)
from detectors.mock_detector import MockDetector

SINGLE_COMPARE_HEADERS = [
    "Mô hình",
    "Điểm nghi ngờ",
    "Ngưỡng [low, high]",
    "Kết luận",
    "Thời gian xử lý (ms)",
]

BATCH_DUAL_HEADERS = [
    "Tên file",
    "Điểm nghi ngờ (UFD)",
    "Kết luận (UFD)",
    "Latency UFD (ms)",
    "Điểm nghi ngờ (NPR)",
    "Kết luận (NPR)",
    "Latency NPR (ms)",
    "Đối chiếu",
]

TRANSFORM_COMPARE_HEADERS = [
    "Mô hình",
    "Điểm nghi ngờ (Gốc)",
    "Kết luận (Gốc)",
    "Điểm nghi ngờ (Sau biến đổi)",
    "Kết luận (Sau biến đổi)",
    "Δ score",
    "Độ ổn định",
]


def build_detectors(
    model_choice: str = "product",
    ufd_weights: str | Path | None = None,
    npr_weights: str | Path | None = None,
    clip_lp_weights: str | Path | None = None,
    device: str | None = None,
) -> dict[str, BaseDetector]:
    """Khởi tạo bộ phát hiện (`product` nạp `CLIP_LP` làm mô hình chính + `UFD` đối chiếu, loại bỏ `NPR` gây nhiễu)."""
    choice = model_choice.strip().lower()
    if choice == "mock":
        return {
            "UFD": MockDetector(model_name="UFD", seed=42),
            "NPR": MockDetector(model_name="NPR", seed=99),
        }

    detectors: dict[str, BaseDetector] = {}
    if choice in {"product", "both", "all", "ufd", "clip_lp"}:
        from detectors.ufd_detector import UFDDetector

        detectors["UFD"] = UFDDetector(
            weights_path=ufd_weights,
            device=device,
            auto_download=True,
        )
    if choice in {"both", "all", "npr"}:
        from detectors.npr_detector import NPRDetector

        detectors["NPR"] = NPRDetector(
            weights_path=npr_weights,
            device=device,
            auto_download=True,
        )
    if choice in {"product", "both", "all", "clip_lp"}:
        from detectors.clip_lp_detector import (
            CLIPLinearProbeDetector,
            resolve_default_clip_lp_weights_path,
        )

        lp_path = (
            Path(clip_lp_weights)
            if clip_lp_weights is not None
            else resolve_default_clip_lp_weights_path()
        )
        if lp_path is not None and lp_path.is_file():
            detectors["CLIP_LP"] = CLIPLinearProbeDetector(
                weights_path=lp_path,
                shared_ufd=detectors.get("UFD"),  # type: ignore[arg-type]
                device=device,
            )
            print(f"[OK] Đã kích hoạt thêm mô hình thử nghiệm CLIP_LP từ: {lp_path}")
        elif choice == "clip_lp":
            raise FileNotFoundError(
                "Chưa tìm thấy clip_lp_weights.pth. Hãy chạy bước train CLIP_LP trước."
            )

    if not detectors:
        raise ValueError(
            f"Giá trị model_choice='{model_choice}' không hợp lệ (chọn: both, ufd, npr, clip_lp, mock)."
        )
    return detectors


def build_detector(
    model_choice: str = "ufd",
    weights_path: str | Path | None = None,
    device: str | None = None,
) -> BaseDetector:
    """Hàm tương thích ngược trả về 1 `BaseDetector` đơn lẻ."""
    choice = model_choice.strip().lower()
    if choice == "npr":
        return build_detectors("npr", npr_weights=weights_path, device=device)["NPR"]
    if choice == "mock":
        return MockDetector(model_name="UFD", seed=42)
    return build_detectors("ufd", ufd_weights=weights_path, device=device)["UFD"]


def get_model_thresholds(
    model_name: str,
    thresholds: Mapping[str, tuple[float, float]] | None = None,
    detectors: Mapping[str, BaseDetector] | None = None,
) -> tuple[float, float]:
    """Lấy cặp ngưỡng `(low, high)` đã khóa cho `model_name` (hỗ trợ cả `val_thresholds` của `CLIP_LP`)."""
    resolved = dict(thresholds if thresholds is not None else load_thresholds())
    if detectors is not None:
        for det in detectors.values():
            vt = getattr(det, "val_thresholds", None)
            if det.name not in resolved and isinstance(vt, tuple) and len(vt) == 2:
                resolved[det.name] = (float(vt[0]), float(vt[1]))
    return resolved.get(model_name, (DEFAULT_LOW_THRESHOLD, DEFAULT_HIGH_THRESHOLD))


def _resolve_all_thresholds(
    detectors: Mapping[str, BaseDetector],
    thresholds: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, tuple[float, float]]:
    resolved = dict(thresholds if thresholds is not None else load_thresholds())
    for det in detectors.values():
        vt = getattr(det, "val_thresholds", None)
        if det.name not in resolved and isinstance(vt, tuple) and len(vt) == 2:
            resolved[det.name] = (float(vt[0]), float(vt[1]))
    return resolved


def compute_consensus_label(verdicts: Mapping[str, str]) -> str:
    """Xác định trạng thái Đồng thuận / Bất đồng giữa các mô hình đang bật."""
    if not verdicts:
        return "N/A"
    if len(verdicts) == 1:
        only_model, only_verdict = next(iter(verdicts.items()))
        return f"{only_model}: {only_verdict}"
    unique_v = set(verdicts.values())
    if len(unique_v) == 1:
        return f"Đồng thuận ({len(verdicts)} mô hình): {next(iter(unique_v))}"
    parts = [f"{k}: {v}" for k, v in verdicts.items()]
    return "Bất đồng (" + " | ".join(parts) + ")"


def compute_fft_spectrum(image: Image.Image) -> Image.Image:
    """Tính ảnh phổ tần số FFT 2D (log magnitude) phục vụ quan sát tham khảo.

    Lưu ý: Phổ tần số chỉ dùng để phân tích trực quan, không đủ tự kết luận ảnh là giả.
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    fft_shift = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log1p(np.abs(fft_shift))
    max_val = float(magnitude.max())
    if max_val > 0:
        norm = (magnitude / max_val * 255.0).clip(0, 255).astype(np.uint8)
    else:
        norm = np.zeros_like(magnitude, dtype=np.uint8)
    return Image.fromarray(norm, mode="L").convert("RGB")


def _discover_demo_example_paths() -> list[list[Any]]:
    """Tự động tìm thư mục `demo_examples_20_12` (nếu có) để tạo nút thử nhanh minh họa định tính."""
    here = Path(__file__).resolve().parent
    candidates = (
        here / "demo_examples_20_12",
        here.parent / "demo_examples_20_12",
        Path("/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/demo_examples_20_12"),
        Path("/content/drive/MyDrive/ScamCure Product/demo_examples_20_12"),
        Path("/content/drive/MyDrive/ScamCure/demo_examples_20_12"),
    )
    for folder in candidates:
        if folder.is_dir():
            imgs = sorted(
                p
                for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            if imgs:
                return [[str(p), False] for p in imgs[:10]]
    return []


def apply_image_transform(
    image: Image.Image,
    enable_jpeg: bool = True,
    jpeg_quality: int = 75,
    resize_percent: int = 100,
    crop_percent: int = 100,
) -> tuple[Image.Image, str]:
    """Áp dụng cắt vùng (crop/screenshot PNG), resize (chẵn pixel) và/hoặc nén JPEG bằng Pillow."""
    transformed = image.convert("RGB")
    ops: list[str] = []

    if crop_percent < 100:
        c_scale = max(0.3, min(1.0, crop_percent / 100.0))
        cw = max(16, int(round(transformed.width * c_scale)))
        ch = max(16, int(round(transformed.height * c_scale)))
        cw = cw if cw % 2 == 0 else cw - 1
        ch = ch if ch % 2 == 0 else ch - 1
        left = max(0, (transformed.width - cw) // 2)
        top = max(0, (transformed.height - ch) // 2)
        transformed = transformed.crop((left, top, left + cw, top + ch))
        ops.append(f"Crop trung tâm {crop_percent}% ({cw}x{ch})")

    if resize_percent < 100:
        scale = max(0.1, min(1.0, resize_percent / 100.0))
        raw_w = max(16, int(round(transformed.width * scale)))
        raw_h = max(16, int(round(transformed.height * scale)))
        new_w = raw_w if raw_w % 2 == 0 else raw_w + 1
        new_h = raw_h if raw_h % 2 == 0 else raw_h + 1
        transformed = transformed.resize((new_w, new_h), Image.Resampling.LANCZOS)
        ops.append(f"Resize {resize_percent}% ({new_w}x{new_h})")

    if enable_jpeg:
        quality = max(10, min(100, int(jpeg_quality)))
        buf = io.BytesIO()
        transformed.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as reloaded:
            transformed = reloaded.convert("RGB")
        ops.append(f"JPEG quality={quality}")
    elif crop_percent < 100:
        # Mô phỏng luồng chụp vùng màn hình (captureVisibleTab -> canvas PNG mất metadata gốc)
        buf = io.BytesIO()
        transformed.save(buf, format="PNG")
        buf.seek(0)
        with Image.open(buf) as reloaded:
            transformed = reloaded.convert("RGB")
        ops.append("PNG screenshot/crop (mất metadata gốc)")

    desc = " + ".join(ops) if ops else "Không biến đổi (ảnh gốc)"
    return transformed, desc


def analyze_single_dual(
    image: Image.Image | None,
    show_fft: bool,
    detectors: Mapping[str, BaseDetector],
    thresholds: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[
    str,
    str,
    float | None,
    float | None,
    str,
    float | None,
    float | None,
    list[list[Any]],
    str,
    Image.Image | None,
]:
    """Chạy đối chiếu song song `UFD` vs `NPR` trên 1 ảnh."""
    if image is None:
        return (
            "Vui lòng tải lên một ảnh để kiểm tra.",
            "N/A",
            None,
            None,
            "N/A",
            None,
            None,
            [],
            "",
            None,
        )

    rgb_image = image.convert("RGB")
    resolved_thresholds = _resolve_all_thresholds(detectors, thresholds)

    verdicts: dict[str, str] = {}
    scores: dict[str, float] = {}
    latencies: dict[str, float] = {}
    compare_rows: list[list[Any]] = []

    for key in ("UFD", "NPR", "CLIP_LP"):
        det = detectors.get(key)
        if det is None:
            continue
        res = det.predict_single(rgb_image)
        model_name = res["model"]
        sc = float(res["score"])
        lat = float(res["latency_ms"])
        verdict = classify_with_uncertainty(
            sc,
            model_name=model_name,
            thresholds=resolved_thresholds,
        )
        low_t, high_t = get_model_thresholds(model_name, resolved_thresholds, detectors)

        verdicts[key] = verdict
        scores[key] = round(sc, 6)
        latencies[key] = round(lat, 2)
        display_name = (
            f"{model_name} (Thử nghiệm Đa nguồn)" if key == "CLIP_LP" else model_name
        )
        compare_rows.append(
            [
                display_name,
                round(sc, 6),
                f"[{low_t:.6f}, {high_t:.6f}]",
                verdict,
                round(lat, 2),
            ]
        )

    consensus_str = compute_consensus_label(verdicts)
    is_agreed = len(set(verdicts.values())) == 1 and len(verdicts) >= 2
    badge = "ĐỒNG THUẬN" if is_agreed else ("BẤT ĐỒNG" if len(verdicts) >= 2 else "ĐƠN MÔ HÌNH")

    detail_lines = [
        f"### Trạng thái đối chiếu: **{badge}** — {consensus_str}",
        f"- **Kích thước ảnh đầu vào:** `{rgb_image.width} x {rgb_image.height} px`",
        "- **Quy tắc phân loại 3 mức (ngưỡng chọn trên tập `val`):** "
        f"`score <= low` → **{LABEL_NO_AI_SIGNAL}** | `score >= high` → **{LABEL_AI_SIGNAL}** | "
        f"`low < score < high` → **{LABEL_UNCERTAIN}**.",
    ]
    if "CLIP_LP" in detectors:
        lp_note = getattr(detectors["CLIP_LP"], "training_note", "")
        if lp_note:
            detail_lines.append(f"- **Mô hình thử nghiệm `CLIP_LP`:** {lp_note}")
    if not is_agreed and len(verdicts) == 2:
        detail_lines.append(
            "- **Gợi ý giải thích khi Bất đồng:** `UFD` dựa trên đặc trưng ngữ nghĩa mức cao của "
            "`CLIP:ViT-L/14` (ổn định hơn trước nén JPEG & resize), trong khi `NPR` kiểm tra tương quan "
            "pixel lân cận `2x2` và có độ nhạy rất khác nhau theo điều kiện tiền xử lý."
        )

    if LABEL_AI_SIGNAL in verdicts.values():
        detail_lines.append(
            f"- **⚠️ Giới hạn kết luận khi `{LABEL_AI_SIGNAL}`:** Kết quả này **KHÔNG đồng nghĩa người dùng "
            "hoặc giao dịch là lừa đảo** (mô hình vẫn có cảnh báo nhầm trên ảnh thật, ví dụ 4.03% tổng tập test "
            "của UFD và lên tới 5.50% ở JPEG50 / 7.33% ở NPR JPEG90). Cần kiểm chứng độc lập nguồn gốc và giao dịch."
        )
    if LABEL_NO_AI_SIGNAL in verdicts.values() or LABEL_UNCERTAIN in verdicts.values():
        detail_lines.append(
            f"- **⚠️ Giới hạn kết luận khi `{LABEL_NO_AI_SIGNAL}` / `{LABEL_UNCERTAIN}`:** Kết quả này "
            "**KHÔNG xác nhận bức ảnh là ảnh thật hay giao dịch an toàn** — ảnh vẫn có thể được tạo hoặc chỉnh sửa "
            "bằng AI (trên tập test GenImage, UFD bỏ sót 48.43% ảnh AI về nhánh chưa phát hiện và 39.00% chưa kết luận)."
        )
    detail_lines.append(
        "- **Giới hạn với nguồn sinh ảnh mới & ảnh chụp màn hình/crop:** Hai mô hình pretrained hiện tại chỉ mới được "
        "đánh giá trên tập con ảnh tổng hợp toàn phần **GenImage** — **chưa được kiểm chứng hoặc hiệu chuẩn** trên các "
        "hệ thống sinh ảnh mới (như ChatGPT / GPT-Image / DALL·E 3, Gemini / Imagen 3, Flux...), ảnh chụp màn hình/cắt vùng "
        "(`screenshot / crop`), deepfake ghép mặt, ảnh chỉnh sửa cục bộ hay giấy tờ giả. Theo bài báo gốc "
        "[UFD (Ojha et al., CVPR 2023)](https://arxiv.org/abs/2302.10174), ảnh từ generator chưa từng thấy hoàn toàn có thể "
        "rơi vào nhánh chưa phát hiện dấu hiệu AI."
    )

    fft_img = compute_fft_spectrum(rgb_image) if show_fft else None
    return (
        consensus_str,
        verdicts.get("UFD", "Không bật"),
        scores.get("UFD"),
        latencies.get("UFD"),
        verdicts.get("NPR", "Không bật"),
        scores.get("NPR"),
        latencies.get("NPR"),
        compare_rows,
        "\n".join(detail_lines),
        fft_img,
    )


def analyze_batch_dual(
    files: Sequence[Any] | None,
    detectors: Mapping[str, BaseDetector],
    thresholds: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[list[list[Any]], str, str | None]:
    """Chạy `predict_batch` song song cho nhiều ảnh và xuất báo cáo `.csv`."""
    if not files:
        return [], "Vui lòng tải lên ít nhất 1 ảnh để kiểm tra hàng loạt.", None

    resolved_thresholds = thresholds if thresholds is not None else load_thresholds()
    loaded_names: list[str] = []
    pil_images: list[Image.Image] = []
    skipped: list[str] = []

    for item in files:
        raw_path = getattr(item, "name", item)
        path = Path(str(raw_path))
        try:
            with Image.open(path) as img:
                pil_images.append(img.convert("RGB"))
                loaded_names.append(path.name)
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{path.name} ({exc})")

    if not pil_images:
        msg = "Không đọc được ảnh hợp lệ nào."
        if skipped:
            msg += f" File lỗi: {', '.join(skipped)}"
        return [], msg, None

    batch_preds: dict[str, list[Any]] = {}
    for key in ("UFD", "NPR"):
        det = detectors.get(key)
        if det is not None:
            batch_preds[key] = det.predict_batch(pil_images)

    table_rows: list[list[Any]] = []
    counts_by_model: dict[str, Counter[str]] = {"UFD": Counter(), "NPR": Counter()}
    agree_count = 0
    dual_active = "UFD" in batch_preds and "NPR" in batch_preds

    for idx, fname in enumerate(loaded_names):
        row_verdicts: dict[str, str] = {}
        ufd_sc: Any = "N/A"
        ufd_vd = "N/A"
        ufd_lat: Any = "N/A"
        npr_sc: Any = "N/A"
        npr_vd = "N/A"
        npr_lat: Any = "N/A"

        if "UFD" in batch_preds:
            r_u = batch_preds["UFD"][idx]
            ufd_sc = round(float(r_u["score"]), 6)
            ufd_lat = round(float(r_u["latency_ms"]), 2)
            ufd_vd = classify_with_uncertainty(
                r_u["score"], model_name=r_u["model"], thresholds=resolved_thresholds
            )
            counts_by_model["UFD"][ufd_vd] += 1
            row_verdicts["UFD"] = ufd_vd

        if "NPR" in batch_preds:
            r_n = batch_preds["NPR"][idx]
            npr_sc = round(float(r_n["score"]), 6)
            npr_lat = round(float(r_n["latency_ms"]), 2)
            npr_vd = classify_with_uncertainty(
                r_n["score"], model_name=r_n["model"], thresholds=resolved_thresholds
            )
            counts_by_model["NPR"][npr_vd] += 1
            row_verdicts["NPR"] = npr_vd

        if dual_active:
            if ufd_vd == npr_vd:
                agree_count += 1
                cmp_status = "Đồng thuận"
            else:
                cmp_status = "Bất đồng"
        else:
            cmp_status = compute_consensus_label(row_verdicts)

        table_rows.append(
            [fname, ufd_sc, ufd_vd, ufd_lat, npr_sc, npr_vd, npr_lat, cmp_status]
        )

    tmp_file = tempfile.NamedTemporaryFile(
        mode="w",
        prefix="scamcure_dual_report_",
        suffix=".csv",
        encoding="utf-8-sig",
        newline="",
        delete=False,
    )
    with tmp_file:
        writer = csv.writer(tmp_file)
        writer.writerow(BATCH_DUAL_HEADERS)
        writer.writerows(table_rows)

    n_imgs = len(table_rows)
    summary_lines = [f"### Tóm tắt kiểm tra hàng loạt ({n_imgs} ảnh)"]
    for key in ("UFD", "NPR"):
        if key in batch_preds:
            c = counts_by_model[key]
            avg_lat = sum(float(x["latency_ms"]) for x in batch_preds[key]) / max(1, n_imgs)
            summary_lines.append(
                f"- **`{key}`:** {LABEL_AI_SIGNAL} = **{c[LABEL_AI_SIGNAL]}** | "
                f"{LABEL_NO_AI_SIGNAL} = **{c[LABEL_NO_AI_SIGNAL]}** | "
                f"{LABEL_UNCERTAIN} = **{c[LABEL_UNCERTAIN]}** "
                f"*(throughput quy đổi batch: `{avg_lat:.2f} ms/ảnh`)*"
            )
    if dual_active:
        summary_lines.append(
            f"- **Tỷ lệ Đồng thuận (`UFD` == `NPR`):** "
            f"**`{agree_count}/{n_imgs}` (`{agree_count / max(1, n_imgs):.1%}`)**"
        )
    if skipped:
        summary_lines.append(f"- **File bỏ qua do lỗi đọc:** {', '.join(skipped)}")
    summary_lines.append(
        "- **⚠️ Giới hạn sử dụng:** Nhãn *Chưa phát hiện dấu hiệu AI* **không xác nhận ảnh thật hay giao dịch an toàn** "
        "(ảnh vẫn có thể do AI tạo/chỉnh sửa); nhãn *Có dấu hiệu ảnh AI* **không đủ kết luận cá nhân hay giao dịch lừa đảo**."
    )

    return table_rows, "\n".join(summary_lines), tmp_file.name


def compare_before_after_dual(
    image: Image.Image | None,
    enable_jpeg: bool,
    jpeg_quality: int,
    resize_percent: int,
    detectors: Mapping[str, BaseDetector],
    thresholds: Mapping[str, tuple[float, float]] | None = None,
    crop_percent: int = 100,
) -> tuple[Image.Image | None, Image.Image | None, list[list[Any]], str]:
    """So sánh độ ổn định của cả `UFD` và `NPR` trước và sau khi crop / nén JPEG / resize."""
    if image is None:
        return None, None, [], "Vui lòng tải lên 1 ảnh gốc để mô phỏng nén JPEG / resize / crop."

    orig_rgb = image.convert("RGB")
    deg_rgb, transform_desc = apply_image_transform(
        orig_rgb,
        enable_jpeg=enable_jpeg,
        jpeg_quality=jpeg_quality,
        resize_percent=resize_percent,
        crop_percent=crop_percent,
    )
    resolved_thresholds = _resolve_all_thresholds(detectors, thresholds)

    rows: list[list[Any]] = []
    verdicts_orig: dict[str, str] = {}
    verdicts_deg: dict[str, str] = {}
    stability_notes: list[str] = []

    for key in ("UFD", "NPR", "CLIP_LP"):
        det = detectors.get(key)
        if det is None:
            continue
        res_o = det.predict_single(orig_rgb)
        res_d = det.predict_single(deg_rgb)
        sc_o = float(res_o["score"])
        sc_d = float(res_d["score"])

        vd_o = classify_with_uncertainty(
            sc_o, model_name=res_o["model"], thresholds=resolved_thresholds
        )
        vd_d = classify_with_uncertainty(
            sc_d, model_name=res_d["model"], thresholds=resolved_thresholds
        )
        verdicts_orig[key] = vd_o
        verdicts_deg[key] = vd_d

        delta = sc_d - sc_o
        stable_str = (
            "Ổn định (giữ nguyên)"
            if vd_o == vd_d
            else f"Đổi kết luận ({vd_o} -> {vd_d})"
        )
        rows.append(
            [
                res_o["model"],
                round(sc_o, 6),
                vd_o,
                round(sc_d, 6),
                vd_d,
                f"{delta:+.6f}",
                stable_str,
            ]
        )
        stability_notes.append(
            f"- **`{res_o['model']}`:** `{sc_o:.6f}` ({vd_o}) → `{sc_d:.6f}` ({vd_d}) | "
            f"`Δ score = {delta:+.6f}` → **{stable_str}**"
        )

    summary_lines = [
        f"### Kết quả mô phỏng biến đổi: `{transform_desc}`",
        f"- **Kích thước ảnh:** `{orig_rgb.width}x{orig_rgb.height}` → `{deg_rgb.width}x{deg_rgb.height}`",
        *stability_notes,
        f"- **Đối chiếu trước biến đổi:** {compute_consensus_label(verdicts_orig)}",
        f"- **Đối chiếu sau biến đổi:** {compute_consensus_label(verdicts_deg)}",
        "- **⚠️ Lưu ý diễn giải:** Nhãn *Chưa phát hiện dấu hiệu AI theo mô hình này* không xác nhận ảnh thật; "
        "nhãn *Có dấu hiệu ảnh AI* không đủ kết luận hành vi hay giao dịch lừa đảo.",
    ]
    return orig_rgb, deg_rgb, rows, "\n".join(summary_lines)


def build_demo(
    detectors: Mapping[str, BaseDetector] | None = None,
    detector: BaseDetector | None = None,
):
    """Dựng giao diện Gradio Blocks 3 tab đối chiếu song song `UFD` vs `NPR`."""
    import gradio as gr

    if detectors is not None:
        active_detectors = dict(detectors)
    elif detector is not None:
        active_detectors = {detector.name: detector}
    else:
        active_detectors = build_detectors("both")

    thresholds = _resolve_all_thresholds(active_detectors)
    model_badges: list[str] = []
    for k, det in active_detectors.items():
        low_t, high_t = get_model_thresholds(det.name, thresholds, active_detectors)
        if isinstance(det, MockDetector):
            model_badges.append(f"`{k}` *(MockDetector, ngưỡng `[{low_t:.6f}, {high_t:.6f}]`)*")
        else:
            dev = getattr(det, "device", "cpu")
            model_badges.append(
                f"**`{k}`** *(thiết bị: `{dev}`, ngưỡng khóa: `[{low_t:.6f}, {high_t:.6f}]`)*"
            )

    with gr.Blocks(title="ScamCure — Kiểm tra dấu hiệu ảnh tĩnh sinh bởi AI (UFD vs NPR)") as demo:
        gr.Markdown(
            "# ScamCure — Thử Nghiệm Kiểm Tra Dấu Hiệu Ảnh Tĩnh Sinh Bởi AI (`UFD` vs `NPR`)\n"
            "Hệ thống đối chiếu song song: " + " | ".join(model_badges) + "\n\n"
            "> **Lưu ý điểm số & Nhãn quyết định:** Con số đầu ra là **Điểm nghi ngờ** (`score`), "
            "**không phải xác suất** đã hiệu chỉnh. Ba nhãn đầu ra gồm: **`Có dấu hiệu ảnh AI`**, "
            "**`Chưa đủ cơ sở kết luận`**, và **`Chưa phát hiện dấu hiệu AI theo mô hình này`**.\n>\n"
            "> **⚠️ Giới hạn phạm vi & Cảnh báo sử dụng bắt buộc:**\n"
            "> 1. **Không xác nhận ảnh thật / giao dịch an toàn:** Nhãn *\"Chưa phát hiện dấu hiệu AI theo mô hình này\"* "
            "**không có nghĩa bức ảnh là ảnh thật và ảnh thật cũng không xác nhận giao dịch an toàn** — ảnh vẫn có thể được tạo "
            "hoặc chỉnh sửa bằng AI (trên tập `test` GenImage, `UFD` chỉ phát hiện `12.57%` toàn lớp AI, bỏ sót `48.43%` về nhánh chưa phát hiện và `39.00%` chưa kết luận).\n"
            "> 2. **Không kết luận lừa đảo:** Nhãn *\"Có dấu hiệu ảnh AI\"* (kể cả khi ảnh đúng là do AI tạo) "
            "**không tự đồng nghĩa với người gửi hay giao dịch là lừa đảo**; mô hình cũng có cảnh báo nhầm trên ảnh thật.\n"
            "> 3. **Giới hạn với nguồn sinh ảnh mới (ChatGPT, Gemini...) & ảnh chụp màn hình/crop:** Mô hình hiện tại chỉ mới được đánh giá "
            "trên tập con **GenImage** — **chưa được kiểm chứng** trên các bộ sinh ảnh mới chưa có trong tập đánh giá "
            "(như ChatGPT / GPT-Image, Gemini / Imagen 3, Flux...), ảnh chụp màn hình / cắt vùng (`screenshot/crop`), deepfake ghép mặt, "
            "ảnh chỉnh sửa cục bộ hay giấy tờ giả. Tài liệu gốc [UFD (CVPR 2023)](https://arxiv.org/abs/2302.10174) cũng chỉ rõ ảnh từ generator mới có thể rơi vào nhánh chưa phát hiện."
        )

        demo_example_rows = _discover_demo_example_paths()

        with gr.Tab("1. Kiểm tra 1 ảnh (UFD vs NPR)"):
            with gr.Row():
                with gr.Column(scale=1):
                    single_input = gr.Image(type="pil", label="Tải ảnh cần kiểm tra")
                    show_fft_cb = gr.Checkbox(
                        value=False,
                        label="Hiển thị phổ tần số FFT 2D (chỉ dùng quan sát tham khảo)",
                    )
                    single_btn = gr.Button("Phân tích song song (UFD & NPR)", variant="primary")
                with gr.Column(scale=1):
                    consensus_box = gr.Textbox(
                        label="Trạng thái Đối chiếu (Đồng thuận / Bất đồng)",
                        interactive=False,
                    )
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("#### Mô hình nền `UFD` (`CLIP:ViT-L/14`)")
                            ufd_verdict_box = gr.Textbox(label="Kết luận (UFD)", interactive=False)
                            ufd_score_box = gr.Number(
                                label="Điểm nghi ngờ (UFD)", precision=6, interactive=False
                            )
                            ufd_lat_box = gr.Number(
                                label="Thời gian xử lý UFD (ms)", interactive=False
                            )
                        with gr.Column(scale=1):
                            gr.Markdown("#### Mô hình đối chiếu `NPR` (`Pixel 2x2`)")
                            npr_verdict_box = gr.Textbox(label="Kết luận (NPR)", interactive=False)
                            npr_score_box = gr.Number(
                                label="Điểm nghi ngờ (NPR)", precision=6, interactive=False
                            )
                            npr_lat_box = gr.Number(
                                label="Thời gian xử lý NPR (ms)", interactive=False
                            )
                    single_table = gr.Dataframe(
                        headers=SINGLE_COMPARE_HEADERS,
                        datatype=["str", "number", "str", "str", "number"],
                        label="Bảng đối chiếu chi tiết & Ngưỡng đã khóa",
                        interactive=False,
                    )
                    single_detail = gr.Markdown()
                    fft_output = gr.Image(
                        type="pil",
                        label="Phổ tần số FFT 2D (tham khảo — không đủ tự kết luận ảnh giả)",
                    )

            single_btn.click(
                fn=lambda img, fft: analyze_single_dual(img, fft, active_detectors),
                inputs=[single_input, show_fft_cb],
                outputs=[
                    consensus_box,
                    ufd_verdict_box,
                    ufd_score_box,
                    ufd_lat_box,
                    npr_verdict_box,
                    npr_score_box,
                    npr_lat_box,
                    single_table,
                    single_detail,
                    fft_output,
                ],
            )
            if demo_example_rows:
                gr.Markdown(
                    "**Ví dụ minh họa định tính có sẵn (`demo_examples_20_12`):** Gồm cả ca khớp, vùng chưa kết luận, "
                    "**cảnh báo nhầm (`FP`)** và **bỏ lọt (`FN`)** — *chỉ dùng minh họa hành vi giao diện, không dùng để suy rộng hiệu năng*."
                )
                gr.Examples(
                    examples=demo_example_rows,
                    inputs=[single_input, show_fft_cb],
                    label="Chọn nhanh 1 trong 10 ảnh minh họa (sau khi chọn, bấm 'Phân tích song song')",
                )

        with gr.Tab("2. Kiểm tra nhiều ảnh & Tải báo cáo (.csv)"):
            batch_input = gr.File(
                file_count="multiple",
                file_types=["image"],
                label="Tải lên nhiều ảnh (JPG / PNG / WebP)",
            )
            batch_btn = gr.Button("Chạy kiểm tra hàng loạt (UFD & NPR)", variant="primary")
            batch_summary = gr.Markdown()
            batch_table = gr.Dataframe(
                headers=BATCH_DUAL_HEADERS,
                label="Bảng kết quả đối chiếu hàng loạt",
                interactive=False,
            )
            batch_download = gr.File(label="Tải báo cáo kết quả đối chiếu (.csv)")

            batch_btn.click(
                fn=lambda files: analyze_batch_dual(files, active_detectors),
                inputs=[batch_input],
                outputs=[batch_table, batch_summary, batch_download],
            )

        with gr.Tab("3. Mô phỏng Nén JPEG, Resize & Crop/Screenshot (Kiểm thử độ bền)"):
            with gr.Row():
                with gr.Column(scale=1):
                    cmp_input = gr.Image(type="pil", label="Tải ảnh gốc")
                    gr.Markdown("**Chọn nhanh kịch bản mô phỏng:**")
                    with gr.Row():
                        preset_q90 = gr.Button("Nén nhẹ (JPEG 90)", size="sm")
                        preset_q75 = gr.Button("Mạng xã hội (JPEG 75)", size="sm")
                        preset_q50 = gr.Button("Nén mạnh (JPEG 50)", size="sm")
                        preset_r50 = gr.Button("Thu nhỏ (Resize 50%)", size="sm")
                        preset_crop70 = gr.Button("Crop/Screenshot (70% PNG)", size="sm")
                    enable_jpeg_cb = gr.Checkbox(value=True, label="Áp dụng nén JPEG")
                    jpeg_slider = gr.Slider(
                        minimum=30,
                        maximum=100,
                        step=5,
                        value=75,
                        label="Chất lượng JPEG (Quality)",
                    )
                    resize_slider = gr.Slider(
                        minimum=25,
                        maximum=100,
                        step=5,
                        value=100,
                        label="Tỷ lệ kích thước (Resize %)",
                    )
                    crop_slider = gr.Slider(
                        minimum=50,
                        maximum=100,
                        step=5,
                        value=100,
                        label="Tỷ lệ cắt vùng trung tâm — mô phỏng Crop / Screenshot (%)",
                    )
                    cmp_btn = gr.Button(
                        "So sánh Trước / Sau biến đổi (UFD vs NPR)", variant="primary"
                    )
                with gr.Column(scale=1):
                    with gr.Row():
                        cmp_orig_img = gr.Image(type="pil", label="Ảnh gốc")
                        cmp_deg_img = gr.Image(type="pil", label="Ảnh sau biến đổi")
                    cmp_summary = gr.Markdown()
                    cmp_table = gr.Dataframe(
                        headers=TRANSFORM_COMPARE_HEADERS,
                        label="Độ ổn định Điểm nghi ngờ & Kết luận (UFD vs NPR)",
                        interactive=False,
                    )

            preset_q90.click(
                fn=lambda: (True, 90, 100, 100),
                inputs=[],
                outputs=[enable_jpeg_cb, jpeg_slider, resize_slider, crop_slider],
            )
            preset_q75.click(
                fn=lambda: (True, 75, 100, 100),
                inputs=[],
                outputs=[enable_jpeg_cb, jpeg_slider, resize_slider, crop_slider],
            )
            preset_q50.click(
                fn=lambda: (True, 50, 100, 100),
                inputs=[],
                outputs=[enable_jpeg_cb, jpeg_slider, resize_slider, crop_slider],
            )
            preset_r50.click(
                fn=lambda: (False, 95, 50, 100),
                inputs=[],
                outputs=[enable_jpeg_cb, jpeg_slider, resize_slider, crop_slider],
            )
            preset_crop70.click(
                fn=lambda: (False, 95, 100, 70),
                inputs=[],
                outputs=[enable_jpeg_cb, jpeg_slider, resize_slider, crop_slider],
            )

            cmp_btn.click(
                fn=lambda img, ej, jq, rp, cp: compare_before_after_dual(
                    img, ej, jq, rp, active_detectors, crop_percent=cp
                ),
                inputs=[cmp_input, enable_jpeg_cb, jpeg_slider, resize_slider, crop_slider],
                outputs=[cmp_orig_img, cmp_deg_img, cmp_table, cmp_summary],
            )

    return demo


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Chạy giao diện web Gradio ScamCure (Mốc 3: đối chiếu song song UFD vs NPR)."
    )
    parser.add_argument(
        "--model",
        choices=("product", "both", "all", "ufd", "npr", "clip_lp", "mock"),
        default="product",
        help="Chế độ mô hình: 'product' (mặc định: CLIP_LP chính + UFD đối chiếu, tắt NPR), 'both' (thêm NPR cho nghiên cứu), 'ufd', 'npr', hoặc 'mock'.",
    )
    parser.add_argument(
        "--ufd-weights",
        "--weights-path",
        dest="ufd_weights",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới `fc_weights.pth` của UFD.",
    )
    parser.add_argument(
        "--npr-weights",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới `NPR.pth` của NPR.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị suy luận: auto, cuda, hoặc cpu (mặc định: auto).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Tạo link public Gradio (dùng khi chạy trên Google Colab).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Cổng server cục bộ (mặc định: 7860).",
    )
    args = parser.parse_args(argv)

    detectors = build_detectors(
        model_choice=args.model,
        ufd_weights=args.ufd_weights,
        npr_weights=args.npr_weights,
        device=args.device,
    )
    demo = build_demo(detectors=detectors)
    from extension_api import register_extension_api_routes, register_web_ui_routes

    fastapi_app, local_url, share_url = demo.launch(
        server_port=args.port,
        share=args.share,
        prevent_thread_lock=True,
    )
    register_extension_api_routes(fastapi_app, detectors=detectors)
    ui_root = register_web_ui_routes(fastapi_app)
    base_api_url = (share_url or local_url or f"http://127.0.0.1:{args.port}").rstrip("/")
    if ui_root is not None:
        print(f"[ScamCure Web UI] Giao diện chính: {base_api_url}/ui/")
    print(f"[ScamCure Extension API] Health check: {base_api_url}/api/ext/health")
    print(f"[ScamCure Extension API] Analyze POST: {base_api_url}/api/ext/analyze (stores_images=False)")
    demo.block_thread()


if __name__ == "__main__":
    main()
