"""Ứng dụng web Gradio — Dự án `scamcure` (Mốc 1 — Tích hợp `UFDDetector`).

Tính năng bản đầu tiên (bám sát hợp đồng `contracts.py` và góp ý của mentor):
1. Kiểm tra 1 ảnh: hiển thị "Điểm nghi ngờ" (`score`), kết luận 3 mức, `latency_ms`,
   và tùy chọn xem phổ tần số FFT 2D (chỉ mang tính quan sát tham khảo).
2. Kiểm tra nhiều ảnh (Batch): chạy `predict_batch`, thống kê tổng hợp và xuất báo cáo `.csv`.
3. So sánh Trước / Sau biến đổi: áp dụng nén JPEG và/hoặc resize ngay trên giao diện
   để kiểm tra độ ổn định của điểm nghi ngờ và kết luận.

Mặc định ứng dụng khởi tạo mô hình thật `UFDDetector` (`CLIP:ViT-L/14` đóng băng +
`fc_weights.pth`). Có thể truyền `--model mock` khi cần kiểm thử nhanh giao diện.
"""

from __future__ import annotations

import argparse
import csv
import io
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from contracts import (
    BaseDetector,
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    classify_with_uncertainty,
    load_thresholds,
)
from detectors.mock_detector import MockDetector

BATCH_TABLE_HEADERS = [
    "Tên file",
    "Mô hình",
    "Điểm nghi ngờ",
    "Kết luận",
    "Thời gian xử lý (ms)",
]

COMPARE_TABLE_HEADERS = [
    "Phiên bản ảnh",
    "Kích thước (px)",
    "Mô hình",
    "Điểm nghi ngờ",
    "Kết luận",
    "Thời gian xử lý (ms)",
]


def build_detector(
    model_choice: str = "ufd",
    weights_path: str | Path | None = None,
    device: str | None = None,
) -> BaseDetector:
    """Khởi tạo detector mặc định cho giao diện.

    Mặc định nạp mô hình thật `UFDDetector` (`CLIP:ViT-L/14` đóng băng + `fc_weights.pth`).
    Truyền `model_choice="mock"` nếu muốn chạy thử giao diện không cần GPU/CLIP.
    """
    choice = model_choice.strip().lower()
    if choice == "mock":
        return MockDetector(model_name="UFD")
    if choice == "ufd":
        from detectors.ufd_detector import UFDDetector

        return UFDDetector(weights_path=weights_path, device=device, auto_download=True)
    raise ValueError(f"Mô hình không hợp lệ: '{model_choice}' (chọn 'ufd' hoặc 'mock').")


def get_model_thresholds(
    model_name: str,
    thresholds: dict[str, tuple[float, float]] | None = None,
) -> tuple[float, float]:
    """Lấy cặp ngưỡng (low, high) cho `model_name` từ `configs/thresholds.json`."""
    resolved = thresholds if thresholds is not None else load_thresholds()
    return resolved.get(model_name, (DEFAULT_LOW_THRESHOLD, DEFAULT_HIGH_THRESHOLD))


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


def apply_image_transform(
    image: Image.Image,
    enable_jpeg: bool = True,
    jpeg_quality: int = 75,
    resize_percent: int = 100,
) -> tuple[Image.Image, str]:
    """Áp dụng resize và/hoặc nén JPEG bằng Pillow để kiểm thử độ ổn định."""
    transformed = image.convert("RGB")
    ops: list[str] = []

    if resize_percent < 100:
        scale = max(0.1, min(1.0, resize_percent / 100.0))
        new_w = max(16, int(round(transformed.width * scale)))
        new_h = max(16, int(round(transformed.height * scale)))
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

    desc = " + ".join(ops) if ops else "Không biến đổi (ảnh gốc)"
    return transformed, desc


def analyze_single_image(
    image: Image.Image | None,
    show_fft: bool,
    detector: BaseDetector,
    thresholds: dict[str, tuple[float, float]] | None = None,
) -> tuple[str, float | None, float | None, str, Image.Image | None]:
    """Chạy suy luận cho 1 ảnh và trả về kết quả hiển thị."""
    if image is None:
        return "Vui lòng tải lên một ảnh để kiểm tra.", None, None, "", None

    rgb_image = image.convert("RGB")
    resolved_thresholds = thresholds if thresholds is not None else load_thresholds()
    res = detector.predict_single(rgb_image)
    verdict = classify_with_uncertainty(
        res["score"],
        model_name=res["model"],
        thresholds=resolved_thresholds,
    )
    low_t, high_t = get_model_thresholds(res["model"], resolved_thresholds)

    detail_md = (
        f"### Kết luận: **{verdict}**\n"
        f"- **Mô hình:** `{res['model']}`\n"
        f"- **Điểm nghi ngờ:** `{res['score']:.4f}` *(không phải xác suất đã hiệu chỉnh)*\n"
        f"- **Ngưỡng áp dụng (`configs/thresholds.json`):** "
        f"`<= {low_t:.2f}` → Ảnh thật | `>= {high_t:.2f}` → AI / Deepfake | "
        f"ở giữa → Chưa đủ cơ sở kết luận\n"
        f"- **Thời gian xử lý:** `{res['latency_ms']:.2f} ms`\n"
        f"- **Kích thước ảnh:** `{rgb_image.width} x {rgb_image.height} px`"
    )

    fft_img = compute_fft_spectrum(rgb_image) if show_fft else None
    return verdict, float(res["score"]), float(res["latency_ms"]), detail_md, fft_img


def analyze_batch_images(
    files: Sequence[Any] | None,
    detector: BaseDetector,
    thresholds: dict[str, tuple[float, float]] | None = None,
) -> tuple[list[list[Any]], str, str | None]:
    """Chạy `predict_batch` cho nhiều ảnh và tạo file báo cáo CSV để tải về."""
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

    results = detector.predict_batch(pil_images)
    table_rows: list[list[Any]] = []
    verdict_counts: Counter[str] = Counter()
    latencies: list[float] = []

    for fname, res in zip(loaded_names, results):
        verdict = classify_with_uncertainty(
            res["score"],
            model_name=res["model"],
            thresholds=resolved_thresholds,
        )
        verdict_counts[verdict] += 1
        latencies.append(float(res["latency_ms"]))
        table_rows.append(
            [
                fname,
                res["model"],
                round(float(res["score"]), 4),
                verdict,
                round(float(res["latency_ms"]), 2),
            ]
        )

    # Xuất báo cáo CSV tạm để người dùng tải trực tiếp từ Gradio
    tmp_file = tempfile.NamedTemporaryFile(
        mode="w",
        prefix="scamcure_report_",
        suffix=".csv",
        encoding="utf-8-sig",
        newline="",
        delete=False,
    )
    with tmp_file:
        writer = csv.writer(tmp_file)
        writer.writerow(BATCH_TABLE_HEADERS)
        writer.writerows(table_rows)

    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    summary_lines = [
        f"### Tóm tắt kết quả ({len(table_rows)} ảnh)",
        f"- **AI / Deepfake:** {verdict_counts['AI / Deepfake']}",
        f"- **Ảnh thật:** {verdict_counts['Ảnh thật']}",
        f"- **Chưa đủ cơ sở kết luận:** {verdict_counts['Chưa đủ cơ sở kết luận']}",
        f"- **Thời gian xử lý trung bình:** `{avg_latency:.2f} ms/ảnh`",
    ]
    if skipped:
        summary_lines.append(f"- **File bỏ qua do lỗi đọc:** {', '.join(skipped)}")

    return table_rows, "\n".join(summary_lines), tmp_file.name


def compare_before_after_transform(
    image: Image.Image | None,
    enable_jpeg: bool,
    jpeg_quality: int,
    resize_percent: int,
    detector: BaseDetector,
    thresholds: dict[str, tuple[float, float]] | None = None,
) -> tuple[Image.Image | None, Image.Image | None, list[list[Any]], str]:
    """So sánh kết quả detector trên cùng 1 ảnh trước và sau nén JPEG / resize."""
    if image is None:
        return None, None, [], "Vui lòng tải lên 1 ảnh gốc để so sánh trước/sau biến đổi."

    orig_rgb = image.convert("RGB")
    deg_rgb, transform_desc = apply_image_transform(
        orig_rgb,
        enable_jpeg=enable_jpeg,
        jpeg_quality=jpeg_quality,
        resize_percent=resize_percent,
    )

    resolved_thresholds = thresholds if thresholds is not None else load_thresholds()
    res_orig = detector.predict_single(orig_rgb)
    res_deg = detector.predict_single(deg_rgb)

    verdict_orig = classify_with_uncertainty(
        res_orig["score"],
        model_name=res_orig["model"],
        thresholds=resolved_thresholds,
    )
    verdict_deg = classify_with_uncertainty(
        res_deg["score"],
        model_name=res_deg["model"],
        thresholds=resolved_thresholds,
    )

    delta_score = float(res_deg["score"]) - float(res_orig["score"])
    stability = (
        "**Ổn định** (kết luận giữ nguyên sau biến đổi)"
        if verdict_orig == verdict_deg
        else f"**Nhạy cảm với biến đổi** (kết luận đổi từ `{verdict_orig}` sang `{verdict_deg}`)"
    )

    rows = [
        [
            "Ảnh gốc",
            f"{orig_rgb.width}x{orig_rgb.height}",
            res_orig["model"],
            round(float(res_orig["score"]), 4),
            verdict_orig,
            round(float(res_orig["latency_ms"]), 2),
        ],
        [
            f"Sau biến đổi ({transform_desc})",
            f"{deg_rgb.width}x{deg_rgb.height}",
            res_deg["model"],
            round(float(res_deg["score"]), 4),
            verdict_deg,
            round(float(res_deg["latency_ms"]), 2),
        ],
    ]

    summary_md = (
        f"### Đánh giá độ ổn định: {stability}\n"
        f"- **Phép biến đổi áp dụng:** {transform_desc}\n"
        f"- **Chênh lệch Điểm nghi ngờ (Δ score):** `{delta_score:+.4f}` "
        f"(`{res_orig['score']:.4f}` → `{res_deg['score']:.4f}`)"
    )
    return orig_rgb, deg_rgb, rows, summary_md


def build_demo(detector: BaseDetector | None = None):
    """Dựng giao diện Gradio Blocks 3 tab cho `scamcure`."""
    import gradio as gr

    active_detector = detector if detector is not None else build_detector()
    if isinstance(active_detector, MockDetector):
        backend_desc = "*(Chế độ kiểm thử giao diện `MockDetector` — điểm sinh ngẫu nhiên)*"
    else:
        dev_label = getattr(active_detector, "device", "cpu")
        backend_desc = (
            f"*(Mô hình thật `UniversalFakeDetect`: `CLIP:ViT-L/14` đóng băng + "
            f"`fc_weights.pth` | thiết bị: `{dev_label}`)*"
        )

    with gr.Blocks(title="ScamCure — Phát hiện ảnh AI & Deepfake") as demo:
        gr.Markdown(
            "# ScamCure — Phát Hiện Ảnh AI & Deepfake\n"
            f"Mô hình đang chạy: **`{active_detector.name}`** {backend_desc}.\n\n"
            "> **Lưu ý:** Con số đầu ra là **Điểm nghi ngờ** (`score`), "
            "**không phải xác suất** ảnh giả đã hiệu chỉnh. Các trường hợp nằm giữa ngưỡng "
            "`low` và `high` được trả về nhãn **Chưa đủ cơ sở kết luận**."
        )

        with gr.Tab("1. Kiểm tra 1 ảnh"):
            with gr.Row():
                with gr.Column(scale=1):
                    single_input = gr.Image(type="pil", label="Tải ảnh cần kiểm tra")
                    show_fft_cb = gr.Checkbox(
                        value=False,
                        label="Hiển thị phổ tần số FFT 2D (chỉ dùng quan sát tham khảo)",
                    )
                    single_btn = gr.Button("Phân tích ảnh", variant="primary")
                with gr.Column(scale=1):
                    single_verdict = gr.Textbox(label="Kết luận", interactive=False)
                    with gr.Row():
                        single_score = gr.Number(label="Điểm nghi ngờ", interactive=False)
                        single_latency = gr.Number(
                            label="Thời gian xử lý (ms)", interactive=False
                        )
                    single_detail = gr.Markdown()
                    fft_output = gr.Image(
                        type="pil",
                        label="Phổ tần số FFT 2D (tham khảo — không đủ tự kết luận ảnh giả)",
                    )

            single_btn.click(
                fn=lambda img, fft: analyze_single_image(img, fft, active_detector),
                inputs=[single_input, show_fft_cb],
                outputs=[
                    single_verdict,
                    single_score,
                    single_latency,
                    single_detail,
                    fft_output,
                ],
            )

        with gr.Tab("2. Kiểm tra nhiều ảnh & Tải báo cáo"):
            batch_input = gr.File(
                file_count="multiple",
                file_types=["image"],
                label="Tải lên nhiều ảnh (JPG / PNG / WebP)",
            )
            batch_btn = gr.Button("Chạy kiểm tra hàng loạt", variant="primary")
            batch_summary = gr.Markdown()
            batch_table = gr.Dataframe(
                headers=BATCH_TABLE_HEADERS,
                datatype=["str", "str", "number", "str", "number"],
                label="Bảng kết quả chi tiết",
                interactive=False,
            )
            batch_download = gr.File(label="Tải báo cáo kết quả (.csv)")

            batch_btn.click(
                fn=lambda files: analyze_batch_images(files, active_detector),
                inputs=[batch_input],
                outputs=[batch_table, batch_summary, batch_download],
            )

        with gr.Tab("3. So sánh Trước / Sau Nén & Resize"):
            with gr.Row():
                with gr.Column(scale=1):
                    cmp_input = gr.Image(type="pil", label="Tải ảnh gốc")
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
                    cmp_btn = gr.Button("So sánh Trước / Sau biến đổi", variant="primary")
                with gr.Column(scale=1):
                    with gr.Row():
                        cmp_orig_img = gr.Image(type="pil", label="Ảnh gốc")
                        cmp_deg_img = gr.Image(type="pil", label="Ảnh sau biến đổi")
                    cmp_summary = gr.Markdown()
                    cmp_table = gr.Dataframe(
                        headers=COMPARE_TABLE_HEADERS,
                        datatype=["str", "str", "str", "number", "str", "number"],
                        label="So sánh Điểm nghi ngờ & Kết luận",
                        interactive=False,
                    )

            cmp_btn.click(
                fn=lambda img, ej, jq, rp: compare_before_after_transform(
                    img, ej, jq, rp, active_detector
                ),
                inputs=[cmp_input, enable_jpeg_cb, jpeg_slider, resize_slider],
                outputs=[cmp_orig_img, cmp_deg_img, cmp_table, cmp_summary],
            )

    return demo


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chạy giao diện web Gradio cho ScamCure.")
    parser.add_argument(
        "--model",
        choices=("ufd", "mock"),
        default="ufd",
        help="Chọn bộ phát hiện: 'ufd' (UniversalFakeDetect thật) hoặc 'mock' (mặc định: ufd).",
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới `fc_weights.pth` (bỏ trống sẽ tự tải/đọc từ Drive hoặc weights/).",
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

    detector = build_detector(
        model_choice=args.model,
        weights_path=args.weights_path,
        device=args.device,
    )
    demo = build_demo(detector=detector)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
