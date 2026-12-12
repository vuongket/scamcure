"""Chạy suy luận hàng loạt (batch inference) trên manifest CSV cho mọi `BaseDetector`.

Đọc `dataset_manifest_v*.csv`, nạp ảnh từ `--dataset-root`, gọi `detector.predict_batch`
theo từng lô (`--batch-size`) và ghi kết quả chuẩn 4 cột ra `--output-csv`:
    image_id,model,score,latency_ms

File CSV đầu ra này dùng trực tiếp cho các bước ở `evaluation/`:
- `evaluation/threshold_tuning.py` (chỉ đọc các dòng `split == "val"`).
- `evaluation/metrics.py` và `evaluation/compare_models.py` (đánh giá trên `split == "test"`).

Ví dụ chạy trên Google Colab GPU:
    python detectors/run_inference.py \
        --model ufd \
        --manifest-csv /content/drive/MyDrive/ScamCure/manifests/dataset_manifest_v1.csv \
        --dataset-root /content/drive/MyDrive/ScamCure/datasets/curated_v1 \
        --output-csv /content/drive/MyDrive/ScamCure/outputs/preds/preds_ufd_v1.csv \
        --batch-size 32
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

try:
    from contracts import BaseDetector, PredictionResult
    from data_pipeline.manifest_utils import load_manifest, validate_manifest
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import BaseDetector, PredictionResult
    from data_pipeline.manifest_utils import load_manifest, validate_manifest

PREDICTION_CSV_COLUMNS = ["image_id", "model", "score", "latency_ms"]


def create_detector(
    model_choice: str,
    weights_path: str | Path | None = None,
    device: str | None = None,
) -> BaseDetector:
    """Khởi tạo detector theo tên (`ufd`, `npr`, hoặc `mock`)."""
    choice = model_choice.strip().lower()
    if choice == "ufd":
        from detectors.ufd_detector import UFDDetector

        return UFDDetector(weights_path=weights_path, device=device, auto_download=True)

    if choice == "npr":
        try:
            from detectors.npr_detector import NPRDetector  # type: ignore[import-not-found]
        except ModuleNotFoundError as exc:
            raise NotImplementedError(
                "Mô hình `NPRDetector` (`detectors/npr_detector.py`) sẽ được bổ sung ở Giai đoạn 2."
            ) from exc
        return NPRDetector(weights_path=weights_path, device=device)

    if choice in {"mock", "mock_ufd", "mock_npr"}:
        from detectors.mock_detector import MockDetector

        mock_name = "NPR" if choice == "mock_npr" else "UFD"
        return MockDetector(model_name=mock_name, seed=42)

    raise ValueError(
        f"Giá trị --model '{model_choice}' không hợp lệ. Chọn một trong: ufd, npr, mock."
    )


def run_manifest_inference(
    detector: BaseDetector,
    manifest_rows: Sequence[dict[str, Any]],
    dataset_root: str | Path,
    output_csv: str | Path,
    batch_size: int = 32,
    split_filter: str = "all",
    warmup_batches: int = 1,
) -> list[dict[str, Any]]:
    """Chạy `detector.predict_batch` trên danh sách dòng manifest và xuất CSV."""
    if batch_size <= 0:
        raise ValueError("batch_size phải > 0.")

    root = Path(dataset_root)
    if split_filter != "all":
        target_rows = [r for r in manifest_rows if str(r["split"]).strip() == split_filter]
    else:
        target_rows = list(manifest_rows)

    if not target_rows:
        raise ValueError(
            f"Không có dòng manifest nào khớp với split='{split_filter}'."
        )

    # Bỏ qua lượt chạy đầu (warm-up) bằng 1 batch thật để ổn định bộ nhớ đệm & GPU clock
    if warmup_batches > 0:
        warm_slice = target_rows[: min(batch_size, len(target_rows))]
        warm_imgs: list[Image.Image] = []
        for row in warm_slice:
            img_path = root / str(row["filepath"])
            with Image.open(img_path) as im:
                warm_imgs.append(im.convert("RGB"))
        for _ in range(warmup_batches):
            _ = detector.predict_batch(warm_imgs)

    try:
        from tqdm import tqdm

        batch_starts = tqdm(
            range(0, len(target_rows), batch_size),
            desc=f"Infer [{detector.name}]",
            unit="batch",
        )
    except ModuleNotFoundError:
        batch_starts = range(0, len(target_rows), batch_size)

    output_records: list[dict[str, Any]] = []
    for start_idx in batch_starts:
        chunk = target_rows[start_idx : start_idx + batch_size]
        batch_images: list[Image.Image] = []
        for row in chunk:
            img_path = root / str(row["filepath"])
            with Image.open(img_path) as im:
                batch_images.append(im.convert("RGB"))

        preds: list[PredictionResult] = detector.predict_batch(batch_images)
        if len(preds) != len(chunk):
            raise RuntimeError(
                f"Số kết quả trả về ({len(preds)}) không khớp kích thước batch ({len(chunk)})."
            )

        for row, pred in zip(chunk, preds):
            output_records.append(
                {
                    "image_id": str(row["image_id"]),
                    "model": str(pred["model"]),
                    "score": float(pred["score"]),
                    "latency_ms": float(pred["latency_ms"]),
                }
            )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTION_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(output_records)

    return output_records


def _format_summary(records: Sequence[dict[str, Any]], output_csv: Path) -> str:
    scores = np.asarray([r["score"] for r in records], dtype=np.float64)
    latencies = np.asarray([r["latency_ms"] for r in records], dtype=np.float64)
    model_name = records[0]["model"] if records else "N/A"
    return (
        f"\n=== KẾT QUẢ SUY LUẬN HÀNG LOẠT ({model_name}) ===\n"
        f"- Tổng số ảnh đã chạy: {len(records)}\n"
        f"- File kết quả CSV:    {output_csv}\n"
        f"- Điểm nghi ngờ (score): min={scores.min():.4f} | "
        f"median={float(np.median(scores)):.4f} | max={scores.max():.4f}\n"
        f"- Latency (ms/ảnh):      mean={latencies.mean():.2f} | "
        f"p50={float(np.percentile(latencies, 50)):.2f} | "
        f"p95={float(np.percentile(latencies, 95)):.2f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chạy suy luận hàng loạt trên dataset_manifest.csv và xuất CSV dự đoán."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=("ufd", "npr", "mock", "mock_ufd", "mock_npr"),
        help="Mô hình cần chạy suy luận (`ufd`, `npr`, hoặc `mock`).",
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        required=True,
        help="Đường dẫn tới file dataset_manifest_v*.csv.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Thư mục gốc chứa các file ảnh tương ứng với cột `filepath` trong manifest.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Đường dẫn lưu file CSV kết quả dự đoán (image_id,model,score,latency_ms).",
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới trọng số (.pth). Nếu bỏ trống sẽ tự tìm/tải về Drive hoặc weights/.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Kích thước batch khi gọi predict_batch (mặc định: 32).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị chạy mô hình: auto, cuda, hoặc cpu (mặc định: auto).",
    )
    parser.add_argument(
        "--split",
        choices=("all", "val", "test"),
        default="all",
        help="Chỉ chạy trên một split cụ thể hoặc toàn bộ manifest (mặc định: all).",
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=1,
        help="Số batch chạy nháp bỏ qua trước khi đo latency chính thức (mặc định: 1).",
    )
    args = parser.parse_args(argv)

    rows = load_manifest(args.manifest_csv)
    errors = validate_manifest(rows, dataset_root=args.dataset_root)
    if errors:
        joined = "\n  - ".join(errors[:10])
        raise RuntimeError(
            f"Manifest không hợp lệ hoặc thiếu file ảnh ({len(errors)} lỗi):\n  - {joined}"
        )

    print(f"[INFO] Đang khởi tạo mô hình '{args.model}' (device={args.device})...")
    detector = create_detector(
        model_choice=args.model,
        weights_path=args.weights_path,
        device=args.device,
    )
    dev_info = getattr(detector, "device", "cpu")
    ckpt_info = getattr(detector, "weights_path", "N/A")
    print(f"[OK] Đã nạp {detector.name} | device={dev_info} | weights={ckpt_info}")

    records = run_manifest_inference(
        detector=detector,
        manifest_rows=rows,
        dataset_root=args.dataset_root,
        output_csv=args.output_csv,
        batch_size=args.batch_size,
        split_filter=args.split,
        warmup_batches=max(0, args.warmup_batches),
    )
    print(_format_summary(records, args.output_csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
