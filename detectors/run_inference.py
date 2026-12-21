"""Chạy suy luận hàng loạt (batch inference) trên manifest CSV cho mọi `BaseDetector`.

Đọc `dataset_manifest_v*.csv`, nạp ảnh từ `--dataset-root`, gọi `detector.predict_batch`
theo từng lô (`--batch-size`) và ghi kết quả chuẩn 6 cột ra `--output-csv`:
    image_id,model,score,latency_ms,device,batch_size

Lưu ý phương pháp đo `latency_ms`:
- `latency_ms` trong chạy hàng loạt là **throughput quy đổi từ batch** (`total_batch_ms / actual_batch_size`,
  đã bao gồm tiền xử lý + suy luận và `torch.cuda.synchronize()` trên GPU sau bước warm-up),
  **không đồng nhất với latency 1 yêu cầu đơn lẻ trên giao diện UI**.
- Để đo riêng latency 1 ảnh trên UI và đối chiếu CPU vs GPU, dùng thêm `evaluation/benchmark_latency.py`.
- Khi dùng `--reuse-preds-csv`, nếu file cũ chạy trên thiết bị khác (ví dụ CPU vs CUDA), script sẽ
  gắn nhãn `device` riêng cho các dòng tái sử dụng và in cảnh báo tách thống kê theo từng `device`
  để không gộp chung `mean` / `p95` giữa hai phần cứng.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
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

PREDICTION_CSV_COLUMNS = [
    "image_id",
    "model",
    "score",
    "latency_ms",
    "device",
    "batch_size",
]


def _resolve_device_label(detector: BaseDetector) -> str:
    dev = getattr(detector, "device", "cpu")
    dev_str = str(dev).strip()
    if dev_str.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                idx = dev.index if hasattr(dev, "index") and dev.index is not None else 0
                gpu_name = torch.cuda.get_device_name(idx).replace(",", " ").strip()
                return f"cuda:{gpu_name}"
        except Exception:  # noqa: BLE001
            pass
    return dev_str or "cpu"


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
        from detectors.npr_detector import NPRDetector

        return NPRDetector(weights_path=weights_path, device=device, auto_download=True)

    if choice in {"mock", "mock_ufd", "mock_npr"}:
        from detectors.mock_detector import MockDetector

        mock_name = "NPR" if choice == "mock_npr" else "UFD"
        return MockDetector(model_name=mock_name, seed=42)

    raise ValueError(
        f"Giá trị --model '{model_choice}' không hợp lệ. Chọn một trong: ufd, npr, mock."
    )


def _load_reusable_predictions(
    csv_path: str | Path,
    expected_model_name: str,
) -> dict[str, dict[str, Any]]:
    """Đọc các dòng dự đoán đã chạy trước đó để tái sử dụng, giữ nguyên thông tin `device` cũ."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file --reuse-preds-csv: {path}")

    cached: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            model_val = str(row.get("model", "")).strip()
            if model_val != expected_model_name:
                continue
            img_id = str(row["image_id"]).strip()
            lat_val = float(row["latency_ms"])
            raw_dev = str(row.get("device", "") or "").strip()
            if not raw_dev:
                # Phân biệt rõ dòng tái sử dụng từ CSV cũ chưa ghi cột `device`
                raw_dev = (
                    "reused_legacy_cpu_suspected"
                    if lat_val > 500.0
                    else "reused_legacy_unspecified"
                )
            raw_bs = str(row.get("batch_size", "") or "").strip()
            bs_val: int | str = int(raw_bs) if raw_bs.isdigit() else ""
            cached[img_id] = {
                "image_id": img_id,
                "model": model_val,
                "score": float(row["score"]),
                "latency_ms": lat_val,
                "device": raw_dev,
                "batch_size": bs_val,
            }
    return cached


def run_manifest_inference(
    detector: BaseDetector,
    manifest_rows: Sequence[dict[str, Any]],
    dataset_root: str | Path,
    output_csv: str | Path,
    batch_size: int = 32,
    split_filter: str = "all",
    warmup_batches: int = 1,
    reuse_preds_csv: str | Path | None = None,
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

    current_device_label = _resolve_device_label(detector)
    reused_map: dict[str, dict[str, Any]] = {}
    if reuse_preds_csv is not None:
        reused_map = _load_reusable_predictions(reuse_preds_csv, detector.name)

    pending_rows = [
        r for r in target_rows if str(r["image_id"]).strip() not in reused_map
    ]
    if reused_map:
        reused_hit = len(target_rows) - len(pending_rows)
        reused_devs = sorted(
            {
                reused_map[str(r["image_id"]).strip()]["device"]
                for r in target_rows
                if str(r["image_id"]).strip() in reused_map
            }
        )
        print(
            f"[INFO] Tái sử dụng {reused_hit}/{len(target_rows)} dự đoán từ '{reuse_preds_csv}' "
            f"(device cũ: {reused_devs}); suy luận thêm {len(pending_rows)} ảnh trên '{current_device_label}'."
        )
        if pending_rows and any(d != current_device_label for d in reused_devs):
            print(
                "[CẢNH BÁO LATENCY] File đầu ra đang kết hợp dự đoán từ hai thiết bị/lần chạy khác nhau! "
                "Điểm nghi ngờ (score) vẫn hợp lệ, nhưng KHÔNG dùng mean/p95 gộp toàn file để báo cáo latency; "
                "hãy đọc bảng tách theo cột `device` hoặc chạy lại toàn bộ không dùng --reuse-preds-csv khi đo tốc độ."
            )

    # Bỏ qua lượt chạy đầu (warm-up) bằng 1 batch thật để ổn định bộ nhớ đệm & GPU clock
    if warmup_batches > 0 and pending_rows:
        warm_slice = pending_rows[: min(batch_size, len(pending_rows))]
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
            range(0, len(pending_rows), batch_size),
            desc=f"Infer [{detector.name}]",
            unit="batch",
        )
    except ModuleNotFoundError:
        batch_starts = range(0, len(pending_rows), batch_size)

    computed_map: dict[str, dict[str, Any]] = dict(reused_map)
    for start_idx in batch_starts:
        chunk = pending_rows[start_idx : start_idx + batch_size]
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

        actual_bs = len(chunk)
        for row, pred in zip(chunk, preds):
            img_id = str(row["image_id"]).strip()
            computed_map[img_id] = {
                "image_id": img_id,
                "model": str(pred["model"]),
                "score": float(pred["score"]),
                "latency_ms": float(pred["latency_ms"]),
                "device": current_device_label,
                "batch_size": actual_bs,
            }

    output_records = [
        computed_map[str(row["image_id"]).strip()] for row in target_rows
    ]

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

    by_dev: dict[str, list[float]] = defaultdict(list)
    for r in records:
        dev = str(r.get("device", "unspecified") or "unspecified")
        by_dev[dev].append(float(r["latency_ms"]))

    lines = [
        f"\n=== KẾT QUẢ SUY LUẬN HÀNG LOẠT ({model_name}) ===",
        f"- Tổng số ảnh đã chạy: {len(records)}",
        f"- File kết quả CSV:    {output_csv}",
        f"- Điểm nghi ngờ (score): min={scores.min():.4f} | "
        f"median={float(np.median(scores)):.4f} | max={scores.max():.4f}",
        f"- Throughput quy đổi batch toàn file (ms/ảnh): mean={latencies.mean():.2f} | "
        f"p50={float(np.percentile(latencies, 50)):.2f} | "
        f"p95={float(np.percentile(latencies, 95)):.2f}",
    ]
    for dev, vals in sorted(by_dev.items()):
        arr = np.asarray(vals, dtype=np.float64)
        lines.append(
            f"  + [{dev}] (n={arr.size}): mean={arr.mean():.2f} ms | "
            f"p50={float(np.percentile(arr, 50)):.2f} ms | "
            f"p95={float(np.percentile(arr, 95)):.2f} ms"
        )
    if len(by_dev) > 1:
        lines.append(
            "  [!] LƯU Ý: Có >1 thiết bị trong cùng CSV — chỉ dùng số liệu đã tách theo từng [device] ở trên!"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chạy suy luận hàng loạt trên dataset_manifest.csv và xuất CSV dự đoán kèm device & batch_size."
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
        help="Đường dẫn lưu file CSV kết quả dự đoán (image_id,model,score,latency_ms,device,batch_size).",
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
        choices=("all", "dev", "val", "test"),
        default="all",
        help="Chỉ chạy trên một split cụ thể hoặc toàn bộ manifest (mặc định: all).",
    )
    parser.add_argument(
        "--allow-shared-generators",
        action="store_true",
        help="Cho phép cùng 1 generator xuất hiện ở nhiều split (khi đã chia độc lập theo group_id cho bộ nguồn mới).",
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=1,
        help="Số batch chạy nháp bỏ qua trước khi đo latency chính thức (mặc định: 1).",
    )
    parser.add_argument(
        "--reuse-preds-csv",
        type=Path,
        default=None,
        help=(
            "File CSV dự đoán đã chạy trước đó (vd: preds_ufd_v1.csv) để tái sử dụng các "
            "image_id gốc và chỉ chạy thêm các ảnh biến thể mới."
        ),
    )
    args = parser.parse_args(argv)

    rows = load_manifest(args.manifest_csv)
    has_dev_split = any(str(r.get("split", "")).strip() == "dev" for r in rows)
    errors = validate_manifest(
        rows,
        dataset_root=args.dataset_root,
        enforce_disjoint_generators=not (args.allow_shared_generators or has_dev_split),
    )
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
    dev_info = _resolve_device_label(detector)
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
        reuse_preds_csv=args.reuse_preds_csv,
    )
    print(_format_summary(records, args.output_csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
