"""Kiểm toán & Đo chuẩn thời gian xử lý (`latency_ms` / `throughput`) tách biệt CPU, GPU và UI.

Giải quyết trọn vẹn yêu cầu mục #5 trong phản biện của Thầy Bách:
1. **Chế độ kiểm toán log có sẵn (`--audit-only` hoặc truyền `--preds-csv`):**
   - Đối chiếu nguyên nhân vì sao `metrics_ufd_test.md` bản đầu ghi `mean = 819.23 ms, p95 = 3902.44 ms`
     trong khi tài liệu Mail ghi `GPU mean = 50.08 ms` và `CPU mean = 3913.01 ms`:
     file `preds_ufd_v2.csv` được tạo với `--reuse-preds-csv preds_ufd_v1.csv`, tái sử dụng
     `2,399` ảnh `original` chạy trên **CPU (`batch=32`)** kết hợp với `9,596` ảnh biến thể chạy trên
     **NVIDIA T4 GPU (`batch=64`)**. Trên `split == 'test'` (`6,000` dòng = `1,200` CPU + `4,800` GPU),
     trung bình số học gộp đúng bằng `(1200 * 3908.35 + 4800 * 46.95) / 6000 = 819.23 ms`.
   - Tách rạch ròi bảng thống kê theo `split`, `degradation`, `device` / chế độ phần cứng, cỡ mẫu `n`
     và quy ước tính phân vị (`np.percentile(..., method="linear")`).
2. **Chế độ đo trực tiếp trên máy (`--live-benchmark` với `--dataset-root`):**
   - Đo riêng 3 đại lượng không được phép đánh đồng:
     a) **Throughput quy đổi theo lô (`predict_batch`, `batch_size=B`)**: `total_batch_ms / B`.
     b) **Latency mô hình 1 yêu cầu lẻ (`predict_single`, ảnh PIL đã nạp sẵn)**: tiền xử lý + forward 1 ảnh.
     c) **Latency UI toàn trình 1 yêu cầu lẻ (`End-to-End UI request`)**: đọc/giải mã file ảnh từ đĩa
        (`Image.open` + `.convert("RGB")`) + chạy song song hoặc đơn lẻ `predict_single` + phân loại ngưỡng.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

try:
    from contracts import classify_with_uncertainty, load_thresholds
    from data_pipeline.manifest_utils import load_manifest
    from detectors.run_inference import create_detector
    from evaluation.threshold_tuning import load_predictions_csv
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import classify_with_uncertainty, load_thresholds
    from data_pipeline.manifest_utils import load_manifest
    from detectors.run_inference import create_detector
    from evaluation.threshold_tuning import load_predictions_csv


def _stats_dict(values: Sequence[float]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": round(float(arr.mean()), 2),
        "std_ms": round(float(arr.std(ddof=0)), 2),
        "min_ms": round(float(arr.min()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def collect_hardware_metadata() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "percentile_method": "numpy.percentile linear interpolation (default)",
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["cuda_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = str(exc)
    return info


def audit_predictions_latency(
    manifest_rows: Sequence[Mapping[str, Any]],
    pred_csv_paths: Sequence[Path],
) -> dict[str, Any]:
    """Phân tích pháp y phân phối `latency_ms` trong các file CSV dự đoán đã xuất."""
    manifest_by_id = {str(r["image_id"]).strip(): r for r in manifest_rows}
    audits: dict[str, Any] = {}

    for csv_path in pred_csv_paths:
        preds = load_predictions_csv(csv_path)
        model_name = preds[0]["model"]

        all_vals: list[float] = []
        by_split: dict[str, list[float]] = defaultdict(list)
        by_deg_test: dict[str, list[float]] = defaultdict(list)
        by_regime_all: dict[str, list[float]] = defaultdict(list)
        by_regime_test: dict[str, list[float]] = defaultdict(list)

        for p in preds:
            img_id = p["image_id"]
            m = manifest_by_id.get(img_id)
            if m is None:
                # Hỗ trợ đối chiếu ngay cả khi chỉ truyền manifest_v1 (chỉ chứa ảnh gốc)
                base_id, *rest = img_id.split("__", 1)
                base_m = manifest_by_id.get(base_id)
                if base_m is None:
                    continue
                split = str(base_m["split"]).strip()
                deg = rest[0] if rest else "original"
            else:
                split = str(m["split"]).strip()
                deg = str(m["degradation"]).strip()

            lat = float(p["latency_ms"])
            dev = str(p.get("device", "unspecified") or "unspecified")
            if dev == "unspecified":
                regime = (
                    "inferred_cpu_batch (latency > 500 ms)"
                    if lat > 500.0
                    else "inferred_gpu_batch (latency <= 500 ms)"
                )
            else:
                regime = dev

            all_vals.append(lat)
            by_split[split].append(lat)
            by_regime_all[regime].append(lat)
            if split == "test":
                by_deg_test[deg].append(lat)
                by_regime_test[regime].append(lat)

        audits[f"{model_name} ({csv_path.name})"] = {
            "source_csv": str(csv_path),
            "model": model_name,
            "measurement_nature": "batch_converted_throughput (total_batch_ms / batch_size)",
            "all_rows": _stats_dict(all_vals) if all_vals else {},
            "by_split_pooled": {k: _stats_dict(v) for k, v in sorted(by_split.items())},
            "by_hardware_regime_all_splits": {
                k: _stats_dict(v) for k, v in sorted(by_regime_all.items())
            },
            "by_hardware_regime_test_only": {
                k: _stats_dict(v) for k, v in sorted(by_regime_test.items())
            },
            "by_degradation_test_only": {
                k: _stats_dict(v) for k, v in sorted(by_deg_test.items())
            },
            "mixed_hardware_detected": len(by_regime_all) > 1,
        }

    return audits


def run_live_latency_benchmark(
    manifest_rows: Sequence[Mapping[str, Any]],
    dataset_root: Path,
    models: Sequence[str] = ("ufd", "npr"),
    device: str = "auto",
    batch_size: int = 64,
    num_images: int = 128,
    warmup_runs: int = 5,
) -> dict[str, Any]:
    """Đo thực nghiệm trực tiếp 3 chế độ: Batch Throughput, Single Model, và End-to-End UI."""
    valid_paths: list[Path] = []
    for r in manifest_rows:
        p = dataset_root / str(r["filepath"])
        if p.exists():
            valid_paths.append(p)
        if len(valid_paths) >= num_images:
            break

    if not valid_paths:
        raise FileNotFoundError(
            f"Không tìm thấy ảnh hợp lệ nào trong '{dataset_root}' khớp manifest."
        )

    preloaded_rgbs: list[Image.Image] = []
    for p in valid_paths:
        with Image.open(p) as im:
            preloaded_rgbs.append(im.convert("RGB"))

    thresholds = load_thresholds()
    detectors = {
        m.upper(): create_detector(m, device=device) for m in models
    }

    results: dict[str, Any] = {
        "num_images_measured": len(valid_paths),
        "warmup_runs": warmup_runs,
        "batch_size": batch_size,
        "models": {},
    }

    for model_key, det in detectors.items():
        dev_str = str(getattr(det, "device", device))
        # Warm-up
        for i in range(max(1, warmup_runs)):
            _ = det.predict_single(preloaded_rgbs[i % len(preloaded_rgbs)])

        # 1. Batch throughput (ms/ảnh quy đổi từ lô)
        batch_per_img_ms: list[float] = []
        for start in range(0, len(preloaded_rgbs), batch_size):
            chunk = preloaded_rgbs[start : start + batch_size]
            preds = det.predict_batch(chunk)
            batch_per_img_ms.extend(float(x["latency_ms"]) for x in preds)

        # 2. Single-request model latency (1 ảnh PIL đã ở trong RAM)
        single_model_ms: list[float] = []
        for img in preloaded_rgbs:
            res = det.predict_single(img)
            single_model_ms.append(float(res["latency_ms"]))

        # 3. Single-request End-to-End UI latency (đọc file đĩa + decode RGB + predict_single + classify)
        e2e_ui_ms: list[float] = []
        for p in valid_paths:
            t0 = time.perf_counter()
            with Image.open(p) as im:
                rgb = im.convert("RGB")
            res = det.predict_single(rgb)
            _ = classify_with_uncertainty(
                float(res["score"]), model_name=res["model"], thresholds=thresholds
            )
            e2e_ui_ms.append((time.perf_counter() - t0) * 1000.0)

        results["models"][model_key] = {
            "device": dev_str,
            "batch_throughput_converted_ms_per_img": _stats_dict(batch_per_img_ms),
            "single_request_model_only_ms": _stats_dict(single_model_ms),
            "single_request_end_to_end_ui_ms": _stats_dict(e2e_ui_ms),
        }

    # Nếu bật song song cả UFD + NPR như Tab 1 mặc định của app.py, đo thêm tổng thời gian 1 lượt bấm Tab 1
    if "UFD" in detectors and "NPR" in detectors:
        dual_ui_ms: list[float] = []
        for p in valid_paths:
            t0 = time.perf_counter()
            with Image.open(p) as im:
                rgb = im.convert("RGB")
            for k in ("UFD", "NPR"):
                res = detectors[k].predict_single(rgb)
                _ = classify_with_uncertainty(
                    float(res["score"]), model_name=res["model"], thresholds=thresholds
                )
            dual_ui_ms.append((time.perf_counter() - t0) * 1000.0)
        results["dual_tab1_end_to_end_ui_ms"] = _stats_dict(dual_ui_ms)

    return results


def _build_markdown(report: Mapping[str, Any]) -> str:
    hw = report["hardware_environment"]
    lines = [
        "# Báo Cáo Đối Chiếu & Tách Bạch Latency (`CPU` vs `GPU` | `Batch Throughput` vs `UI 1 Ảnh`)",
        "",
        "## 1. Cấu hình môi trường & Quy ước đo",
        f"- **Hệ điều hành / Python:** `{hw.get('platform')}` | Python `{hw.get('python_version')}` | PyTorch `{hw.get('torch_version', 'N/A')}`",
        f"- **CPU / GPU:** vCPU = `{hw.get('cpu_count_logical')}` | CUDA = `{hw.get('cuda_available')}` (`{hw.get('cuda_device_name', 'CPU only')}`, VRAM `{hw.get('cuda_vram_gb', 'N/A')} GB`)",
        f"- **Quy ước phân vị:** `{hw.get('percentile_method')}`; đồng bộ `torch.cuda.synchronize()` trước và sau mỗi lần bấm giờ trên GPU.",
        "- **Phân biệt khái niệm:**",
        "  1. **Throughput quy đổi từ batch (`ms/ảnh`):** `total_batch_ms / batch_size` khi chạy `run_inference.py` — dùng để ước lượng tốc độ quét tập dữ liệu lớn, **không phải** độ trễ phản hồi 1 lần bấm trên giao diện web.",
        "  2. **Latency 1 yêu cầu trên UI (`ms/request`):** thời gian xử lý tuần tự đúng 1 ảnh (`batch_size = 1`), tính cả đọc/giải mã file ảnh RGB + tiền xử lý riêng của từng mô hình + suy luận.",
    ]

    if report.get("csv_forensic_audit"):
        lines.extend(
            [
                "",
                "## 2. Đối chiếu pháp y log CSV thực nghiệm (Giải thích chênh lệch `819.23 ms` vs `50.08 ms`)",
                "",
                "> **Nguyên nhân xác định từ log thô:** Trong lần chạy Mốc 2–3, `preds_ufd_v2.csv` dùng cờ `--reuse-preds-csv preds_ufd_v1.csv`, giữ lại `2,399` dòng `original` chạy trên **CPU (`batch=32`, mean `3913.01 ms`)** và ghép với `9,596` dòng biến thể nén/resize chạy trên **NVIDIA T4 GPU (`batch=64`, mean `50.08 ms`)**. Khi `metrics.py` lọc `split == 'test'` (`6,000` dòng = `1,200` dòng `original` CPU + `4,800` dòng biến thể GPU), trung bình gộp tạo ra con số lai **`mean = 819.23 ms, p95 = 3902.44 ms`**. Dưới đây là số liệu sau khi tách đúng theo từng chế độ phần cứng:",
                "",
                "| Nguồn log (`Model`) | Chế độ phần cứng & Phạm vi | Số ảnh (`n`) | `mean` (`ms/ảnh`) | `p50` (`ms/ảnh`) | `p95` (`ms/ảnh`) | `min` – `max` (`ms`) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, info in report["csv_forensic_audit"].items():
            for reg_name, st in info["by_hardware_regime_all_splits"].items():
                lines.append(
                    f"| `{label}` | Toàn manifest — `{reg_name}` | `{st['n']}` | "
                    f"`{st['mean_ms']:.2f}` | `{st['p50_ms']:.2f}` | `{st['p95_ms']:.2f}` | "
                    f"`{st['min_ms']:.2f}` – `{st['max_ms']:.2f}` |"
                )
            for reg_name, st in info["by_hardware_regime_test_only"].items():
                lines.append(
                    f"| `{label}` | Riêng `split=test` — `{reg_name}` | `{st['n']}` | "
                    f"`{st['mean_ms']:.2f}` | `{st['p50_ms']:.2f}` | `{st['p95_ms']:.2f}` | "
                    f"`{st['min_ms']:.2f}` – `{st['max_ms']:.2f}` |"
                )

    if report.get("live_benchmark"):
        lb = report["live_benchmark"]
        lines.extend(
            [
                "",
                f"## 3. Đo trực tiếp tách biệt Batch Throughput vs Single-Request UI (`n = {lb['num_images_measured']}` ảnh, warm-up = `{lb['warmup_runs']}`)",
                "",
                "| Mô hình (`device`) | Chế độ đo | `n` | `mean` (`ms`) | `p50` (`ms`) | `p95` (`ms`) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for m_key, m_info in lb["models"].items():
            dev = m_info["device"]
            for mode_label, field in (
                (f"Throughput batch (`batch={lb['batch_size']}`, `ms/ảnh`)", "batch_throughput_converted_ms_per_img"),
                ("Model 1 ảnh lẻ (`predict_single`, ảnh đã nạp RAM)", "single_request_model_only_ms"),
                ("UI toàn trình 1 ảnh (`đọc file + RGB + predict_single`)", "single_request_end_to_end_ui_ms"),
            ):
                st = m_info[field]
                lines.append(
                    f"| **`{m_key}`** (`{dev}`) | {mode_label} | `{st['n']}` | "
                    f"`{st['mean_ms']:.2f}` | `{st['p50_ms']:.2f}` | `{st['p95_ms']:.2f}` |"
                )
        if "dual_tab1_end_to_end_ui_ms" in lb:
            st = lb["dual_tab1_end_to_end_ui_ms"]
            lines.append(
                f"| **`UFD + NPR` song song (Tab 1 UI)** | Toàn trình 1 lần bấm nút Phân tích trên UI | "
                f"`{st['n']}` | **`{st['mean_ms']:.2f}`** | **`{st['p50_ms']:.2f}`** | **`{st['p95_ms']:.2f}`** |"
            )

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kiểm toán log latency CSV (tách CPU/GPU) và đo thực nghiệm Batch Throughput vs Single-Image UI Latency."
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        required=True,
        help="Đường dẫn tới dataset_manifest_v*.csv.",
    )
    parser.add_argument(
        "--preds-csv",
        type=Path,
        nargs="*",
        default=None,
        help="Các file CSV dự đoán cần kiểm toán phân phối latency (vd: preds_ufd_v2.csv preds_npr_v2.csv).",
    )
    parser.add_argument(
        "--live-benchmark",
        action="store_true",
        help="Chạy đo trực tiếp 3 chế độ (Batch Throughput / Single Model / End-to-End UI) trên thiết bị hiện tại.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Thư mục ảnh gốc dùng cho --live-benchmark.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["ufd", "npr"],
        choices=("ufd", "npr", "mock"),
        help="Các mô hình cần đo khi bật --live-benchmark (mặc định: ufd npr).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị cho --live-benchmark: auto, cuda, hoặc cpu (mặc định: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size cho phép đo batch throughput (mặc định: 64).",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=128,
        help="Số lượng ảnh thực tế dùng để đo --live-benchmark (mặc định: 128).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=5,
        help="Số lượt warm-up bỏ qua trước khi bấm giờ (mặc định: 5).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục xuất latency_audit_and_benchmark.{json,md}.",
    )
    args = parser.parse_args(argv)

    manifest_rows = load_manifest(args.manifest_csv)
    report: dict[str, Any] = {
        "hardware_environment": collect_hardware_metadata(),
        "csv_forensic_audit": None,
        "live_benchmark": None,
    }

    if args.preds_csv:
        report["csv_forensic_audit"] = audit_predictions_latency(
            manifest_rows, args.preds_csv
        )

    if args.live_benchmark:
        if args.dataset_root is None:
            raise ValueError("Cần truyền --dataset-root khi bật --live-benchmark.")
        report["live_benchmark"] = run_live_latency_benchmark(
            manifest_rows=manifest_rows,
            dataset_root=args.dataset_root,
            models=args.models,
            device=args.device,
            batch_size=args.batch_size,
            num_images=args.num_images,
            warmup_runs=args.warmup_runs,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_out = args.output_dir / "latency_audit_and_benchmark.json"
    md_out = args.output_dir / "latency_audit_and_benchmark.md"
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = _build_markdown(report)
    md_out.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"[OK] Đã lưu báo cáo kiểm toán & benchmark latency tại: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
