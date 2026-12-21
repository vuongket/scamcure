"""Tinh chỉnh cặp ngưỡng `(low, high)` cho từng mô hình CHỈ TRÊN `split == "val"`.

Kỷ luật khoa học bắt buộc:
- Chỉ sử dụng các bản ghi `split == "val"`. Mọi dòng `split == "test"` trong file dự đoán
  đều bị loại bỏ hoàn toàn trước khi tính bất kỳ thống kê nào để chống data leakage.
- Hỗ trợ thang điểm bị lệch mạnh về sát `0` (ví dụ `UFD` train trên ProGAN khi chấm ảnh
  Diffusion có điểm quanh `1e-4 .. 0.2`) bằng cách sinh lưới ngưỡng ứng viên thích ứng
  theo phân vị thực nghiệm (empirical quantiles) + lưới log + lưới đều trên tập `val`.
- Sau khi chọn được `(low, high)` tối ưu cho từng mô hình (`UFD`, `NPR`), ghi khóa kết quả
  vào `configs/thresholds.json` để dùng cố định cho bước đánh giá 1 lần trên `test`.

Ví dụ chạy trên Google Colab:
    python evaluation/threshold_tuning.py \
        --manifest-csv /content/drive/MyDrive/ScamCure/manifests/dataset_manifest_v2_degraded.csv \
        --preds-csv /content/drive/MyDrive/ScamCure/outputs/preds/preds_ufd_v2.csv \
                    /content/drive/MyDrive/ScamCure/outputs/preds/preds_npr_v2.csv \
        --thresholds-out configs/thresholds.json \
        --report-json /content/drive/MyDrive/ScamCure/outputs/reports/threshold_tuning_val.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    from contracts import DEFAULT_THRESHOLDS_PATH
    from data_pipeline.manifest_utils import load_manifest
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import DEFAULT_THRESHOLDS_PATH
    from data_pipeline.manifest_utils import load_manifest


def load_predictions_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Đọc file CSV dự đoán (`image_id,model,score,latency_ms[,device,batch_size]`)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dự đoán: {path}")

    required = {"image_id", "model", "score"}
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"File dự đoán rỗng: {path}")
        fields = {c.strip() for c in reader.fieldnames}
        missing = required - fields
        if missing:
            raise ValueError(f"File '{path}' thiếu cột bắt buộc: {sorted(missing)}")

        for idx, raw in enumerate(reader, start=2):
            img_id = str(raw["image_id"]).strip()
            model = str(raw["model"]).strip()
            try:
                score = float(raw["score"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Dòng {idx} trong '{path}': score không hợp lệ.") from exc
            latency = float(raw.get("latency_ms", 0.0) or 0.0)
            raw_device = str(raw.get("device", "") or "").strip()
            raw_bs = str(raw.get("batch_size", "") or "").strip()
            batch_size = int(raw_bs) if raw_bs.isdigit() else None
            rows.append(
                {
                    "image_id": img_id,
                    "model": model,
                    "score": score,
                    "latency_ms": latency,
                    "device": raw_device if raw_device else "unspecified",
                    "batch_size": batch_size,
                }
            )
    if not rows:
        raise ValueError(f"File dự đoán không có dữ liệu: {path}")
    return rows


def _merge_val_only(
    manifest_rows: Sequence[dict[str, Any]],
    pred_rows: Sequence[dict[str, Any]],
    val_degradations: Sequence[str] | None = None,
) -> tuple[str, np.ndarray, np.ndarray, list[str]]:
    """Ghép manifest với dự đoán và CHẶN CỨNG chỉ giữ `split == 'val'`.

    Trả về `(model_name, y_true, scores, degradations_used)`.
    """
    val_manifest_map: dict[str, dict[str, Any]] = {}
    deg_filter = (
        {d.strip().lower() for d in val_degradations if d.strip()}
        if val_degradations
        else None
    )

    for m_row in manifest_rows:
        # Chốt chặn chống rò rỉ dữ liệu: tuyệt đối bỏ qua mọi bản ghi khác 'val'
        if str(m_row["split"]).strip() != "val":
            continue
        deg = str(m_row["degradation"]).strip().lower()
        if deg_filter is not None and "all" not in deg_filter and deg not in deg_filter:
            continue
        val_manifest_map[str(m_row["image_id"]).strip()] = m_row

    if not val_manifest_map:
        raise ValueError(
            "Không tìm thấy bản ghi `split == 'val'` nào trong manifest khớp bộ lọc. "
            "Tuyệt đối không được chạy chọn ngưỡng trên tập test."
        )

    models_found = {r["model"] for r in pred_rows}
    if len(models_found) != 1:
        raise ValueError(
            f"Mỗi file dự đoán phải thuộc đúng 1 mô hình, nhận được: {sorted(models_found)}"
        )
    model_name = next(iter(models_found))

    y_list: list[int] = []
    s_list: list[float] = []
    degs_present: set[str] = set()
    seen_ids: set[str] = set()

    for p_row in pred_rows:
        img_id = p_row["image_id"]
        if img_id not in val_manifest_map:
            continue
        if img_id in seen_ids:
            raise ValueError(f"Trùng lặp dự đoán cho image_id='{img_id}' trong tập val.")
        seen_ids.add(img_id)
        m_row = val_manifest_map[img_id]
        y_list.append(int(m_row["true_label"]))
        s_list.append(float(p_row["score"]))
        degs_present.add(str(m_row["degradation"]).strip())

    if not y_list:
        raise ValueError(
            f"Không khớp được dòng dự đoán `val` nào cho mô hình '{model_name}'."
        )

    y_arr = np.asarray(y_list, dtype=np.int32)
    s_arr = np.asarray(s_list, dtype=np.float64)
    if len(set(y_list)) < 2:
        raise ValueError(
            f"Tập val của '{model_name}' chỉ có 1 lớp nhãn ({set(y_list)}); cần cả ảnh thật (0) và AI (1)."
        )

    return model_name, y_arr, s_arr, sorted(degs_present)


def _build_candidate_thresholds(y_true: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Sinh lưới ngưỡng ứng viên thích ứng theo cả phân vị thực tế, thang log và thang tuyến tính."""
    real_scores = scores[y_true == 0]
    ai_scores = scores[y_true == 1]

    candidates: list[float] = []
    q_all = np.linspace(0.01, 0.99, 65)
    q_focus = np.array(
        [
            0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25,
            0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92,
            0.95, 0.97, 0.98, 0.99, 0.995,
        ]
    )
    candidates.extend(np.quantile(scores, q_all).tolist())
    candidates.extend(np.quantile(real_scores, q_focus).tolist())
    candidates.extend(np.quantile(ai_scores, q_focus).tolist())
    candidates.extend(np.geomspace(1e-5, 0.1, 25).tolist())
    candidates.extend(np.linspace(0.02, 0.98, 49).tolist())

    # Làm tròn 6 chữ số thập phân (khớp độ chính xác `PredictionResult["score"]`) và giữ trong (0, 1)
    cleaned = sorted(
        {
            round(float(val), 6)
            for val in candidates
            if 0.0 < float(val) < 1.0
        }
    )
    return np.asarray(cleaned, dtype=np.float64)


def _evaluate_pair_on_val(
    y_true: np.ndarray,
    scores: np.ndarray,
    low: float,
    high: float,
) -> dict[str, float]:
    """Tính các chỉ số trên `val` khớp chính xác quy tắc `classify_with_uncertainty`:
    - `score >= high` -> Có dấu hiệu ảnh AI (1)
    - `score <= low`  -> Chưa phát hiện dấu hiệu AI theo mô hình này (0)
    - `low < score < high` -> Chưa đủ cơ sở kết luận (-1)
    """
    n_total = len(y_true)
    real_mask = y_true == 0
    ai_mask = y_true == 1
    n_real = int(real_mask.sum())
    n_ai = int(ai_mask.sum())

    pred_ai = scores >= high
    pred_real = scores <= low
    decided_mask = pred_ai | pred_real
    uncertain_mask = ~decided_mask

    n_decided = int(decided_mask.sum())
    n_uncertain = int(uncertain_mask.sum())
    abstention_rate = n_uncertain / n_total
    coverage = n_decided / n_total

    tp = int((pred_ai & ai_mask).sum())
    fp = int((pred_ai & real_mask).sum())
    tn = int((pred_real & real_mask).sum())
    fn = int((pred_real & ai_mask).sum())

    fpr_real_overall = fp / max(1, n_real)
    fpr_real_decided = fp / max(1, tn + fp)
    fnr_ai_overall = fn / max(1, n_ai)

    decided_acc = (tp + tn) / max(1, n_decided)
    precision = tp / max(1, tp + fp)
    recall_decided = tp / max(1, tp + fn)
    recall_overall = tp / max(1, n_ai)

    if precision + recall_decided > 0:
        decided_f1 = 2.0 * precision * recall_decided / (precision + recall_decided)
    else:
        decided_f1 = 0.0

    # Hàm mục tiêu cân bằng: ưu tiên F1 cao trên vùng có kết luận nhưng phạt nhẹ nếu bỏ cuộc quá nhiều
    utility = decided_f1 * math.sqrt(max(0.0, coverage))

    return {
        "low": float(low),
        "high": float(high),
        "abstention_rate": round(abstention_rate, 4),
        "coverage": round(coverage, 4),
        "decided_accuracy": round(decided_acc, 4),
        "decided_precision": round(precision, 4),
        "decided_recall": round(recall_decided, 4),
        "overall_ai_recall": round(recall_overall, 4),
        "decided_f1": round(decided_f1, 4),
        "fpr_real_overall": round(fpr_real_overall, 4),
        "fpr_real_decided": round(fpr_real_decided, 4),
        "fnr_ai_overall": round(fnr_ai_overall, 4),
        "utility": round(utility, 6),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "uncertain": n_uncertain,
    }


def find_optimal_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    mode: str = "fpr_constrained",
    max_fpr: float = 0.05,
    max_abstention: float = 0.25,
    min_abstention: float = 0.02,
) -> tuple[dict[str, Any], list[str]]:
    """Quét toàn bộ cặp `(low, high)` ứng viên trên `val` để chọn ngưỡng tối ưu."""
    if mode not in {"fpr_constrained", "f1_optimal"}:
        raise ValueError(f"Chế độ chọn ngưỡng không hợp lệ: {mode}")

    grid = _build_candidate_thresholds(y_true, scores)
    notes: list[str] = []

    all_evals: list[dict[str, Any]] = []
    for i, low in enumerate(grid):
        for high in grid[i + 1 :]:
            all_evals.append(_evaluate_pair_on_val(y_true, scores, float(low), float(high)))

    if not all_evals:
        raise RuntimeError("Không tạo được cặp ngưỡng (low < high) nào trên tập val.")

    def _filter_candidates(
        fpr_cap: float | None,
        abs_cap: float,
        abs_floor: float,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in all_evals:
            if item["coverage"] < 0.30:
                continue
            if item["abstention_rate"] > abs_cap or item["abstention_rate"] < abs_floor:
                continue
            if fpr_cap is not None and item["fpr_real_overall"] > fpr_cap:
                continue
            out.append(item)
        return out

    target_fpr_cap = max_fpr if mode == "fpr_constrained" else None
    feasible = _filter_candidates(target_fpr_cap, max_abstention, min_abstention)

    # Nới lỏng có kiểm soát nếu ràng buộc quá chặt so với khả năng phân tách thực tế trên val
    if not feasible and target_fpr_cap is not None:
        relaxed_abs = min(0.40, max_abstention + 0.15)
        feasible = _filter_candidates(target_fpr_cap, relaxed_abs, 0.0)
        if feasible:
            notes.append(
                f"Đã nới trần abstention_rate lên {relaxed_abs:.0%} trên tập val để giữ "
                f"ràng buộc FPR ảnh thật <= {target_fpr_cap:.1%}."
            )

    if not feasible and target_fpr_cap is not None:
        relaxed_fpr = min(0.15, target_fpr_cap * 2.0)
        feasible = _filter_candidates(relaxed_fpr, min(0.40, max_abstention + 0.15), 0.0)
        if feasible:
            notes.append(
                f"Không có cặp ngưỡng nào đạt FPR <= {target_fpr_cap:.1%}; đã nới nhẹ lên "
                f"FPR <= {relaxed_fpr:.1%} trên tập val."
            )

    if not feasible:
        feasible = _filter_candidates(None, max_abstention, 0.0) or all_evals
        notes.append(
            "Dùng nghiệm tối ưu toàn cục theo utility = decided_f1 * sqrt(coverage) trên tập val."
        )

    best = max(
        feasible,
        key=lambda m: (
            m["utility"],
            m["decided_f1"],
            -m["fpr_real_overall"],
            m["coverage"],
        ),
    )
    return best, notes


def update_thresholds_config(
    tuned_by_model: dict[str, tuple[float, float]],
    config_path: str | Path = DEFAULT_THRESHOLDS_PATH,
    dry_run: bool = False,
) -> dict[str, dict[str, float]]:
    """Cập nhật cặp `(low, high)` mới vào `configs/thresholds.json`, giữ nguyên các model khác."""
    path = Path(config_path)
    existing: dict[str, dict[str, float]] = {}
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            if isinstance(v, dict) and "low" in v and "high" in v:
                existing[k] = {"low": float(v["low"]), "high": float(v["high"])}

    for model_name, (low_val, high_val) in tuned_by_model.items():
        existing[model_name] = {
            "low": round(float(low_val), 6),
            "high": round(float(high_val), 6),
        }

    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(existing, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return existing


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Chọn cặp ngưỡng (low, high) riêng cho từng mô hình CHỈ TRÊN `split == 'val'` "
            "và ghi khóa vào `configs/thresholds.json`."
        )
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
        nargs="+",
        required=True,
        help="Một hoặc nhiều file CSV dự đoán (vd: preds_ufd.csv preds_npr.csv).",
    )
    parser.add_argument(
        "--thresholds-out",
        type=Path,
        default=DEFAULT_THRESHOLDS_PATH,
        help=f"Đường dẫn file thresholds.json cần cập nhật (mặc định: {DEFAULT_THRESHOLDS_PATH}).",
    )
    parser.add_argument(
        "--mode",
        choices=("fpr_constrained", "f1_optimal"),
        default="fpr_constrained",
        help=(
            "Chiến lược chọn ngưỡng trên tập val: "
            "'fpr_constrained' (khống chế FPR trên ảnh thật <= --max-fpr rồi tối đa hóa F1*sqrt(coverage)) "
            "hoặc 'f1_optimal' (tối đa hóa F1*sqrt(coverage) không đặt trần FPR cứng)."
        ),
    )
    parser.add_argument(
        "--max-fpr",
        type=float,
        default=0.05,
        help="Trần FPR tối đa cho phép trên ảnh thật tập val khi mode=fpr_constrained (mặc định: 0.05).",
    )
    parser.add_argument(
        "--max-abstention",
        type=float,
        default=0.25,
        help="Tỷ lệ 'Chưa đủ cơ sở kết luận' tối đa mong muốn trên tập val (mặc định: 0.25).",
    )
    parser.add_argument(
        "--min-abstention",
        type=float,
        default=0.02,
        help="Độ rộng vùng lưỡng lự tối thiểu theo tỷ lệ mẫu val (mặc định: 0.02).",
    )
    parser.add_argument(
        "--val-degradations",
        nargs="+",
        default=["original"],
        help=(
            "Các mức degradation trong tập val dùng để chọn ngưỡng "
            "(mặc định: original; truyền `all` nếu muốn gộp mọi biến thể nén/resize của val)."
        ),
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn để lưu chi tiết kết quả chọn ngưỡng trên val ra JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in kết quả tìm được trên val mà không ghi đè configs/thresholds.json.",
    )
    args = parser.parse_args(argv)

    manifest_rows = load_manifest(args.manifest_csv)
    tuned_pairs: dict[str, tuple[float, float]] = {}
    full_report: dict[str, Any] = {
        "split_used": "val",
        "mode": args.mode,
        "max_fpr_target": args.max_fpr,
        "max_abstention_target": args.max_abstention,
        "val_degradations_filter": args.val_degradations,
        "models": {},
    }

    for pred_path in args.preds_csv:
        pred_rows = load_predictions_csv(pred_path)
        model_name, y_val, s_val, degs_used = _merge_val_only(
            manifest_rows,
            pred_rows,
            val_degradations=args.val_degradations,
        )
        real_sc = s_val[y_val == 0]
        ai_sc = s_val[y_val == 1]

        best_metrics, notes = find_optimal_thresholds(
            y_true=y_val,
            scores=s_val,
            mode=args.mode,
            max_fpr=args.max_fpr,
            max_abstention=args.max_abstention,
            min_abstention=args.min_abstention,
        )

        low_t = best_metrics["low"]
        high_t = best_metrics["high"]
        tuned_pairs[model_name] = (low_t, high_t)

        score_dist = {
            "real_quantiles": {
                "p10": round(float(np.quantile(real_sc, 0.10)), 6),
                "p50": round(float(np.quantile(real_sc, 0.50)), 6),
                "p90": round(float(np.quantile(real_sc, 0.90)), 6),
                "p95": round(float(np.quantile(real_sc, 0.95)), 6),
            },
            "ai_quantiles": {
                "p05": round(float(np.quantile(ai_sc, 0.05)), 6),
                "p10": round(float(np.quantile(ai_sc, 0.10)), 6),
                "p50": round(float(np.quantile(ai_sc, 0.50)), 6),
                "p90": round(float(np.quantile(ai_sc, 0.90)), 6),
            },
        }

        full_report["models"][model_name] = {
            "source_preds_csv": str(pred_path),
            "val_samples": int(len(y_val)),
            "val_real_samples": int((y_val == 0).sum()),
            "val_ai_samples": int((y_val == 1).sum()),
            "degradations_included": degs_used,
            "score_distribution_val": score_dist,
            "selected_thresholds": {"low": low_t, "high": high_t},
            "val_metrics_at_selected_thresholds": best_metrics,
            "notes": notes,
        }

        print(f"\n=== KẾT QUẢ CHỌN NGƯỠNG TRÊN TẬP VAL — Mô hình: {model_name} ===")
        print(
            f"- Số mẫu val sử dụng: {len(y_val)} "
            f"(Ảnh thật={int((y_val == 0).sum())}, Ảnh AI={int((y_val == 1).sum())}, "
            f"degradations={degs_used})"
        )
        print(f"- Phân vị score Ảnh thật (val): {score_dist['real_quantiles']}")
        print(f"- Phân vị score Ảnh AI   (val): {score_dist['ai_quantiles']}")
        print(f"- Ngưỡng đã chọn: low = {low_t:.6f} | high = {high_t:.6f}")
        print(
            f"- Hiệu năng trên val: Decided F1 = {best_metrics['decided_f1']:.4f} | "
            f"Decided Acc = {best_metrics['decided_accuracy']:.4f} | "
            f"FPR ảnh thật (toàn tập) = {best_metrics['fpr_real_overall']:.2%} | "
            f"Coverage = {best_metrics['coverage']:.2%} "
            f"(Abstention = {best_metrics['abstention_rate']:.2%})"
        )
        for note in notes:
            print(f"  [Lưu ý] {note}")

    updated_cfg = update_thresholds_config(
        tuned_pairs,
        config_path=args.thresholds_out,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print("\n[DRY-RUN] Nội dung thresholds.json dự kiến (chưa ghi file):")
        print(json.dumps(updated_cfg, indent=2, ensure_ascii=False))
    else:
        print(f"\n[OK] Đã khóa ngưỡng mới vào: {args.thresholds_out}")
        print(json.dumps(updated_cfg, indent=2, ensure_ascii=False))

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(full_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[OK] Đã lưu báo cáo chọn ngưỡng chi tiết tại: {args.report_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
