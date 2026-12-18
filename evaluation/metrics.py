"""Đánh giá toàn diện mô hình phát hiện ảnh giả bằng `scikit-learn` với ngưỡng đã khóa.

Kỷ luật khoa học:
- Đọc cặp ngưỡng `(low, high)` đã khóa từ `configs/thresholds.json` (tinh chỉnh trước đó
  trên `split == "val"`).
- Tập `split == "test"` (chứa các generator chưa từng thấy) chỉ được chạy đánh giá chính thức
  với ngưỡng đã khóa, tuyệt đối không dùng kết quả `test` để quay lại chỉnh ngưỡng.

Báo cáo đầu ra bao gồm:
- Chỉ số tổng hợp & không phụ thuộc ngưỡng: `ROC-AUC`, `Average Precision (AP)`.
- Chỉ số vùng quyết định & vùng lưỡng lự (`"Chưa đủ cơ sở kết luận"`):
  `abstention_rate`, `coverage`, `Accuracy`, `Precision`, `Recall`, `F1`,
  `Confusion Matrix (TN, FP, FN, TP)`, và **`FPR trên ảnh thật`** (cả trên phần có kết luận
  lẫn trên toàn bộ ảnh thật).
- Tốc độ xử lý: `latency_ms` (`mean`, `p50`, `p95`).
- Bảng tách riêng theo từng mức **`degradation`** (`original`, `jpeg_90`, `jpeg_75`,
  `jpeg_50`, `resize_50pct`) và theo từng **`generator`** (ghép cặp `<ai_gen> vs real` để có
  đủ `ROC-AUC`/`AP`/`F1`, kèm thống kê từng nguồn riêng).
- (Tùy chọn `--check-calibration-on-val`) Kiểm tra hiệu chỉnh xác suất bằng
  `sklearn.calibration` trên tập `val` và vẽ biểu đồ Reliability Diagram.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from contracts import (
        DEFAULT_THRESHOLDS_PATH,
        classify_with_uncertainty,
        load_thresholds,
    )
    from data_pipeline.manifest_utils import REAL_GENERATOR_NAME, load_manifest
    from evaluation.threshold_tuning import load_predictions_csv
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import (
        DEFAULT_THRESHOLDS_PATH,
        classify_with_uncertainty,
        load_thresholds,
    )
    from data_pipeline.manifest_utils import REAL_GENERATOR_NAME, load_manifest
    from evaluation.threshold_tuning import load_predictions_csv

VERDICT_AI = "AI / Deepfake"
VERDICT_REAL = "Ảnh thật"
VERDICT_UNCERTAIN = "Chưa đủ cơ sở kết luận"


def join_manifest_and_predictions(
    manifest_rows: Sequence[Mapping[str, Any]],
    pred_rows: Sequence[Mapping[str, Any]],
    split: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Ghép các dòng manifest thuộc `split` với dự đoán theo `image_id`."""
    models = {str(r["model"]).strip() for r in pred_rows}
    if len(models) != 1:
        raise ValueError(
            f"File dự đoán phải thuộc đúng 1 mô hình, nhận được: {sorted(models)}"
        )
    model_name = next(iter(models))
    pred_map = {str(r["image_id"]).strip(): r for r in pred_rows}

    merged: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    for m_row in manifest_rows:
        if str(m_row["split"]).strip() != split:
            continue
        img_id = str(m_row["image_id"]).strip()
        p_row = pred_map.get(img_id)
        if p_row is None:
            missing_ids.append(img_id)
            continue
        merged.append(
            {
                **dict(m_row),
                "model": model_name,
                "score": float(p_row["score"]),
                "latency_ms": float(p_row.get("latency_ms", 0.0)),
            }
        )

    if missing_ids:
        sample_missing = ", ".join(missing_ids[:5])
        raise ValueError(
            f"Thiếu dự đoán của '{model_name}' cho {len(missing_ids)} ảnh thuộc split='{split}' "
            f"(ví dụ: {sample_missing})."
        )
    if not merged:
        raise ValueError(f"Không có bản ghi nào thuộc split='{split}' sau khi ghép dữ liệu.")

    return model_name, merged


def compute_binary_metrics_with_abstention(
    rows: Sequence[Mapping[str, Any]],
    model_name: str,
    thresholds: Mapping[str, tuple[float, float]],
) -> dict[str, Any]:
    """Tính trọn bộ chỉ số `scikit-learn` có xét vùng lưỡng lự cho một tập bản ghi."""
    if not rows:
        raise ValueError("Danh sách bản ghi cần tính metrics đang rỗng.")

    y_true = np.asarray([int(r["true_label"]) for r in rows], dtype=np.int32)
    scores = np.asarray([float(r["score"]) for r in rows], dtype=np.float64)
    latencies = np.asarray([float(r["latency_ms"]) for r in rows], dtype=np.float64)

    verdicts = [
        classify_with_uncertainty(
            float(sc),
            model_name=model_name,
            thresholds=thresholds,
        )
        for sc in scores
    ]

    pred_codes = np.asarray(
        [
            1 if v == VERDICT_AI else (0 if v == VERDICT_REAL else -1)
            for v in verdicts
        ],
        dtype=np.int32,
    )

    n_total = len(y_true)
    real_mask = y_true == 0
    ai_mask = y_true == 1
    n_real = int(real_mask.sum())
    n_ai = int(ai_mask.sum())

    decided_mask = pred_codes != -1
    uncertain_mask = ~decided_mask
    n_decided = int(decided_mask.sum())
    n_uncertain = int(uncertain_mask.sum())

    uncertain_real = int((uncertain_mask & real_mask).sum())
    uncertain_ai = int((uncertain_mask & ai_mask).sum())

    abstention_rate = n_uncertain / n_total
    coverage = n_decided / n_total

    has_both_classes = n_real > 0 and n_ai > 0
    roc_auc: float | None = (
        round(float(roc_auc_score(y_true, scores)), 4) if has_both_classes else None
    )
    avg_prec: float | None = (
        round(float(average_precision_score(y_true, scores)), 4)
        if has_both_classes
        else None
    )

    if n_decided > 0:
        y_dec = y_true[decided_mask]
        p_dec = pred_codes[decided_mask]
        cm = confusion_matrix(y_dec, p_dec, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        decided_acc = float(accuracy_score(y_dec, p_dec))
        decided_prec = float(precision_score(y_dec, p_dec, zero_division=0))
        decided_rec = float(recall_score(y_dec, p_dec, zero_division=0))
        decided_f1 = float(f1_score(y_dec, p_dec, zero_division=0))
    else:
        tn = fp = fn = tp = 0
        decided_acc = decided_prec = decided_rec = decided_f1 = 0.0

    fpr_real_overall = (fp / n_real) if n_real > 0 else None
    fpr_real_decided = (fp / (tn + fp)) if (tn + fp) > 0 else None
    overall_ai_recall = (tp / n_ai) if n_ai > 0 else None
    strict_overall_acc = (tp + tn) / n_total

    return {
        "total_samples": n_total,
        "real_samples": n_real,
        "ai_samples": n_ai,
        "decided_samples": n_decided,
        "uncertain_samples": n_uncertain,
        "abstention_rate": round(abstention_rate, 4),
        "coverage": round(coverage, 4),
        "roc_auc": roc_auc,
        "average_precision": avg_prec,
        "decided_accuracy": round(decided_acc, 4),
        "decided_precision": round(decided_prec, 4),
        "decided_recall": round(decided_rec, 4),
        "decided_f1": round(decided_f1, 4),
        "strict_overall_accuracy": round(strict_overall_acc, 4),
        "overall_ai_recall": (
            round(overall_ai_recall, 4) if overall_ai_recall is not None else None
        ),
        "fpr_real_overall": (
            round(fpr_real_overall, 4) if fpr_real_overall is not None else None
        ),
        "fpr_real_decided": (
            round(fpr_real_decided, 4) if fpr_real_decided is not None else None
        ),
        "confusion_matrix_decided": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "uncertain_real": uncertain_real,
            "uncertain_ai": uncertain_ai,
        },
        "latency_ms": {
            "mean": round(float(latencies.mean()), 2),
            "p50": round(float(np.percentile(latencies, 50)), 2),
            "p95": round(float(np.percentile(latencies, 95)), 2),
        },
    }


def evaluate_calibration_on_val(
    val_rows: Sequence[Mapping[str, Any]],
    model_name: str,
    n_bins: int = 10,
    plot_path: Path | None = None,
) -> dict[str, Any]:
    """Kiểm tra mức độ hiệu chỉnh xác suất (calibration) CHỈ TRÊN tập `val`."""
    y_val = np.asarray([int(r["true_label"]) for r in val_rows], dtype=np.int32)
    s_val = np.clip(
        np.asarray([float(r["score"]) for r in val_rows], dtype=np.float64),
        0.0,
        1.0,
    )

    brier = float(brier_score_loss(y_val, s_val))
    prob_true, prob_pred = calibration_curve(
        y_val, s_val, n_bins=n_bins, strategy="uniform"
    )

    # Tính Expected Calibration Error (ECE) theo n_bins chia đều [0, 1]
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_idx in range(n_bins):
        low_e, high_e = bin_edges[b_idx], bin_edges[b_idx + 1]
        if b_idx == n_bins - 1:
            in_bin = (s_val >= low_e) & (s_val <= high_e)
        else:
            in_bin = (s_val >= low_e) & (s_val < high_e)
        cnt = int(in_bin.sum())
        if cnt > 0:
            avg_conf = float(s_val[in_bin].mean())
            avg_acc = float(y_val[in_bin].mean())
            ece += (cnt / len(y_val)) * abs(avg_acc - avg_conf)

    is_well_calibrated = ece < 0.05 and brier < 0.10
    recommendation = (
        "Đã hiệu chỉnh tốt (ECE < 0.05)."
        if is_well_calibrated
        else (
            f"CHƯA HIỆU CHỈNH XÁC SUẤT (ECE={ece:.4f}, Brier={brier:.4f}): "
            "Bắt buộc giữ nguyên nhãn 'Điểm nghi ngờ' (score), tuyệt đối không hiển thị là xác suất."
        )
    )

    if plot_path is not None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plot_path.parent.mkdir(parents=True, exist_ok=True)
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Hiệu chỉnh lý tưởng")
            ax.plot(
                prob_pred,
                prob_true,
                marker="o",
                linewidth=2,
                label=f"{model_name} (ECE={ece:.3f}, Brier={brier:.3f})",
            )
            ax.set_xlabel("Điểm nghi ngờ trung bình trong bin (score)")
            ax.set_ylabel("Tỷ lệ ảnh AI thực tế (Fraction of positives)")
            ax.set_title(f"Reliability Diagram trên tập Val — {model_name}")
            ax.legend(loc="best")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(plot_path, dpi=150)
            plt.close(fig)
        except Exception as exc:  # noqa: BLE001
            print(f"[Cảnh báo] Không vẽ được biểu đồ calibration: {exc}")

    return {
        "split": "val",
        "samples": int(len(y_val)),
        "brier_score": round(brier, 4),
        "expected_calibration_error_ece": round(ece, 4),
        "prob_pred_bins": [round(float(x), 4) for x in prob_pred],
        "prob_true_bins": [round(float(x), 4) for x in prob_true],
        "is_well_calibrated": is_well_calibrated,
        "recommendation": recommendation,
        "plot_path": str(plot_path) if plot_path is not None else None,
    }


def _fmt_num(val: float | None, pct: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val:.2%}" if pct else f"{val:.4f}"


def _build_markdown_report(report: Mapping[str, Any]) -> str:
    model = report["model"]
    split = report["split"]
    low_t, high_t = report["thresholds"]["low"], report["thresholds"]["high"]
    ov = report["overall"]
    cm = ov["confusion_matrix_decided"]
    lat = ov["latency_ms"]

    lines = [
        f"# Báo Cáo Đánh Giá Mô Hình `{model}` (Tập `{split}`)",
        "",
        f"- **Ngưỡng đã khóa (`configs/thresholds.json`):** `low = {low_t:.6f}`, `high = {high_t:.6f}`",
        f"- **Tổng số mẫu đánh giá:** `{ov['total_samples']}` (Ảnh thật: `{ov['real_samples']}`, Ảnh AI: `{ov['ai_samples']}`)",
        f"- **Tỷ lệ vùng lưỡng lự (`Chưa đủ cơ sở kết luận`):** `{ov['abstention_rate']:.2%}` | **Độ phủ (Coverage):** `{ov['coverage']:.2%}`",
        f"- **ROC-AUC:** `{_fmt_num(ov['roc_auc'])}` | **Average Precision (AP):** `{_fmt_num(ov['average_precision'])}`",
        f"- **Trên phần có kết luận (Decided):** Accuracy = `{ov['decided_accuracy']:.4f}` | Precision = `{ov['decided_precision']:.4f}` | Recall = `{ov['decided_recall']:.4f}` | **F1 = `{ov['decided_f1']:.4f}`**",
        f"- **FPR trên ảnh thật:** `{_fmt_num(ov['fpr_real_overall'], pct=True)}` (toàn bộ ảnh thật) / `{_fmt_num(ov['fpr_real_decided'], pct=True)}` (trên ảnh thật có kết luận)",
        f"- **Confusion Matrix (Decided):** `TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}` *(Lưỡng lự: thật={cm['uncertain_real']}, AI={cm['uncertain_ai']})*",
        f"- **Latency (ms/ảnh):** `mean={lat['mean']:.2f}` | `p50={lat['p50']:.2f}` | `p95={lat['p95']:.2f}`",
        "",
        "## 1. Kết quả tách riêng theo từng mức `degradation`",
        "",
        "| Degradation | Số mẫu | ROC-AUC | AP | Abstention | Coverage | Decided Acc | Decided F1 | FPR ảnh thật (toàn tập) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for deg_name, m in report["by_degradation"].items():
        lines.append(
            f"| `{deg_name}` | {m['total_samples']} | {_fmt_num(m['roc_auc'])} | "
            f"{_fmt_num(m['average_precision'])} | {m['abstention_rate']:.2%} | "
            f"{m['coverage']:.2%} | {m['decided_accuracy']:.4f} | {m['decided_f1']:.4f} | "
            f"{_fmt_num(m['fpr_real_overall'], pct=True)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Kết quả tách riêng theo từng `generator` (ghép cặp `<AI generator> vs real`)",
            "",
            "| AI Generator (vs Real) | Phạm vi ảnh | Số mẫu | ROC-AUC | AP | Abstention | Decided Acc | Decided F1 | Recall AI (toàn tập) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key_label, m in report["by_generator_paired_with_real"].items():
        gen_Part, scope_part = key_label.split("__", 1) if "__" in key_label else (key_label, "all")
        lines.append(
            f"| `{gen_Part}` | `{scope_part}` | {m['total_samples']} | {_fmt_num(m['roc_auc'])} | "
            f"{_fmt_num(m['average_precision'])} | {m['abstention_rate']:.2%} | "
            f"{m['decided_accuracy']:.4f} | {m['decided_f1']:.4f} | "
            f"{_fmt_num(m['overall_ai_recall'], pct=True)} |"
        )

    if report.get("calibration_on_val") is not None:
        cal = report["calibration_on_val"]
        lines.extend(
            [
                "",
                "## 3. Kiểm tra Calibration trên tập `val`",
                "",
                f"- **Brier Score:** `{cal['brier_score']:.4f}`",
                f"- **Expected Calibration Error (ECE):** `{cal['expected_calibration_error_ece']:.4f}`",
                f"- **Kết luận nhãn hiển thị:** {cal['recommendation']}",
            ]
        )

    return "\n".join(lines) + "\n"


def _write_breakdown_csv(
    csv_path: Path,
    key_header: str,
    mapping: Mapping[str, Mapping[str, Any]],
) -> None:
    fieldnames = [
        key_header,
        "total_samples",
        "roc_auc",
        "average_precision",
        "abstention_rate",
        "coverage",
        "decided_accuracy",
        "decided_precision",
        "decided_recall",
        "decided_f1",
        "overall_ai_recall",
        "fpr_real_overall",
        "fpr_real_decided",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for k, m in mapping.items():
            lat = m["latency_ms"]
            writer.writerow(
                {
                    key_header: k,
                    "total_samples": m["total_samples"],
                    "roc_auc": m["roc_auc"],
                    "average_precision": m["average_precision"],
                    "abstention_rate": m["abstention_rate"],
                    "coverage": m["coverage"],
                    "decided_accuracy": m["decided_accuracy"],
                    "decided_precision": m["decided_precision"],
                    "decided_recall": m["decided_recall"],
                    "decided_f1": m["decided_f1"],
                    "overall_ai_recall": m["overall_ai_recall"],
                    "fpr_real_overall": m["fpr_real_overall"],
                    "fpr_real_decided": m["fpr_real_decided"],
                    "latency_mean_ms": lat["mean"],
                    "latency_p50_ms": lat["p50"],
                    "latency_p95_ms": lat["p95"],
                }
            )


def evaluate_model_predictions(
    manifest_rows: Sequence[Mapping[str, Any]],
    pred_rows: Sequence[Mapping[str, Any]],
    thresholds: Mapping[str, tuple[float, float]],
    split: str = "test",
    check_calibration_on_val: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Đánh giá đầy đủ một mô hình trên `split` chỉ định và xuất các bảng báo cáo."""
    model_name, rows = join_manifest_and_predictions(manifest_rows, pred_rows, split=split)
    if model_name not in thresholds:
        raise KeyError(
            f"Không tìm thấy ngưỡng của mô hình '{model_name}' trong configs/thresholds.json."
        )
    low_t, high_t = thresholds[model_name]

    overall = compute_binary_metrics_with_abstention(rows, model_name, thresholds)

    # 1. Tách riêng theo từng mức degradation (giữ thứ tự logic: original trước)
    all_degs = sorted({str(r["degradation"]).strip() for r in rows})
    if "original" in all_degs:
        ordered_degs = ["original"] + [d for d in all_degs if d != "original"]
    else:
        ordered_degs = all_degs

    by_degradation: dict[str, dict[str, Any]] = {}
    for deg in ordered_degs:
        deg_slice = [r for r in rows if str(r["degradation"]).strip() == deg]
        by_degradation[deg] = compute_binary_metrics_with_abstention(
            deg_slice, model_name, thresholds
        )

    # 2. Tách riêng theo từng AI generator (ghép với tập real cùng split để tính đủ ROC-AUC/AP/F1)
    real_all = [r for r in rows if int(r["true_label"]) == 0]
    real_orig = [
        r for r in real_all if str(r["degradation"]).strip() == "original"
    ]
    ai_generators = sorted(
        {
            str(r["generator"]).strip()
            for r in rows
            if int(r["true_label"]) == 1
            and str(r["generator"]).strip() != REAL_GENERATOR_NAME
        }
    )

    by_generator_paired: dict[str, dict[str, Any]] = {}
    for gen in ai_generators:
        gen_all = [r for r in rows if str(r["generator"]).strip() == gen]
        gen_orig = [
            r for r in gen_all if str(r["degradation"]).strip() == "original"
        ]
        if gen_orig and real_orig:
            by_generator_paired[f"{gen}__original"] = (
                compute_binary_metrics_with_abstention(
                    real_orig + gen_orig, model_name, thresholds
                )
            )
        by_generator_paired[f"{gen}__all_degradations"] = (
            compute_binary_metrics_with_abstention(
                real_all + gen_all, model_name, thresholds
            )
        )

    # 3. Thống kê riêng từng nguồn đơn lẻ (real / từng generator)
    by_single_source: dict[str, dict[str, Any]] = {}
    for src_name in [REAL_GENERATOR_NAME] + ai_generators:
        src_rows = [r for r in rows if str(r["generator"]).strip() == src_name]
        if src_rows:
            by_single_source[src_name] = compute_binary_metrics_with_abstention(
                src_rows, model_name, thresholds
            )

    # 4. Kiểm tra calibration trên tập val (tùy chọn)
    calibration_info: dict[str, Any] | None = None
    if check_calibration_on_val:
        try:
            _, val_rows = join_manifest_and_predictions(
                manifest_rows, pred_rows, split="val"
            )
            plot_file = (
                output_dir / f"calibration_{model_name.lower()}_val.png"
                if output_dir is not None
                else None
            )
            calibration_info = evaluate_calibration_on_val(
                val_rows, model_name=model_name, plot_path=plot_file
            )
        except ValueError as exc:
            print(f"[Cảnh báo] Bỏ qua kiểm tra calibration trên val: {exc}")

    report: dict[str, Any] = {
        "model": model_name,
        "split": split,
        "thresholds": {"low": low_t, "high": high_t},
        "overall": overall,
        "by_degradation": by_degradation,
        "by_generator_paired_with_real": by_generator_paired,
        "by_single_source": by_single_source,
        "calibration_on_val": calibration_info,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{model_name.lower()}_{split}"
        json_path = output_dir / f"metrics_{tag}.json"
        md_path = output_dir / f"metrics_{tag}.md"
        deg_csv = output_dir / f"metrics_by_degradation_{tag}.csv"
        gen_csv = output_dir / f"metrics_by_generator_{tag}.csv"

        json_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        md_path.write_text(_build_markdown_report(report), encoding="utf-8")
        _write_breakdown_csv(deg_csv, "degradation", by_degradation)
        _write_breakdown_csv(gen_csv, "generator_scope", by_generator_paired)

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Tính đầy đủ bộ chỉ số đánh giá bằng scikit-learn với ngưỡng đã khóa "
            "trong configs/thresholds.json."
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
        help="Một hoặc nhiều file CSV dự đoán cần đánh giá (vd: preds_ufd.csv preds_npr.csv).",
    )
    parser.add_argument(
        "--thresholds-path",
        type=Path,
        default=DEFAULT_THRESHOLDS_PATH,
        help=f"Đường dẫn tới configs/thresholds.json đã khóa (mặc định: {DEFAULT_THRESHOLDS_PATH}).",
    )
    parser.add_argument(
        "--split",
        choices=("test", "val"),
        default="test",
        help="Tập dữ liệu cần đánh giá (mặc định: test — chỉ chạy chính thức 1 lần sau khi khóa ngưỡng).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Thư mục lưu báo cáo JSON, Markdown và CSV (vd: .../outputs/reports).",
    )
    parser.add_argument(
        "--check-calibration-on-val",
        action="store_true",
        help="Kiểm tra Brier Score & ECE bằng sklearn.calibration trên tập val và vẽ Reliability Diagram.",
    )
    args = parser.parse_args(argv)

    thresholds = load_thresholds(args.thresholds_path)
    if not thresholds:
        raise RuntimeError(
            f"Không đọc được ngưỡng nào từ '{args.thresholds_path}'. "
            "Hãy chạy `evaluation/threshold_tuning.py` trên tập val trước."
        )

    if args.split == "test":
        print(
            "[KỶ LUẬT TEST] Đang chạy đánh giá chính thức trên `split == 'test'` với "
            f"ngưỡng đã khóa từ '{args.thresholds_path}'."
        )

    manifest_rows = load_manifest(args.manifest_csv)
    for pred_path in args.preds_csv:
        pred_rows = load_predictions_csv(pred_path)
        report = evaluate_model_predictions(
            manifest_rows=manifest_rows,
            pred_rows=pred_rows,
            thresholds=thresholds,
            split=args.split,
            check_calibration_on_val=args.check_calibration_on_val,
            output_dir=args.output_dir,
        )
        print("\n" + _build_markdown_report(report))
        if args.output_dir is not None:
            print(f"[OK] Đã lưu trọn bộ báo cáo của `{report['model']}` vào: {args.output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
