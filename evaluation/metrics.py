"""Đánh giá toàn diện mô hình phát hiện ảnh tĩnh sinh bởi AI với ngưỡng đã khóa trên `val`.

Kỷ luật khoa học & Diễn giải chuẩn (cập nhật theo phản biện của Thầy Bách):
1. Đọc cặp ngưỡng `(low, high)` đã khóa từ `configs/thresholds.json` (chọn trên `split == "val"`).
   Tuyệt đối không dùng kết quả `test` để chỉnh lại ngưỡng.
2. Trình bày **Ma trận quyết định 2×3** (2 lớp nhãn thật × 3 nhánh đầu ra:
   `Chưa phát hiện dấu hiệu AI theo mô hình này`, `Chưa đủ cơ sở kết luận`, `Có dấu hiệu ảnh AI`).
3. Luôn đặt **`Recall AI toàn lớp` (`TP / N_AI`)** làm chỉ số phát hiện chính bên cạnh
   `AI về nhánh chưa phát hiện (`FN / N_AI`)`, `AI chưa kết luận (`Uncertain_AI / N_AI`)`,
   `Recall AI trên phần có kết luận (`TP / (TP + FN)`)` và `Coverage`. Không dùng riêng
   `Decided Recall` hay `FPR thấp` để kết luận mô hình nhận biết ảnh AI tốt.
4. Báo rõ `FPR <= 5%` là mục tiêu chọn ngưỡng trên `val` (`original`), **không phải bảo đảm**
   cho mọi điều kiện trên `test` (tự động gắn cờ các điều kiện có `FPR > 5%`).
5. Mọi khoảng tin cậy 95% (`95% CI`) đều tính bằng **Cluster Bootstrap theo `group_id`**
   (giữ toàn bộ biến thể của cùng một ảnh gốc trong cùng cluster, ví dụ `1,200` ảnh gốc trên `test`,
   không coi `6,000` biến thể là các mẫu độc lập).
6. Trong bảng theo `generator` (ghép cặp `<AI generator> vs real`), báo rõ số cụm ảnh gốc
   (`n_groups`), tỷ lệ lớp AI (`Prevalence AI`), `Balanced Accuracy` (toàn lớp & có kết luận),
   và cảnh báo không dùng `Accuracy` thô khi mất cân bằng lớp `2:1`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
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
        LABEL_AI_SIGNAL,
        LABEL_NO_AI_SIGNAL,
        LABEL_UNCERTAIN,
        classify_with_uncertainty,
        load_thresholds,
    )
    from data_pipeline.manifest_utils import REAL_GENERATOR_NAME, load_manifest
    from evaluation.threshold_tuning import load_predictions_csv
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import (
        DEFAULT_THRESHOLDS_PATH,
        LABEL_AI_SIGNAL,
        LABEL_NO_AI_SIGNAL,
        LABEL_UNCERTAIN,
        classify_with_uncertainty,
        load_thresholds,
    )
    from data_pipeline.manifest_utils import REAL_GENERATOR_NAME, load_manifest
    from evaluation.threshold_tuning import load_predictions_csv

VERDICT_AI = LABEL_AI_SIGNAL
VERDICT_REAL = LABEL_NO_AI_SIGNAL
VERDICT_UNCERTAIN = LABEL_UNCERTAIN

VAL_FPR_TARGET = 0.05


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
        raw_dev = str(p_row.get("device", "") or "").strip()
        merged.append(
            {
                **dict(m_row),
                "model": model_name,
                "score": float(p_row["score"]),
                "latency_ms": float(p_row.get("latency_ms", 0.0)),
                "device": raw_dev if raw_dev else "unspecified",
                "batch_size": p_row.get("batch_size"),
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

    # Khóa thứ tự bản ghi đầu vào tất định theo (group_id, image_id) để bất biến với thứ tự dòng trong CSV
    merged.sort(
        key=lambda r: (
            str(r.get("group_id") or r["image_id"]).strip(),
            str(r["image_id"]).strip(),
        )
    )
    return model_name, merged


def _safe_ci_pair(values: np.ndarray) -> list[float] | None:
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return None
    low_v, high_v = np.percentile(valid, [2.5, 97.5])
    return [round(float(low_v), 4), round(float(high_v), 4)]


def compute_group_bootstrap_ci(
    rows: Sequence[Mapping[str, Any]],
    model_name: str,
    thresholds: Mapping[str, tuple[float, float]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Tính khoảng tin cậy 95% theo Cluster Bootstrap trên đơn vị độc lập `group_id`.

    Mỗi lần lấy mẫu lại (resample with replacement) rút `G` cụm `group_id` từ `G` cụm gốc,
    giữ nguyên mọi biến thể (`original`, `jpeg_90`, `jpeg_75`, `jpeg_50`, `resize_50pct`)
    thuộc cùng `group_id` trong một cụm để không phóng đại cỡ mẫu độc lập.
    """
    if not rows or n_bootstrap <= 0:
        return {}

    # Gom thống kê mức cụm theo từng `group_id` và KHÓA THỨ TỰ CỤM theo bảng chữ cái `sorted(group_id)`
    # để kết quả PRNG `np.random.default_rng(seed)` hoàn toàn tất định, bất biến với thứ tự dòng đầu vào.
    stats_by_gid: dict[str, list[int]] = {}
    # Thứ tự cột trong mỗi vector cụm:
    # [0:n_total, 1:n_real, 2:n_ai, 3:n_decided, 4:tn, 5:fp, 6:fn, 7:tp, 8:unc_real, 9:unc_ai]

    for r in rows:
        gid = str(r.get("group_id") or r["image_id"]).strip()
        st = stats_by_gid.get(gid)
        if st is None:
            st = [0] * 10
            stats_by_gid[gid] = st

        y = int(r["true_label"])
        verdict = classify_with_uncertainty(
            float(r["score"]),
            model_name=model_name,
            thresholds=thresholds,
        )
        st[0] += 1
        if y == 0:
            st[1] += 1
            if verdict == VERDICT_REAL:
                st[3] += 1
                st[4] += 1
            elif verdict == VERDICT_AI:
                st[3] += 1
                st[5] += 1
            else:
                st[8] += 1
        else:
            st[2] += 1
            if verdict == VERDICT_AI:
                st[3] += 1
                st[7] += 1
            elif verdict == VERDICT_REAL:
                st[3] += 1
                st[6] += 1
            else:
                st[9] += 1

    ordered_gids = sorted(stats_by_gid.keys())
    cluster_stats = [stats_by_gid[g] for g in ordered_gids]
    mat = np.asarray(cluster_stats, dtype=np.float64)  # (G, 10)
    n_clusters = mat.shape[0]
    if n_clusters < 2:
        return {"n_clusters": n_clusters, "n_bootstrap": 0, "metrics": {}}

    rng = np.random.default_rng(seed)
    totals = np.zeros((n_bootstrap, 10), dtype=np.float64)
    chunk_size = 250
    for start in range(0, n_bootstrap, chunk_size):
        end = min(n_bootstrap, start + chunk_size)
        sampled_idx = rng.integers(0, n_clusters, size=(end - start, n_clusters))
        totals[start:end] = mat[sampled_idx].sum(axis=1)

    n_tot = totals[:, 0]
    n_real = totals[:, 1]
    n_ai = totals[:, 2]
    n_dec = totals[:, 3]
    tn = totals[:, 4]
    fp = totals[:, 5]
    fn = totals[:, 6]
    tp = totals[:, 7]
    unc_real = totals[:, 8]
    unc_ai = totals[:, 9]

    with np.errstate(divide="ignore", invalid="ignore"):
        coverage = np.where(n_tot > 0, n_dec / n_tot, np.nan)
        abstention = np.where(n_tot > 0, (unc_real + unc_ai) / n_tot, np.nan)

        overall_ai_recall = np.where(n_ai > 0, tp / n_ai, np.nan)
        fnr_ai_overall = np.where(n_ai > 0, fn / n_ai, np.nan)
        abstention_ai_rate = np.where(n_ai > 0, unc_ai / n_ai, np.nan)

        fpr_real_overall = np.where(n_real > 0, fp / n_real, np.nan)
        tnr_real_overall = np.where(n_real > 0, tn / n_real, np.nan)
        abstention_real_rate = np.where(n_real > 0, unc_real / n_real, np.nan)

        dec_ai = tp + fn
        dec_real = tn + fp
        decided_recall = np.where(dec_ai > 0, tp / dec_ai, np.nan)
        fpr_real_decided = np.where(dec_real > 0, fp / dec_real, np.nan)
        tnr_real_decided = np.where(dec_real > 0, tn / dec_real, np.nan)

        f1_denom = 2.0 * tp + fp + fn
        decided_f1 = np.where(f1_denom > 0, (2.0 * tp) / f1_denom, np.nan)

        bal_acc_overall = np.where(
            (n_real > 0) & (n_ai > 0),
            0.5 * (tnr_real_overall + overall_ai_recall),
            np.nan,
        )
        bal_acc_decided = np.where(
            (dec_real > 0) & (dec_ai > 0),
            0.5 * (tnr_real_decided + decided_recall),
            np.nan,
        )

    return {
        "unit": "group_id",
        "cluster_ordering": "lexicographical_sorted_group_id",
        "prng": "numpy.random.default_rng (PCG64)",
        "percentile_method": "numpy.percentile linear",
        "n_clusters": int(n_clusters),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "metrics": {
            "overall_ai_recall": _safe_ci_pair(overall_ai_recall),
            "fnr_ai_overall": _safe_ci_pair(fnr_ai_overall),
            "abstention_ai_rate": _safe_ci_pair(abstention_ai_rate),
            "fpr_real_overall": _safe_ci_pair(fpr_real_overall),
            "tnr_real_overall": _safe_ci_pair(tnr_real_overall),
            "abstention_real_rate": _safe_ci_pair(abstention_real_rate),
            "coverage": _safe_ci_pair(coverage),
            "abstention_rate": _safe_ci_pair(abstention),
            "decided_recall": _safe_ci_pair(decided_recall),
            "fpr_real_decided": _safe_ci_pair(fpr_real_decided),
            "decided_f1": _safe_ci_pair(decided_f1),
            "balanced_accuracy_overall": _safe_ci_pair(bal_acc_overall),
            "balanced_accuracy_decided": _safe_ci_pair(bal_acc_decided),
        },
    }


def _summarize_latency(rows: Sequence[Mapping[str, Any]], latencies: np.ndarray) -> dict[str, Any]:
    lat_mean = round(float(latencies.mean()), 2)
    lat_p50 = round(float(np.percentile(latencies, 50)), 2)
    lat_p95 = round(float(np.percentile(latencies, 95)), 2)
    lat_min = round(float(latencies.min()), 2)
    lat_max = round(float(latencies.max()), 2)

    by_dev_lists: dict[str, list[float]] = defaultdict(list)
    by_dev_bs: dict[str, set[int]] = defaultdict(set)
    batch_sizes_seen: set[int] = set()
    for r in rows:
        dev = str(r.get("device", "unspecified") or "unspecified").strip() or "unspecified"
        lat_v = float(r.get("latency_ms", 0.0))
        if dev == "unspecified":
            dev = (
                "inferred_cpu_batch (>500ms)"
                if lat_v > 500.0
                else "inferred_gpu_batch (<=500ms)"
            )
        by_dev_lists[dev].append(lat_v)
        bs = r.get("batch_size")
        if isinstance(bs, int) and bs > 0:
            batch_sizes_seen.add(bs)
            by_dev_bs[dev].add(bs)

    by_device_summary: dict[str, dict[str, Any]] = {}
    for dev, vals in sorted(by_dev_lists.items()):
        arr = np.asarray(vals, dtype=np.float64)
        by_device_summary[dev] = {
            "count": int(arr.size),
            "batch_sizes": sorted(by_dev_bs.get(dev, set())),
            "mean": round(float(arr.mean()), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
        }

    multiple_devices = len(by_device_summary) > 1
    bimodal_suspected = multiple_devices or (
        lat_p50 > 0 and (lat_p95 / lat_p50) > 5.0 and lat_max > 500.0
    )

    warning: str | None = None
    if bimodal_suspected:
        warning = (
            "Dữ liệu CSV trộn nhiều thiết bị phần cứng (ví dụ tái sử dụng dự đoán CPU cho ảnh original "
            "kết hợp dự đoán GPU cho ảnh biến thể qua --reuse-preds-csv). Tuyệt đối KHÔNG báo cáo con số "
            "mean/p95 gộp chung; chỉ báo riêng từng thiết bị và batch throughput bên dưới (chưa phải latency 1 ảnh trên UI)."
        )

    return {
        "pooled_valid": not bimodal_suspected,
        "mean": None if bimodal_suspected else lat_mean,
        "p50": None if bimodal_suspected else lat_p50,
        "p95": None if bimodal_suspected else lat_p95,
        "min": None if bimodal_suspected else lat_min,
        "max": None if bimodal_suspected else lat_max,
        "raw_mixed_do_not_report": (
            {"mean": lat_mean, "p50": lat_p50, "p95": lat_p95}
            if bimodal_suspected
            else None
        ),
        "measurement_type": "batch_throughput_ms_per_image",
        "batch_sizes_recorded": sorted(batch_sizes_seen),
        "by_device": by_device_summary,
        "mixed_hardware_suspected": bimodal_suspected,
        "warning": warning,
    }


def compute_binary_metrics_with_abstention(
    rows: Sequence[Mapping[str, Any]],
    model_name: str,
    thresholds: Mapping[str, tuple[float, float]],
    compute_ci: bool = True,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Tính trọn bộ ma trận 2×3, chỉ số toàn lớp, chỉ số vùng quyết định và 95% CI theo `group_id`."""
    if not rows:
        raise ValueError("Danh sách bản ghi cần tính metrics đang rỗng.")

    y_true = np.asarray([int(r["true_label"]) for r in rows], dtype=np.int32)
    scores = np.asarray([float(r["score"]) for r in rows], dtype=np.float64)
    latencies = np.asarray([float(r["latency_ms"]) for r in rows], dtype=np.float64)

    all_groups = {str(r.get("group_id") or r["image_id"]).strip() for r in rows}
    real_groups = {
        str(r.get("group_id") or r["image_id"]).strip()
        for r in rows
        if int(r["true_label"]) == 0
    }
    ai_groups = {
        str(r.get("group_id") or r["image_id"]).strip()
        for r in rows
        if int(r["true_label"]) == 1
    }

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
    ai_prevalence = n_ai / n_total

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

    # Tỷ lệ toàn lớp theo từng hàng của ma trận 2×3
    tnr_real_overall = (tn / n_real) if n_real > 0 else None
    abstention_real_rate = (uncertain_real / n_real) if n_real > 0 else None
    fpr_real_overall = (fp / n_real) if n_real > 0 else None

    fnr_ai_overall = (fn / n_ai) if n_ai > 0 else None
    abstention_ai_rate = (uncertain_ai / n_ai) if n_ai > 0 else None
    overall_ai_recall = (tp / n_ai) if n_ai > 0 else None

    fpr_real_decided = (fp / (tn + fp)) if (tn + fp) > 0 else None
    tnr_real_decided = (tn / (tn + fp)) if (tn + fp) > 0 else None
    strict_overall_acc = (tp + tn) / n_total

    balanced_acc_overall: float | None = (
        0.5 * (tnr_real_overall + overall_ai_recall)
        if (tnr_real_overall is not None and overall_ai_recall is not None)
        else None
    )
    balanced_acc_decided: float | None = (
        0.5 * (tnr_real_decided + decided_rec)
        if (tnr_real_decided is not None and (tp + fn) > 0)
        else None
    )

    exceeds_val_fpr_target = (
        bool(fpr_real_overall > VAL_FPR_TARGET)
        if fpr_real_overall is not None
        else False
    )

    ci_info = (
        compute_group_bootstrap_ci(
            rows,
            model_name=model_name,
            thresholds=thresholds,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        if compute_ci
        else None
    )

    return {
        "total_samples": n_total,
        "real_samples": n_real,
        "ai_samples": n_ai,
        "ai_prevalence": round(ai_prevalence, 4),
        "unique_groups_total": len(all_groups),
        "unique_groups_real": len(real_groups),
        "unique_groups_ai": len(ai_groups),
        "decided_samples": n_decided,
        "uncertain_samples": n_uncertain,
        "abstention_rate": round(abstention_rate, 4),
        "coverage": round(coverage, 4),
        "roc_auc": roc_auc,
        "average_precision": avg_prec,
        "overall_ai_recall": (
            round(overall_ai_recall, 4) if overall_ai_recall is not None else None
        ),
        "fnr_ai_overall": (
            round(fnr_ai_overall, 4) if fnr_ai_overall is not None else None
        ),
        "abstention_ai_rate": (
            round(abstention_ai_rate, 4) if abstention_ai_rate is not None else None
        ),
        "fpr_real_overall": (
            round(fpr_real_overall, 4) if fpr_real_overall is not None else None
        ),
        "tnr_real_overall": (
            round(tnr_real_overall, 4) if tnr_real_overall is not None else None
        ),
        "abstention_real_rate": (
            round(abstention_real_rate, 4) if abstention_real_rate is not None else None
        ),
        "exceeds_val_fpr_target_5pct": exceeds_val_fpr_target,
        "balanced_accuracy_overall": (
            round(balanced_acc_overall, 4)
            if balanced_acc_overall is not None
            else None
        ),
        "balanced_accuracy_decided": (
            round(balanced_acc_decided, 4)
            if balanced_acc_decided is not None
            else None
        ),
        "decided_accuracy": round(decided_acc, 4),
        "decided_precision": round(decided_prec, 4),
        "decided_recall": round(decided_rec, 4),
        "decided_f1": round(decided_f1, 4),
        "strict_overall_accuracy": round(strict_overall_acc, 4),
        "fpr_real_decided": (
            round(fpr_real_decided, 4) if fpr_real_decided is not None else None
        ),
        "matrix_2x3": {
            "labels": {
                "no_ai_signal": VERDICT_REAL,
                "uncertain": VERDICT_UNCERTAIN,
                "ai_signal": VERDICT_AI,
            },
            "real": {
                "total": n_real,
                "no_ai_signal_tn": tn,
                "uncertain": uncertain_real,
                "ai_signal_fp": fp,
                "no_ai_signal_rate": (
                    round(tnr_real_overall, 4) if tnr_real_overall is not None else None
                ),
                "uncertain_rate": (
                    round(abstention_real_rate, 4)
                    if abstention_real_rate is not None
                    else None
                ),
                "ai_signal_fpr": (
                    round(fpr_real_overall, 4) if fpr_real_overall is not None else None
                ),
            },
            "ai": {
                "total": n_ai,
                "no_ai_signal_fn": fn,
                "uncertain": uncertain_ai,
                "ai_signal_tp": tp,
                "no_ai_signal_fnr": (
                    round(fnr_ai_overall, 4) if fnr_ai_overall is not None else None
                ),
                "uncertain_rate": (
                    round(abstention_ai_rate, 4)
                    if abstention_ai_rate is not None
                    else None
                ),
                "ai_signal_recall": (
                    round(overall_ai_recall, 4)
                    if overall_ai_recall is not None
                    else None
                ),
            },
        },
        "confusion_matrix_decided": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "uncertain_real": uncertain_real,
            "uncertain_ai": uncertain_ai,
        },
        "ci95_cluster_bootstrap": ci_info,
        "latency_ms": _summarize_latency(rows, latencies),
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


def _fmt_with_ci(
    val: float | None,
    ci_pair: Sequence[float] | None,
    pct: bool = True,
) -> str:
    if val is None:
        return "N/A"
    base = _fmt_num(val, pct=pct)
    if not ci_pair or len(ci_pair) != 2:
        return base
    low_s = _fmt_num(ci_pair[0], pct=pct)
    high_s = _fmt_num(ci_pair[1], pct=pct)
    return f"{base} [{low_s}, {high_s}]"


def _get_ci(m: Mapping[str, Any], key: str) -> Sequence[float] | None:
    ci_block = m.get("ci95_cluster_bootstrap") or {}
    metrics_ci = ci_block.get("metrics") or {}
    return metrics_ci.get(key)


def _build_markdown_report(report: Mapping[str, Any]) -> str:
    model = report["model"]
    split = report["split"]
    low_t, high_t = report["thresholds"]["low"], report["thresholds"]["high"]
    ov = report["overall"]
    cm = ov["confusion_matrix_decided"]
    lat = ov["latency_ms"]
    ci_meta = ov.get("ci95_cluster_bootstrap") or {}
    n_boot = ci_meta.get("n_bootstrap", 0)

    exceeded_degs = [
        f"`{deg}` (`{m['fpr_real_overall']:.2%}`)"
        for deg, m in report["by_degradation"].items()
        if m.get("exceeds_val_fpr_target_5pct")
    ]
    fpr_target_note = (
        f"Có điều kiện vượt 5% trên `{split}`: {', '.join(exceeded_degs)}."
        if exceeded_degs
        else f"Tất cả điều kiện trên `{split}` đều <= 5%."
    )

    orig_m = report["by_degradation"].get("original")

    lines = [
        f"# Báo Cáo Đánh Giá Mô Hình `{model}` (Tập `{split}`)",
        "",
        f"- **Ngưỡng đã khóa từ tập `val` (`configs/thresholds.json`):** `low = {low_t:.6f}`, `high = {high_t:.6f}` *(tuyệt đối không tinh chỉnh lại trên `test`)*",
        f"- **Đơn vị độc lập (`group_id`):** **`{ov['unique_groups_total']}` cụm ảnh gốc** (Ảnh thật: `{ov['unique_groups_real']}`, Ảnh AI: `{ov['unique_groups_ai']}`) × các điều kiện = **`{ov['total_samples']}` bản ghi** (Ảnh thật: `{ov['real_samples']}`, Ảnh AI: `{ov['ai_samples']}`, Prevalence AI = `{ov['ai_prevalence']:.2%}`)",
        f"- **Khoảng tin cậy 95% (`[95% CI]`):** Cluster bootstrap theo `group_id` (`B = {n_boot}` lần lấy mẫu cụm, giữ nguyên mọi biến thể cùng ảnh gốc).",
        f"- **Chỉ số không phụ thuộc ngưỡng (gộp 5 điều kiện):** `ROC-AUC = {_fmt_num(ov['roc_auc'])}` | `AP = {_fmt_num(ov['average_precision'])}`"
        + (
            f" *(riêng ảnh gốc `original`: `ROC-AUC = {_fmt_num(orig_m['roc_auc'])}`, `AP = {_fmt_num(orig_m['average_precision'])}`)*"
            if orig_m is not None
            else ""
        ),
        f"- **Phát hiện ảnh AI toàn lớp (`TP / N_AI` — chỉ số chính):** **`{_fmt_with_ci(ov['overall_ai_recall'], _get_ci(ov, 'overall_ai_recall'), pct=True)}`** (`{cm['tp']}/{ov['ai_samples']}`) | **AI bị đưa về nhánh chưa phát hiện (`FN / N_AI`):** **`{_fmt_with_ci(ov['fnr_ai_overall'], _get_ci(ov, 'fnr_ai_overall'), pct=True)}`** (`{cm['fn']}/{ov['ai_samples']}`) | **AI chưa kết luận:** **`{_fmt_with_ci(ov['abstention_ai_rate'], _get_ci(ov, 'abstention_ai_rate'), pct=True)}`** (`{cm['uncertain_ai']}/{ov['ai_samples']}`)",
        f"- **Cảnh báo nhầm trên toàn bộ ảnh thật (`FP / N_Real`):** **`{_fmt_with_ci(ov['fpr_real_overall'], _get_ci(ov, 'fpr_real_overall'), pct=True)}`** (`{cm['fp']}/{ov['real_samples']}`) *(trên phần ảnh thật có kết luận: `{_fmt_num(ov['fpr_real_decided'], pct=True)}`)*",
        f"- **Độ phủ có kết luận (`Coverage`):** **`{_fmt_with_ci(ov['coverage'], _get_ci(ov, 'coverage'), pct=True)}`** (`{ov['decided_samples']}/{ov['total_samples']}`) | **Vùng lưỡng lự (`{VERDICT_UNCERTAIN}`):** `{ov['abstention_rate']:.2%}`",
        f"- **Chỉ số trên riêng phần có kết luận (`Decided` — luôn đọc kèm `Coverage` & `Recall toàn lớp`):** Decided Recall = `{_fmt_num(ov['decided_recall'], pct=True)}` | Decided Precision = `{_fmt_num(ov['decided_precision'], pct=True)}` | Decided F1 = `{ov['decided_f1']:.4f}` | Balanced Acc (toàn lớp / có kết luận) = `{_fmt_num(ov['balanced_accuracy_overall'], pct=True)}` / `{_fmt_num(ov['balanced_accuracy_decided'], pct=True)}`",
        f"- **Lưu ý mục tiêu chọn ngưỡng `FPR <= 5%`:** Đây là tiêu chí chọn ngưỡng trên `val` (`original`), **không phải bảo đảm** trên mọi nhóm `test`. {fpr_target_note}",
    ]

    if lat.get("pooled_valid", True) and lat.get("mean") is not None:
        bs_str = (
            f", batch_size={lat['batch_sizes_recorded']}"
            if lat.get("batch_sizes_recorded")
            else ""
        )
        dev_names = ", ".join(lat.get("by_device", {}).keys()) or "unspecified"
        lines.append(
            f"- **Throughput quy đổi batch ghi nhận trong CSV (`ms/ảnh`, thiết bị `{dev_names}`{bs_str} — không phải latency 1 ảnh trên UI):** "
            f"`mean={lat['mean']:.2f}` | `p50={lat['p50']:.2f}` | `p95={lat['p95']:.2f}` (`min={lat['min']:.2f}`, `max={lat['max']:.2f}`)"
        )
    else:
        lines.append(
            "- **Throughput quy đổi batch ghi nhận trong CSV (`ms/ảnh`, tách riêng theo thiết bị & `batch_size` — KHÔNG gộp chung CPU/GPU, không phải latency 1 ảnh trên UI):**"
        )
        for dev, info in lat.get("by_device", {}).items():
            bs_note = f", batch={info['batch_sizes']}" if info.get("batch_sizes") else ""
            lines.append(
                f"  - **`{dev}`** (`n={info['count']}`{bs_note}): "
                f"`mean={info['mean']:.2f} ms/ảnh` | `p50={info['p50']:.2f} ms` | `p95={info['p95']:.2f} ms` "
                f"(`min={info['min']:.2f}`, `max={info['max']:.2f}`)"
            )
        if lat.get("warning"):
            lines.append(f"  - **⚠️ Lưu ý kiểm toán log:** {lat['warning']}")

    lines.extend(
        [
            "",
            "> **Lưu ý phương pháp luận:** Số gộp `overall` phản ánh hỗn hợp thực nghiệm gồm 5 điều kiện đã chọn (`original`, `jpeg_90`, `jpeg_75`, `jpeg_50`, `resize_50pct`), **không đại diện phân phối lưu lượng thực tế**. Khi báo cáo cần ưu tiên đọc dòng `original` và bảng tách từng điều kiện bên dưới. `FPR` thấp không đủ để kết luận hệ thống nhận biết ảnh AI tốt khi `Recall AI toàn lớp` còn thấp.",
            "",
            "## 1. Ma trận quyết định 2×3 (Toàn bộ tập đánh giá)",
            "",
            f"| Lớp thực tế (`true_label`) | Tổng mẫu (`n_groups`) | `{VERDICT_REAL}` | `{VERDICT_UNCERTAIN}` | `{VERDICT_AI}` |",
            "| :--- | ---: | ---: | ---: | ---: |",
            (
                f"| **Ảnh thật (`0`)** | `{ov['real_samples']}` (`{ov['unique_groups_real']}` gốc) | "
                f"`{cm['tn']}` (**{_fmt_with_ci(ov['tnr_real_overall'], _get_ci(ov, 'tnr_real_overall'), pct=True)}**) | "
                f"`{cm['uncertain_real']}` ({_fmt_with_ci(ov['abstention_real_rate'], _get_ci(ov, 'abstention_real_rate'), pct=True)}) | "
                f"`{cm['fp']}` (**FPR: {_fmt_with_ci(ov['fpr_real_overall'], _get_ci(ov, 'fpr_real_overall'), pct=True)}**) |"
            ),
            (
                f"| **Ảnh AI (`1`)** | `{ov['ai_samples']}` (`{ov['unique_groups_ai']}` gốc) | "
                f"`{cm['fn']}` (**FN: {_fmt_with_ci(ov['fnr_ai_overall'], _get_ci(ov, 'fnr_ai_overall'), pct=True)}**) | "
                f"`{cm['uncertain_ai']}` ({_fmt_with_ci(ov['abstention_ai_rate'], _get_ci(ov, 'abstention_ai_rate'), pct=True)}) | "
                f"`{cm['tp']}` (**Recall toàn lớp: {_fmt_with_ci(ov['overall_ai_recall'], _get_ci(ov, 'overall_ai_recall'), pct=True)}**) |"
            ),
            "",
            "## 2. Kết quả tách riêng theo từng điều kiện `degradation` (`original` là chuẩn gốc)",
            "",
            "| Điều kiện | Cụm gốc (`n_groups`) | ROC-AUC | AP | Recall AI toàn lớp `[95% CI]` | AI về nhánh chưa phát hiện (`FN%`) | AI chưa kết luận | FPR Real toàn lớp `[95% CI]` | Coverage | Decided Recall | Balanced Acc (toàn lớp / decided) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for deg_name, m in report["by_degradation"].items():
        fpr_cell = _fmt_with_ci(
            m["fpr_real_overall"], _get_ci(m, "fpr_real_overall"), pct=True
        )
        if m.get("exceeds_val_fpr_target_5pct"):
            fpr_cell += " *(>5%)*"
        lines.append(
            f"| `{deg_name}` | {m['unique_groups_total']} | {_fmt_num(m['roc_auc'])} | "
            f"{_fmt_num(m['average_precision'])} | "
            f"{_fmt_with_ci(m['overall_ai_recall'], _get_ci(m, 'overall_ai_recall'), pct=True)} | "
            f"{_fmt_num(m['fnr_ai_overall'], pct=True)} | "
            f"{_fmt_num(m['abstention_ai_rate'], pct=True)} | "
            f"{fpr_cell} | "
            f"{_fmt_num(m['coverage'], pct=True)} | "
            f"{_fmt_num(m['decided_recall'], pct=True)} | "
            f"{_fmt_num(m['balanced_accuracy_overall'], pct=True)} / {_fmt_num(m['balanced_accuracy_decided'], pct=True)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Kết quả tách riêng theo từng `generator` (ghép cặp `<AI generator> vs real`)",
            "",
            "> **Cảnh báo mất cân bằng lớp & phụ thuộc mẫu:** Mỗi lát cắt ghép toàn bộ cụm `real` (`600` ảnh gốc) với 1 `generator` (`300` ảnh gốc), nên **`Prevalence AI = 33.33%`** (tỷ lệ `2:1`). Ở tỷ lệ này, một bộ phân loại dự đoán hầu hết về nhánh chưa phát hiện vẫn đạt `Accuracy` thô ~`66.7%`; vì vậy **không dùng `Decided Accuracy` làm chỉ số chính**, mà phải đọc **`Recall AI toàn lớp`**, **`ROC-AUC`**, **`AP`** và **`Balanced Accuracy`**. Ngoài ra các dòng dùng chung tập `real` nên không độc lập với nhau.",
            "",
            "| AI Generator (vs Real) | Phạm vi | Cụm gốc (`Real+AI`) | Số mẫu (`Prev. AI`) | ROC-AUC | AP | Recall AI toàn lớp `[95% CI]` | AI về nhánh chưa phát hiện (`FN%`) | FPR Real toàn lớp | Coverage | Balanced Acc (toàn lớp / decided) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for key_label, m in report["by_generator_paired_with_real"].items():
        gen_part, scope_part = (
            key_label.split("__", 1) if "__" in key_label else (key_label, "all")
        )
        lines.append(
            f"| `{gen_part}` | `{scope_part}` | "
            f"{m['unique_groups_real']}+{m['unique_groups_ai']} | "
            f"{m['total_samples']} ({m['ai_prevalence']:.1%}) | "
            f"{_fmt_num(m['roc_auc'])} | {_fmt_num(m['average_precision'])} | "
            f"{_fmt_with_ci(m['overall_ai_recall'], _get_ci(m, 'overall_ai_recall'), pct=True)} | "
            f"{_fmt_num(m['fnr_ai_overall'], pct=True)} | "
            f"{_fmt_num(m['fpr_real_overall'], pct=True)} | "
            f"{_fmt_num(m['coverage'], pct=True)} | "
            f"{_fmt_num(m['balanced_accuracy_overall'], pct=True)} / {_fmt_num(m['balanced_accuracy_decided'], pct=True)} |"
        )

    if report.get("calibration_on_val") is not None:
        cal = report["calibration_on_val"]
        lines.extend(
            [
                "",
                "## 4. Kiểm tra Calibration trên tập `val`",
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
        "unique_groups_total",
        "unique_groups_real",
        "unique_groups_ai",
        "total_samples",
        "real_samples",
        "ai_samples",
        "ai_prevalence",
        "roc_auc",
        "average_precision",
        "overall_ai_recall",
        "overall_ai_recall_ci95_low",
        "overall_ai_recall_ci95_high",
        "fnr_ai_overall",
        "abstention_ai_rate",
        "fpr_real_overall",
        "fpr_real_overall_ci95_low",
        "fpr_real_overall_ci95_high",
        "tnr_real_overall",
        "abstention_real_rate",
        "exceeds_val_fpr_target_5pct",
        "coverage",
        "coverage_ci95_low",
        "coverage_ci95_high",
        "abstention_rate",
        "balanced_accuracy_overall",
        "balanced_accuracy_decided",
        "decided_recall",
        "decided_precision",
        "decided_f1",
        "decided_accuracy",
        "fpr_real_decided",
        "tn",
        "uncertain_real",
        "fp",
        "fn",
        "uncertain_ai",
        "tp",
        "latency_devices",
        "latency_mean_ms",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_mixed_hardware_suspected",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for k, m in mapping.items():
            lat = m["latency_ms"]
            cm = m["confusion_matrix_decided"]
            rec_ci = _get_ci(m, "overall_ai_recall") or [None, None]
            fpr_ci = _get_ci(m, "fpr_real_overall") or [None, None]
            cov_ci = _get_ci(m, "coverage") or [None, None]
            dev_keys = "+".join(sorted(lat.get("by_device", {}).keys()))
            writer.writerow(
                {
                    key_header: k,
                    "unique_groups_total": m["unique_groups_total"],
                    "unique_groups_real": m["unique_groups_real"],
                    "unique_groups_ai": m["unique_groups_ai"],
                    "total_samples": m["total_samples"],
                    "real_samples": m["real_samples"],
                    "ai_samples": m["ai_samples"],
                    "ai_prevalence": m["ai_prevalence"],
                    "roc_auc": m["roc_auc"],
                    "average_precision": m["average_precision"],
                    "overall_ai_recall": m["overall_ai_recall"],
                    "overall_ai_recall_ci95_low": rec_ci[0],
                    "overall_ai_recall_ci95_high": rec_ci[1],
                    "fnr_ai_overall": m["fnr_ai_overall"],
                    "abstention_ai_rate": m["abstention_ai_rate"],
                    "fpr_real_overall": m["fpr_real_overall"],
                    "fpr_real_overall_ci95_low": fpr_ci[0],
                    "fpr_real_overall_ci95_high": fpr_ci[1],
                    "tnr_real_overall": m["tnr_real_overall"],
                    "abstention_real_rate": m["abstention_real_rate"],
                    "exceeds_val_fpr_target_5pct": m["exceeds_val_fpr_target_5pct"],
                    "coverage": m["coverage"],
                    "coverage_ci95_low": cov_ci[0],
                    "coverage_ci95_high": cov_ci[1],
                    "abstention_rate": m["abstention_rate"],
                    "balanced_accuracy_overall": m["balanced_accuracy_overall"],
                    "balanced_accuracy_decided": m["balanced_accuracy_decided"],
                    "decided_recall": m["decided_recall"],
                    "decided_precision": m["decided_precision"],
                    "decided_f1": m["decided_f1"],
                    "decided_accuracy": m["decided_accuracy"],
                    "fpr_real_decided": m["fpr_real_decided"],
                    "tn": cm["tn"],
                    "uncertain_real": cm["uncertain_real"],
                    "fp": cm["fp"],
                    "fn": cm["fn"],
                    "uncertain_ai": cm["uncertain_ai"],
                    "tp": cm["tp"],
                    "latency_devices": dev_keys,
                    "latency_mean_ms": lat["mean"],
                    "latency_p50_ms": lat["p50"],
                    "latency_p95_ms": lat["p95"],
                    "latency_mixed_hardware_suspected": lat["mixed_hardware_suspected"],
                }
            )


def evaluate_model_predictions(
    manifest_rows: Sequence[Mapping[str, Any]],
    pred_rows: Sequence[Mapping[str, Any]],
    thresholds: Mapping[str, tuple[float, float]],
    split: str = "test",
    check_calibration_on_val: bool = False,
    output_dir: Path | None = None,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Đánh giá đầy đủ một mô hình trên `split` chỉ định và xuất các bảng báo cáo."""
    model_name, rows = join_manifest_and_predictions(manifest_rows, pred_rows, split=split)
    if model_name not in thresholds:
        raise KeyError(
            f"Không tìm thấy ngưỡng của mô hình '{model_name}' trong configs/thresholds.json."
        )
    low_t, high_t = thresholds[model_name]

    overall = compute_binary_metrics_with_abstention(
        rows,
        model_name,
        thresholds,
        compute_ci=True,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )

    # 1. Tách riêng theo từng mức degradation (thứ tự chuẩn từ gốc đến nén mạnh / resize / crop)
    preferred_deg_order = [
        "original",
        "jpeg_90",
        "jpeg_75",
        "jpeg_50",
        "resize_50pct",
        "crop_center_70pct",
        "screen_dpr125_crop",
    ]
    all_degs = {str(r["degradation"]).strip() for r in rows}
    ordered_degs = [d for d in preferred_deg_order if d in all_degs] + sorted(
        all_degs - set(preferred_deg_order)
    )

    by_degradation: dict[str, dict[str, Any]] = {}
    for deg in ordered_degs:
        deg_slice = [r for r in rows if str(r["degradation"]).strip() == deg]
        by_degradation[deg] = compute_binary_metrics_with_abstention(
            deg_slice,
            model_name,
            thresholds,
            compute_ci=True,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed,
        )

    # 2. Tách riêng theo từng AI generator (ghép với tập real cùng split để tính đủ ROC-AUC/AP/Balanced Acc)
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
                    real_orig + gen_orig,
                    model_name,
                    thresholds,
                    compute_ci=True,
                    n_bootstrap=n_bootstrap,
                    bootstrap_seed=bootstrap_seed,
                )
            )
        by_generator_paired[f"{gen}__all_degradations"] = (
            compute_binary_metrics_with_abstention(
                real_all + gen_all,
                model_name,
                thresholds,
                compute_ci=True,
                n_bootstrap=n_bootstrap,
                bootstrap_seed=bootstrap_seed,
            )
        )

    # 3. Thống kê riêng từng nguồn đơn lẻ (real / từng generator)
    by_single_source: dict[str, dict[str, Any]] = {}
    for src_name in [REAL_GENERATOR_NAME] + ai_generators:
        src_rows = [r for r in rows if str(r["generator"]).strip() == src_name]
        if src_rows:
            by_single_source[src_name] = compute_binary_metrics_with_abstention(
                src_rows,
                model_name,
                thresholds,
                compute_ci=True,
                n_bootstrap=n_bootstrap,
                bootstrap_seed=bootstrap_seed,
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
        "methodology_notes": {
            "independence_unit": "group_id",
            "confidence_interval_method": f"cluster_bootstrap_by_group_id (B={n_bootstrap}, seed={bootstrap_seed})",
            "val_fpr_selection_target": VAL_FPR_TARGET,
            "val_fpr_target_is_not_test_guarantee": True,
            "pooled_overall_is_synthetic_condition_mix": True,
            "generator_paired_shares_real_baseline": True,
        },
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
            "Tính đầy đủ ma trận 2×3, Recall AI toàn lớp, Coverage, Balanced Accuracy và "
            "95% CI theo cụm group_id với ngưỡng đã khóa trong configs/thresholds.json."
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
        choices=("test", "val", "dev"),
        default="test",
        help="Tập dữ liệu cần đánh giá (mặc định: test — chỉ chạy với ngưỡng đã khóa từ val).",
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
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Số lần lấy mẫu lại cụm group_id để ước lượng 95%% CI (mặc định: 1000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=42,
        help="Random seed cố định cho cluster bootstrap (mặc định: 42).",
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
            n_bootstrap=args.n_bootstrap,
            bootstrap_seed=args.bootstrap_seed,
        )
        print("\n" + _build_markdown_report(report))
        if args.output_dir is not None:
            print(f"[OK] Đã lưu trọn bộ báo cáo của `{report['model']}` vào: {args.output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
