"""Thí nghiệm đối chứng có kiểm soát: `UFD` gốc (ProGAN) vs `CLIP:ViT-L/14 + Linear Probe` đa nguồn.

Bám sát hướng dẫn khoa học trong phản hồi ngày 21/12 của Thầy Bách (`ScamCure-followup.md`):
- Đây là **thí nghiệm đánh giá đối chứng**, KHÔNG phải cam kết nhận diện được mọi generator mới.
- **Kỷ luật 3 tập nghiêm ngặt chống rò rỉ dữ liệu (`group_id`):**
  1. `split == "dev"`: Chỉ dùng để huấn luyện đầu phân loại tuyến tính (`LogisticRegression`) trên
     đặc trưng `CLIP:ViT-L/14` đóng băng (`768` chiều) và chọn hệ số điều chuẩn `C` bằng `GroupKFold`
     theo `group_id`.
  2. `split == "val"`: Chỉ dùng để chọn cặp ngưỡng `(low, high)` cho `CLIP_LP` (mục tiêu `FPR <= 5%`
     trên `val`), trong khi `UFD` gốc giữ nguyên ngưỡng đã khóa trong `configs/thresholds.json`
     (tuyệt đối không hạ threshold theo ảnh `test`).
  3. `split == "test"` (bao gồm cả generator giữ riêng để đo tổng quát hóa và các biến thể
     `crop_center_70pct`, `screen_dpr125_crop`): Chỉ chạy đánh giá 1 lần cuối cùng, báo cáo đầy đủ
     **Ma trận 2×3**, **`Recall AI toàn lớp`**, `FPR`, `Coverage`, `Balanced Accuracy`, kết quả tách
     theo từng `generator` và từng phép biến đổi kèm **`95% CI` cluster bootstrap theo `group_id`**.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

try:
    from contracts import DEFAULT_THRESHOLDS_PATH, load_thresholds
    from data_pipeline.manifest_utils import load_manifest, validate_manifest
    from evaluation.metrics import evaluate_model_predictions
    from evaluation.threshold_tuning import find_optimal_thresholds
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import DEFAULT_THRESHOLDS_PATH, load_thresholds
    from data_pipeline.manifest_utils import load_manifest, validate_manifest
    from evaluation.metrics import evaluate_model_predictions
    from evaluation.threshold_tuning import find_optimal_thresholds

PROBE_MODEL_NAME = "CLIP_LP_DEV"


def extract_clip_features_and_ufd_scores(
    manifest_rows: Sequence[Mapping[str, Any]],
    dataset_root: Path,
    batch_size: int = 64,
    device: str = "auto",
    ufd_weights: Path | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], str]:
    """Trích xuất vector đặc trưng `CLIP:ViT-L/14` (768 chiều) và điểm `UFD` gốc trong 1 lượt quét."""
    import torch
    from detectors.ufd_detector import UFDDetector

    ufd = UFDDetector(weights_path=ufd_weights, device=device, auto_download=True)
    dev_label = str(ufd.device)
    if dev_label.startswith("cuda") and torch.cuda.is_available():
        dev_label = f"cuda:{torch.cuda.get_device_name(0).replace(',', ' ').strip()}"

    all_feats: list[np.ndarray] = []
    ufd_pred_rows: list[dict[str, Any]] = []

    for start in range(0, len(manifest_rows), batch_size):
        chunk = manifest_rows[start : start + batch_size]
        imgs: list[Image.Image] = []
        for r in chunk:
            with Image.open(dataset_root / str(r["filepath"])) as im:
                imgs.append(im.convert("RGB"))

        ufd._sync_device()
        t0 = time.perf_counter()
        with torch.inference_mode():
            batch_tensor = torch.stack([ufd._preprocess_single(im) for im in imgs], dim=0).to(
                ufd.device
            )
            feats = ufd._clip_model.encode_image(batch_tensor).float()
            logits = ufd._fc(feats).squeeze(-1)
            scores = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            feats_np = feats.detach().cpu().numpy()
        ufd._sync_device()
        per_img_ms = ((time.perf_counter() - t0) * 1000.0) / len(chunk)

        all_feats.append(feats_np)
        for r, sc in zip(chunk, scores):
            ufd_pred_rows.append(
                {
                    "image_id": str(r["image_id"]).strip(),
                    "model": "UFD",
                    "score": round(float(sc), 6),
                    "latency_ms": round(per_img_ms, 2),
                    "device": dev_label,
                    "batch_size": len(chunk),
                }
            )

    features = np.vstack(all_feats)
    return features, ufd_pred_rows, dev_label


def fit_linear_probe_on_dev_only(
    manifest_rows: Sequence[Mapping[str, Any]],
    features: np.ndarray,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    train_originals_only: bool = False,
    seed: int = 42,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Huấn luyện `LogisticRegression` CHỈ TRÊN `split == 'dev'` với GroupKFold theo `group_id`."""
    dev_indices = [
        i
        for i, r in enumerate(manifest_rows)
        if str(r["split"]).strip() == "dev"
        and ((not train_originals_only) or str(r["degradation"]).strip() == "original")
    ]
    if not dev_indices:
        raise ValueError(
            "Manifest không có bản ghi `split == 'dev'` nào để huấn luyện Linear Probe. "
            "Tuyệt đối không huấn luyện trên val hoặc test."
        )

    x_dev = features[dev_indices]
    y_dev = np.asarray([int(manifest_rows[i]["true_label"]) for i in dev_indices], dtype=np.int32)
    g_dev = np.asarray([str(manifest_rows[i]["group_id"]) for i in dev_indices])

    if len(set(y_dev.tolist())) < 2:
        raise ValueError("Tập dev cần có cả ảnh thật (0) và ảnh AI (1) để huấn luyện Linear Probe.")

    unique_groups = np.unique(g_dev)
    best_c = 1.0
    cv_scores_by_c: dict[str, float] = {}

    if len(unique_groups) >= 6 and len(c_grid) > 1:
        n_splits = min(5, len(unique_groups) // 2)
        gkf = GroupKFold(n_splits=max(2, n_splits))
        best_auc = -1.0
        for c_val in c_grid:
            fold_aucs: list[float] = []
            for tr_idx, va_idx in gkf.split(x_dev, y_dev, groups=g_dev):
                if len(set(y_dev[tr_idx].tolist())) < 2 or len(set(y_dev[va_idx].tolist())) < 2:
                    continue
                clf = LogisticRegression(
                    C=float(c_val),
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=seed,
                )
                clf.fit(x_dev[tr_idx], y_dev[tr_idx])
                probs = clf.predict_proba(x_dev[va_idx])[:, 1]
                fold_aucs.append(float(roc_auc_score(y_dev[va_idx], probs)))
            if fold_aucs:
                mean_auc = float(np.mean(fold_aucs))
                cv_scores_by_c[str(c_val)] = round(mean_auc, 4)
                if mean_auc > best_auc:
                    best_auc = mean_auc
                    best_c = float(c_val)

    final_clf = LogisticRegression(
        C=best_c,
        class_weight="balanced",
        max_iter=1000,
        random_state=seed,
    )
    final_clf.fit(x_dev, y_dev)

    meta = {
        "split_used_for_training": "dev_only",
        "train_originals_only": train_originals_only,
        "dev_rows": int(len(dev_indices)),
        "dev_unique_groups": int(len(unique_groups)),
        "dev_real_rows": int((y_dev == 0).sum()),
        "dev_ai_rows": int((y_dev == 1).sum()),
        "selected_C": best_c,
        "group_kfold_cv_roc_auc": cv_scores_by_c,
    }
    return final_clf, meta


def _build_head_to_head_markdown(
    ufd_rep: Mapping[str, Any],
    lp_rep: Mapping[str, Any],
    train_meta: Mapping[str, Any],
    val_tuning_meta: Mapping[str, Any],
) -> str:
    u_ov = ufd_rep["overall"]
    l_ov = lp_rep["overall"]
    u_cm = u_ov["confusion_matrix_decided"]
    l_cm = l_ov["confusion_matrix_decided"]

    lines = [
        "# Báo Cáo Thí Nghiệm Đối Chứng Trên Nguồn Mới: `UFD` Gốc vs `CLIP:ViT-L/14 + Linear Probe (dev)`",
        "",
        "> **Lưu ý học thuật (theo hướng dẫn của Thầy Bách):** Đây là thí nghiệm đánh giá có kiểm soát (`train trên dev` → `chọn ngưỡng trên val` → `đánh giá 1 lần trên test`), **không phải cam kết mô hình sẽ nhận diện được mọi generator tương lai**. `FPR` thấp không bù được `Recall AI toàn lớp` thấp; cần đọc đồng thời cả kết quả trên generator đã thấy trong `dev` lẫn generator giữ riêng ở `test` (nếu có) và riêng các biến thể `crop/screenshot`.",
        "",
        f"- **Huấn luyện Linear Probe (`dev_only`):** `{train_meta['dev_unique_groups']}` cụm gốc (`{train_meta['dev_rows']}` bản ghi), `C = {train_meta['selected_C']}`, GroupKFold CV ROC-AUC = `{train_meta['group_kfold_cv_roc_auc']}`",
        f"- **Ngưỡng `UFD` gốc (giữ khóa từ `configs/thresholds.json`, KHÔNG chỉnh theo bộ mới):** `[{ufd_rep['thresholds']['low']:.6f}, {ufd_rep['thresholds']['high']:.6f}]`",
        f"- **Ngưỡng `{PROBE_MODEL_NAME}` (chọn chỉ trên `val` bộ mới, mục tiêu `FPR <= 5%`):** `[{lp_rep['thresholds']['low']:.6f}, {lp_rep['thresholds']['high']:.6f}]` *(trên `val`: FPR = `{val_tuning_meta['fpr_real_overall']:.2%}`, Recall AI toàn lớp = `{val_tuning_meta['overall_ai_recall']:.2%}`)*",
        "",
        "## 1. Đối Chiếu Tổng Thể Trên `split == 'test'` (Ma Trận 2×3)",
        "",
        f"| Chỉ số trên `test` (`{u_ov['unique_groups_total']}` cụm gốc / `{u_ov['total_samples']}` bản ghi) | `UFD` Gốc (ProGAN) | `{PROBE_MODEL_NAME}` (Linear Probe đa nguồn) |",
        "| :--- | ---: | ---: |",
        f"| **ROC-AUC** | `{u_ov['roc_auc']:.4f}` | `{l_ov['roc_auc']:.4f}` |",
        f"| **Average Precision (AP)** | `{u_ov['average_precision']:.4f}` | `{l_ov['average_precision']:.4f}` |",
        f"| **Recall AI toàn lớp (`TP / N_AI`)** | **`{u_cm['tp']}/{u_ov['ai_samples']}` (`{u_ov['overall_ai_recall']:.2%}`)** | **`{l_cm['tp']}/{l_ov['ai_samples']}` (`{l_ov['overall_ai_recall']:.2%}`)** |",
        f"| **AI về nhánh chưa phát hiện (`FN / N_AI`)** | `{u_cm['fn']}/{u_ov['ai_samples']}` (`{u_ov['fnr_ai_overall']:.2%}`) | `{l_cm['fn']}/{l_ov['ai_samples']}` (`{l_ov['fnr_ai_overall']:.2%}`) |",
        f"| **AI chưa kết luận (`Uncertain_AI / N_AI`)** | `{u_cm['uncertain_ai']}/{u_ov['ai_samples']}` (`{u_ov['abstention_ai_rate']:.2%}`) | `{l_cm['uncertain_ai']}/{l_ov['ai_samples']}` (`{l_ov['abstention_ai_rate']:.2%}`) |",
        f"| **FPR trên toàn bộ ảnh thật (`FP / N_Real`)** | `{u_cm['fp']}/{u_ov['real_samples']}` (`{u_ov['fpr_real_overall']:.2%}`) | `{l_cm['fp']}/{l_ov['real_samples']}` (`{l_ov['fpr_real_overall']:.2%}`) |",
        f"| **Coverage (Độ phủ có kết luận)** | `{u_ov['coverage']:.2%}` | `{l_ov['coverage']:.2%}` |",
        f"| **Balanced Accuracy (toàn lớp)** | `{u_ov['balanced_accuracy_overall']:.2%}` | `{l_ov['balanced_accuracy_overall']:.2%}` |",
        "",
        "## 2. Đối Chiếu Theo Từng Điều Kiện Biến Đổi (Bao Gồm Đường Đi `Crop / Screenshot`)",
        "",
        f"| Điều kiện | `UFD` ROC-AUC | `UFD` Recall AI toàn lớp | `UFD` FPR Real | `{PROBE_MODEL_NAME}` ROC-AUC | `{PROBE_MODEL_NAME}` Recall AI toàn lớp | `{PROBE_MODEL_NAME}` FPR Real |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for deg in ufd_rep["by_degradation"]:
        um = ufd_rep["by_degradation"][deg]
        lm = lp_rep["by_degradation"][deg]
        lines.append(
            f"| `{deg}` | `{um['roc_auc']:.4f}` | `{um['overall_ai_recall']:.2%}` | `{um['fpr_real_overall']:.2%}` | "
            f"`{lm['roc_auc']:.4f}` | `{lm['overall_ai_recall']:.2%}` | `{lm['fpr_real_overall']:.2%}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Đối Chiếu Theo Từng `generator` (`<AI generator> vs real`)",
            "",
            f"| Generator & Phạm vi | Cụm gốc (`Real+AI`) | `UFD` ROC-AUC | `UFD` Recall AI toàn lớp | `{PROBE_MODEL_NAME}` ROC-AUC | `{PROBE_MODEL_NAME}` Recall AI toàn lớp |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k in ufd_rep["by_generator_paired_with_real"]:
        um = ufd_rep["by_generator_paired_with_real"][k]
        lm = lp_rep["by_generator_paired_with_real"][k]
        lines.append(
            f"| `{k}` | `{um['unique_groups_real']}+{um['unique_groups_ai']}` | "
            f"`{um['roc_auc']:.4f}` | `{um['overall_ai_recall']:.2%}` | "
            f"`{lm['roc_auc']:.4f}` | `{lm['overall_ai_recall']:.2%}` |"
        )

    return "\n".join(lines) + "\n"


def _write_preds_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["image_id", "model", "score", "latency_ms", "device", "batch_size"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in cols})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Chạy thí nghiệm đối chứng không rò rỉ trên bộ nguồn mới: UFD gốc vs CLIP:ViT-L/14 + Linear Probe "
            "(train trên dev -> chọn ngưỡng trên val -> đánh giá 1 lần trên test)."
        )
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        required=True,
        help="Đường dẫn tới modern_manifest_v1.csv (có đủ split dev, val, test).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Thư mục gốc chứa ảnh của bộ nguồn mới.",
    )
    parser.add_argument(
        "--thresholds-path",
        type=Path,
        default=DEFAULT_THRESHOLDS_PATH,
        help="Ngưỡng đã khóa của UFD gốc (mặc định: configs/thresholds.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục lưu dự đoán, ngưỡng chọn trên val và báo cáo đối chứng test.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size khi trích xuất đặc trưng CLIP (mặc định: 64).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị chạy CLIP: auto, cuda, hoặc cpu (mặc định: auto).",
    )
    parser.add_argument(
        "--train-originals-only",
        action="store_true",
        help="Chỉ dùng ảnh original của tập dev để fit Linear Probe (mặc định dùng mọi biến thể trong dev).",
    )
    parser.add_argument(
        "--max-fpr-val",
        type=float,
        default=0.05,
        help="Mục tiêu trần FPR trên tập val khi chọn ngưỡng cho CLIP_LP_DEV (mặc định: 0.05).",
    )
    args = parser.parse_args(argv)

    manifest_rows = load_manifest(args.manifest_csv)
    errors = validate_manifest(
        manifest_rows,
        dataset_root=args.dataset_root,
        enforce_disjoint_generators=False,
    )
    if errors:
        raise RuntimeError(f"Manifest không hợp lệ: {errors[:5]}")

    for req_sp in ("dev", "val", "test"):
        if not any(str(r["split"]).strip() == req_sp for r in manifest_rows):
            raise ValueError(f"Manifest cần có đủ cả 3 split 'dev', 'val', 'test'; đang thiếu '{req_sp}'.")

    print("[1/4] Đang trích xuất đặc trưng CLIP:ViT-L/14 đóng băng & điểm UFD gốc...")
    features, ufd_preds, dev_label = extract_clip_features_and_ufd_scores(
        manifest_rows=manifest_rows,
        dataset_root=args.dataset_root,
        batch_size=args.batch_size,
        device=args.device,
    )

    print("[2/4] Đang huấn luyện Linear Probe CHỈ TRÊN `split == 'dev'`...")
    clf, train_meta = fit_linear_probe_on_dev_only(
        manifest_rows=manifest_rows,
        features=features,
        train_originals_only=args.train_originals_only,
    )

    lp_probs = clf.predict_proba(features)[:, 1]
    lp_preds = [
        {
            "image_id": str(r["image_id"]).strip(),
            "model": PROBE_MODEL_NAME,
            "score": round(float(sc), 6),
            "latency_ms": ufd_preds[idx]["latency_ms"],
            "device": dev_label,
            "batch_size": ufd_preds[idx]["batch_size"],
        }
        for idx, (r, sc) in enumerate(zip(manifest_rows, lp_probs))
    ]

    print("[3/4] Đang chọn ngưỡng `(low, high)` cho Linear Probe CHỈ TRÊN `split == 'val'`...")
    val_mask = [
        idx
        for idx, r in enumerate(manifest_rows)
        if str(r["split"]).strip() == "val" and str(r["degradation"]).strip() == "original"
    ]
    if not val_mask:
        val_mask = [idx for idx, r in enumerate(manifest_rows) if str(r["split"]).strip() == "val"]
    y_val = np.asarray([int(manifest_rows[i]["true_label"]) for i in val_mask], dtype=np.int32)
    s_val = lp_probs[val_mask]
    best_val, val_notes = find_optimal_thresholds(
        y_true=y_val,
        scores=s_val,
        mode="fpr_constrained",
        max_fpr=args.max_fpr_val,
    )

    base_thresholds = load_thresholds(args.thresholds_path)
    combined_thresholds = {
        **base_thresholds,
        PROBE_MODEL_NAME: (float(best_val["low"]), float(best_val["high"])),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_preds_csv(args.output_dir / "preds_modern_ufd.csv", ufd_preds)
    _write_preds_csv(args.output_dir / "preds_modern_clip_lp.csv", lp_preds)

    print("[4/4] Đang đánh giá đối chứng 1 lần trên `split == 'test'`...")
    ufd_rep = evaluate_model_predictions(
        manifest_rows=manifest_rows,
        pred_rows=ufd_preds,
        thresholds=combined_thresholds,
        split="test",
        output_dir=args.output_dir,
    )
    lp_rep = evaluate_model_predictions(
        manifest_rows=manifest_rows,
        pred_rows=lp_preds,
        thresholds=combined_thresholds,
        split="test",
        output_dir=args.output_dir,
    )

    summary_md = _build_head_to_head_markdown(ufd_rep, lp_rep, train_meta, best_val)
    md_out = args.output_dir / "linear_probe_vs_ufd_modern_test.md"
    json_out = args.output_dir / "linear_probe_vs_ufd_modern_test.json"
    md_out.write_text(summary_md, encoding="utf-8")
    json_out.write_text(
        json.dumps(
            {
                "train_dev_metadata": train_meta,
                "val_threshold_selection": {"metrics": best_val, "notes": val_notes},
                "ufd_baseline_test": ufd_rep,
                "clip_linear_probe_test": lp_rep,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n" + summary_md)
    print(f"[OK] Đã lưu trọn bộ báo cáo thí nghiệm đối chứng nguồn mới tại: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
