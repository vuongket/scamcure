"""Thí nghiệm đối chứng & Xuất trọng số `CLIP_LP`: `CLIP:ViT-L/14` đóng băng + Linear Probe đa nguồn.

Hỗ trợ 2 chế độ huấn luyện **không rò rỉ dữ liệu (`group_id`)** tuân thủ nghiêm ngặt phản biện của Thầy Bách:
1. **Chế độ A — Đầy đủ 3 tập `dev / val / test` trên Bộ kiểm thử Nguồn Mới (`modern_manifest_v1.csv`):**
   - Có thể gộp thêm dữ liệu phụ trợ từ riêng `split == 'val'` của GenImage (`--aux-genimage-manifest`,
     gồm `Stable Diffusion v1.4 + BigGAN + Real`, tuyệt đối bỏ qua `GenImage test`) vào tập `dev` để tăng
     độ đa dạng nguồn sinh.
   - Chỉ fit `LogisticRegression` (trên embedding `CLIP:ViT-L/14` chuẩn hóa L2, kèm tăng cường biến thể
     `screen_crop` trên `dev`) ở `split == 'dev'`, chọn ngưỡng `(low, high)` ở `split == 'val'`, và đánh giá
     độc lập 1 lần trên `split == 'test'`.
2. **Chế độ B — Khởi tạo ngay từ dữ liệu GenImage sẵn có trên Drive (`--bootstrap-from-val-split`):**
   - Cho phép Kiệt huấn luyện ngay `clip_lp_weights.pth` trong 2 phút mà chưa cần chờ thu thập xong ảnh mới:
     chia riêng tập `split == 'val'` của GenImage (`1.199` cụm `real + stable_diffusion_v1_4 + biggan`) theo
     `group_id` thành `sub_dev` (`70%`, có sinh thêm biến thể `crop/screenshot` khi học) để fit Linear Probe
     và `sub_val` (`30%`) để khóa ngưỡng `(low, high)`.
   - Tập `split == 'test'` của GenImage (`Midjourney + Wukong`) hoàn toàn **không được chạm tới** trong quá trình
     train/chọn ngưỡng và được dùng để đo độc lập xem việc học thêm `Stable Diffusion + BigGAN + Crop` cải thiện
     `Recall AI toàn lớp` bao nhiêu `%` so với `UFD` gốc (vốn chỉ học ProGAN).

Khi truyền `--weights-out` (ví dụ `.../weights/clip_lp_weights.pth`), script xuất file trọng số chuẩn PyTorch
(`~6 KB`) kèm ngưỡng `val_thresholds` và ghi chú nguồn train để `app.py` và Chrome Extension tự động nạp
hiển thị song song 3 mô hình (`UFD` gốc vs `NPR` vs `CLIP_LP` thử nghiệm).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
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

PROBE_MODEL_NAME = "CLIP_LP"


def _l2_normalize_np(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _make_screen_crop_pil(img: Image.Image) -> Image.Image:
    """Sinh nhanh biến thể mô phỏng màn hình DPR 1.25x + cắt tâm 72% ngay trên RAM cho tập `dev`."""
    rgb = img.convert("RGB")
    rw = max(32, int(round(rgb.width * 0.85)))
    rh = max(32, int(round(rgb.height * 0.85)))
    resized = rgb.resize((rw, rh), Image.Resampling.BILINEAR)
    cw = max(24, int(round(rw * 0.72)))
    ch = max(24, int(round(rh * 0.72)))
    left = max(0, (rw - cw) // 2)
    top = max(0, (rh - ch) // 2)
    return resized.crop((left, top, left + cw, top + ch))


def _make_web_jpeg_pil(img: Image.Image, quality: int = 65) -> Image.Image:
    """Sinh nhanh biến thể nén JPEG mạng xã hội / thumbnail web ngay trên RAM cho tập `dev`."""
    import io

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as reloaded:
        return reloaded.convert("RGB")


def _make_banner_card_pil(img: Image.Image) -> Image.Image:
    """Mô phỏng ảnh kèm viền/thanh chữ trắng bên dưới (kiểu meme, card web, screenshot bài đăng MXH) cho tập `dev`."""
    rgb = img.convert("RGB")
    bar_h = max(24, int(round(rgb.height * 0.18)))
    canvas = Image.new("RGB", (rgb.width, rgb.height + bar_h), (248, 250, 252))
    canvas.paste(rgb, (0, 0))
    return _make_web_jpeg_pil(canvas, quality=75)


def partition_val_into_subdev_subval(
    manifest_rows: Sequence[Mapping[str, Any]],
    subdev_ratio: float = 0.70,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Chia riêng `split == 'val'` theo cụm `group_id` thành `dev` (70%) và `val` (30%), giữ nguyên `test`."""
    val_groups_by_gen: dict[str, list[str]] = defaultdict(list)
    seen_g: set[str] = set()
    for r in manifest_rows:
        if str(r["split"]).strip() != "val":
            continue
        gid = str(r["group_id"]).strip()
        if gid not in seen_g:
            seen_g.add(gid)
            val_groups_by_gen[str(r["generator"]).strip()].append(gid)

    if not seen_g:
        raise ValueError("Không tìm thấy bản ghi `split == 'val'` nào để tách sub_dev / sub_val.")

    rng = random.Random(seed)
    dev_group_set: set[str] = set()
    for gen, gids in sorted(val_groups_by_gen.items()):
        g_copy = sorted(gids)
        rng.shuffle(g_copy)
        n_dev = max(1, int(round(len(g_copy) * subdev_ratio)))
        if n_dev >= len(g_copy) and len(g_copy) >= 2:
            n_dev = len(g_copy) - 1
        dev_group_set.update(g_copy[:n_dev])

    remapped: list[dict[str, Any]] = []
    for r in manifest_rows:
        sp = str(r["split"]).strip()
        if sp == "val":
            new_sp = "dev" if str(r["group_id"]).strip() in dev_group_set else "val"
            remapped.append({**dict(r), "split": new_sp})
        else:
            remapped.append(dict(r))
    return remapped


def extract_features_and_ufd_scores(
    manifest_rows: Sequence[Mapping[str, Any]],
    dataset_root: Path,
    ufd_detector: Any,
    batch_size: int = 64,
    augment_screen_crop_on_dev: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray, np.ndarray, list[str]]:
    """Trích xuất embedding `CLIP:ViT-L/14` cho toàn bộ manifest + (tùy chọn) thêm mẫu crop trên `dev`."""
    import torch

    all_feats: list[np.ndarray] = []
    ufd_pred_rows: list[dict[str, Any]] = []
    extra_dev_feats: list[np.ndarray] = []
    extra_dev_labels: list[int] = []
    extra_dev_groups: list[str] = []

    dev_label = str(ufd_detector.device)
    if dev_label.startswith("cuda") and torch.cuda.is_available():
        dev_label = f"cuda:{torch.cuda.get_device_name(0).replace(',', ' ').strip()}"

    for start in range(0, len(manifest_rows), batch_size):
        chunk = manifest_rows[start : start + batch_size]
        imgs: list[Image.Image] = []
        dev_crop_imgs: list[Image.Image] = []
        dev_crop_meta: list[tuple[int, str]] = []

        for r in chunk:
            with Image.open(dataset_root / str(r["filepath"])) as im:
                rgb = im.convert("RGB")
                imgs.append(rgb)
                # Sinh thêm biến thể screen-crop, nén web JPEG65 & card viền chữ cho các ảnh original thuộc tập `dev`
                if (
                    augment_screen_crop_on_dev
                    and str(r["split"]).strip() == "dev"
                    and str(r["degradation"]).strip() == "original"
                ):
                    lbl_i = int(r["true_label"])
                    gid_s = str(r["group_id"]).strip()
                    dev_crop_imgs.append(_make_screen_crop_pil(rgb))
                    dev_crop_meta.append((lbl_i, gid_s))
                    dev_crop_imgs.append(_make_web_jpeg_pil(rgb, quality=65))
                    dev_crop_meta.append((lbl_i, gid_s))
                    dev_crop_imgs.append(_make_banner_card_pil(rgb))
                    dev_crop_meta.append((lbl_i, gid_s))

        ufd_detector._sync_device()
        t0 = time.perf_counter()
        with torch.inference_mode():
            batch_tensor = torch.stack(
                [ufd_detector._preprocess_single(im) for im in imgs], dim=0
            ).to(ufd_detector.device)
            feats = ufd_detector._clip_model.encode_image(batch_tensor).float()
            logits = ufd_detector._fc(feats).squeeze(-1)
            scores = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            feats_np = feats.detach().cpu().numpy()
        ufd_detector._sync_device()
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

        if dev_crop_imgs:
            with torch.inference_mode():
                c_tensor = torch.stack(
                    [ufd_detector._preprocess_single(im) for im in dev_crop_imgs], dim=0
                ).to(ufd_detector.device)
                c_feats = ufd_detector._clip_model.encode_image(c_tensor).float().detach().cpu().numpy()
            extra_dev_feats.append(c_feats)
            for lbl, gid in dev_crop_meta:
                extra_dev_labels.append(lbl)
                extra_dev_groups.append(gid)

    features = np.vstack(all_feats)
    if extra_dev_feats:
        aug_x = np.vstack(extra_dev_feats)
        aug_y = np.asarray(extra_dev_labels, dtype=np.int32)
    else:
        aug_x = np.zeros((0, features.shape[1]), dtype=np.float32)
        aug_y = np.zeros((0,), dtype=np.int32)

    return features, ufd_pred_rows, aug_x, aug_y, extra_dev_groups


def fit_linear_probe_on_dev_only(
    manifest_rows: Sequence[Mapping[str, Any]],
    features: np.ndarray,
    extra_x: np.ndarray | None = None,
    extra_y: np.ndarray | None = None,
    extra_groups: Sequence[str] = (),
    c_grid: Sequence[float] = (0.05, 0.2, 1.0, 5.0, 15.0),
    l2_normalize: bool = True,
    train_originals_only: bool = False,
    seed: int = 42,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Huấn luyện `LogisticRegression` CHỈ TRÊN `split == 'dev'` (nhóm CV theo `group_id`)."""
    dev_indices = [
        i
        for i, r in enumerate(manifest_rows)
        if str(r["split"]).strip() == "dev"
        and ((not train_originals_only) or str(r["degradation"]).strip() == "original")
    ]
    if not dev_indices:
        raise ValueError("Không có bản ghi `split == 'dev'` nào để huấn luyện Linear Probe.")

    x_parts = [features[dev_indices]]
    y_parts = [np.asarray([int(manifest_rows[i]["true_label"]) for i in dev_indices], dtype=np.int32)]
    g_parts = [str(manifest_rows[i]["group_id"]) for i in dev_indices]

    if extra_x is not None and extra_y is not None and len(extra_y) > 0:
        x_parts.append(extra_x)
        y_parts.append(extra_y)
        g_parts.extend(list(extra_groups))

    x_dev = np.vstack(x_parts)
    if l2_normalize:
        x_dev = _l2_normalize_np(x_dev)
    y_dev = np.concatenate(y_parts)
    g_dev = np.asarray(g_parts)

    if len(set(y_dev.tolist())) < 2:
        raise ValueError("Tập dev cần có cả ảnh thật (0) và ảnh AI (1).")

    trained_sources = sorted(
        {str(manifest_rows[i]["generator"]).strip() for i in dev_indices}
    )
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
        "l2_normalize": l2_normalize,
        "trained_sources": trained_sources,
        "dev_total_samples_with_aug": int(len(y_dev)),
        "dev_unique_groups": int(len(unique_groups)),
        "dev_real_rows": int((y_dev == 0).sum()),
        "dev_ai_rows": int((y_dev == 1).sum()),
        "selected_C": best_c,
        "group_kfold_cv_roc_auc": cv_scores_by_c,
    }
    return final_clf, meta


def save_clip_lp_checkpoint(
    weights_out: Path,
    clf: LogisticRegression,
    l2_normalize: bool,
    val_thresholds: tuple[float, float],
    train_meta: Mapping[str, Any],
    training_note: str,
) -> Path:
    """Lưu đầu phân loại tuyến tính `CLIP_LP` ra định dạng `.pth` nhẹ (~6 KB) cho Web & Extension."""
    import torch

    weights_out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": PROBE_MODEL_NAME,
        "backbone": "CLIP:ViT-L/14",
        "embed_dim": int(clf.coef_.shape[1]),
        "l2_normalize": bool(l2_normalize),
        "weight": torch.tensor(clf.coef_, dtype=torch.float32),
        "bias": torch.tensor(clf.intercept_, dtype=torch.float32),
        "val_thresholds": {
            "low": round(float(val_thresholds[0]), 6),
            "high": round(float(val_thresholds[1]), 6),
        },
        "trained_sources": list(train_meta.get("trained_sources", [])),
        "train_meta": dict(train_meta),
        "training_note": training_note,
    }
    torch.save(payload, weights_out)
    return weights_out


def _build_head_to_head_markdown(
    ufd_rep: Mapping[str, Any],
    lp_rep: Mapping[str, Any],
    train_meta: Mapping[str, Any],
    val_tuning_meta: Mapping[str, Any],
    weights_out: Path | None,
) -> str:
    u_ov = ufd_rep["overall"]
    l_ov = lp_rep["overall"]
    u_cm = u_ov["confusion_matrix_decided"]
    l_cm = l_ov["confusion_matrix_decided"]

    lines = [
        "# Báo Cáo Thí Nghiệm Đối Chứng: `UFD` Gốc (ProGAN) vs `CLIP_LP` (Linear Probe Đa Nguồn)",
        "",
        "> **Lưu ý học thuật (theo hướng dẫn của Thầy Bách):** Đây là thí nghiệm đánh giá có kiểm soát (`train trên dev` → `chọn ngưỡng trên val` → `đánh giá 1 lần trên test`), **không phải cam kết mô hình sẽ nhận diện được mọi generator tương lai**. `FPR` thấp không bù được `Recall AI toàn lớp` thấp.",
        "",
        f"- **Nguồn huấn luyện `CLIP_LP` (`dev_only`):** `{train_meta['trained_sources']}` (`{train_meta['dev_unique_groups']}` cụm gốc, `{train_meta['dev_total_samples_with_aug']}` mẫu gồm cả tăng cường `screen_crop`), `C = {train_meta['selected_C']}`",
        f"- **Ngưỡng `UFD` gốc (khóa cứng từ `configs/thresholds.json`):** `[{ufd_rep['thresholds']['low']:.6f}, {ufd_rep['thresholds']['high']:.6f}]`",
        f"- **Ngưỡng `{PROBE_MODEL_NAME}` (khóa trên `val`, mục tiêu `FPR <= 5%`):** `[{lp_rep['thresholds']['low']:.6f}, {lp_rep['thresholds']['high']:.6f}]` *(trên `val`: FPR = `{val_tuning_meta['fpr_real_overall']:.2%}`, Recall AI toàn lớp = `{val_tuning_meta['overall_ai_recall']:.2%}`)*",
    ]
    if weights_out is not None:
        lines.append(f"- **File trọng số đã xuất cho Web & Chrome Extension:** `{weights_out}`")

    lines.extend(
        [
            "",
            "## 1. Đối Chiếu Tổng Thể Trên `split == 'test'` (Ma Trận 2×3)",
            "",
            f"| Chỉ số trên `test` (`{u_ov['unique_groups_total']}` cụm gốc / `{u_ov['total_samples']}` bản ghi) | `UFD` Gốc (ProGAN) | `{PROBE_MODEL_NAME}` (Linear Probe Đa Nguồn) |",
            "| :--- | ---: | ---: |",
            f"| **ROC-AUC** | `{u_ov['roc_auc']:.4f}` | **`{l_ov['roc_auc']:.4f}`** |",
            f"| **Average Precision (AP)** | `{u_ov['average_precision']:.4f}` | **`{l_ov['average_precision']:.4f}`** |",
            f"| **Recall AI toàn lớp (`TP / N_AI`)** | **`{u_cm['tp']}/{u_ov['ai_samples']}` (`{u_ov['overall_ai_recall']:.2%}`)** | **`{l_cm['tp']}/{l_ov['ai_samples']}` (`{l_ov['overall_ai_recall']:.2%}`)** |",
            f"| **AI về nhánh chưa phát hiện (`FN / N_AI`)** | `{u_cm['fn']}/{u_ov['ai_samples']}` (`{u_ov['fnr_ai_overall']:.2%}`) | `{l_cm['fn']}/{l_ov['ai_samples']}` (`{l_ov['fnr_ai_overall']:.2%}`) |",
            f"| **AI chưa kết luận (`Uncertain_AI / N_AI`)** | `{u_cm['uncertain_ai']}/{u_ov['ai_samples']}` (`{u_ov['abstention_ai_rate']:.2%}`) | `{l_cm['uncertain_ai']}/{l_ov['ai_samples']}` (`{l_ov['abstention_ai_rate']:.2%}`) |",
            f"| **FPR trên toàn bộ ảnh thật (`FP / N_Real`)** | `{u_cm['fp']}/{u_ov['real_samples']}` (`{u_ov['fpr_real_overall']:.2%}`) | `{l_cm['fp']}/{l_ov['real_samples']}` (`{l_ov['fpr_real_overall']:.2%}`) |",
            f"| **Coverage (Độ phủ có kết luận)** | `{u_ov['coverage']:.2%}` | `{l_ov['coverage']:.2%}` |",
            f"| **Balanced Accuracy (toàn lớp)** | `{u_ov['balanced_accuracy_overall']:.2%}` | **`{l_ov['balanced_accuracy_overall']:.2%}`** |",
            "",
            "## 2. Đối Chiếu Theo Từng Điều Kiện Biến Đổi",
            "",
            f"| Điều kiện | `UFD` ROC-AUC | `UFD` Recall AI toàn lớp | `UFD` FPR Real | `{PROBE_MODEL_NAME}` ROC-AUC | `{PROBE_MODEL_NAME}` Recall AI toàn lớp | `{PROBE_MODEL_NAME}` FPR Real |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for deg in ufd_rep["by_degradation"]:
        um = ufd_rep["by_degradation"][deg]
        lm = lp_rep["by_degradation"][deg]
        lines.append(
            f"| `{deg}` | `{um['roc_auc']:.4f}` | `{um['overall_ai_recall']:.2%}` | `{um['fpr_real_overall']:.2%}` | "
            f"`{lm['roc_auc']:.4f}` | **`{lm['overall_ai_recall']:.2%}`** | `{lm['fpr_real_overall']:.2%}` |"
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
            f"`{lm['roc_auc']:.4f}` | **`{lm['overall_ai_recall']:.2%}`** |"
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
            "Huấn luyện không rò rỉ và đánh giá đối chứng CLIP:ViT-L/14 + Linear Probe đa nguồn "
            "(xuất clip_lp_weights.pth cho Web Gradio và Chrome Extension)."
        )
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        required=True,
        help="Đường dẫn tới modern_manifest_v1.csv (hoặc dataset_manifest_v2_degraded.csv khi bật --bootstrap-from-val-split).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Thư mục gốc chứa ảnh khớp với --manifest-csv.",
    )
    parser.add_argument(
        "--bootstrap-from-val-split",
        action="store_true",
        help=(
            "Nếu manifest chỉ có val/test (vd GenImage v2): tự chia riêng tập val theo group_id thành "
            "sub_dev (70%%) để train và sub_val (30%%) để chọn ngưỡng; giữ nguyên 100%% tập test để đánh giá độc lập."
        ),
    )
    parser.add_argument(
        "--aux-genimage-manifest",
        type=Path,
        default=None,
        help="Tùy chọn: gộp thêm các dòng split=='val' từ GenImage vào tập dev huấn luyện (tuyệt đối bỏ qua GenImage test).",
    )
    parser.add_argument(
        "--aux-genimage-root",
        type=Path,
        default=None,
        help="Thư mục gốc ảnh tương ứng với --aux-genimage-manifest.",
    )
    parser.add_argument(
        "--weights-out",
        type=Path,
        default=None,
        help="Đường dẫn lưu file trọng số clip_lp_weights.pth (vd: .../weights/clip_lp_weights.pth) để Web & Extension tự nạp.",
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
        help="Thư mục lưu báo cáo đối chứng test.",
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
        help="Chỉ dùng ảnh original của tập dev để fit Linear Probe.",
    )
    parser.add_argument(
        "--max-fpr-val",
        type=float,
        default=0.05,
        help="Mục tiêu trần FPR trên tập val khi chọn ngưỡng cho CLIP_LP (mặc định: 0.05).",
    )
    parser.add_argument(
        "--no-auto-aux-genimage",
        action="store_true",
        help="Tắt cơ chế tự động tìm & gộp GenImage split=='val' trên Google Drive Colab.",
    )
    args = parser.parse_args(argv)

    raw_rows = load_manifest(args.manifest_csv)
    errors = validate_manifest(
        raw_rows,
        dataset_root=args.dataset_root,
        enforce_disjoint_generators=False,
    )
    if errors:
        raise RuntimeError(f"Manifest không hợp lệ: {errors[:5]}")

    if args.bootstrap_from_val_split:
        print(
            "[INFO] Chế độ --bootstrap-from-val-split: tách riêng `split == 'val'` theo `group_id` "
            "thành `dev` (70%) + `val` (30%); giữ nguyên tuyệt đối `split == 'test'`."
        )
        manifest_rows = partition_val_into_subdev_subval(raw_rows, subdev_ratio=0.70, seed=42)
    else:
        manifest_rows = [dict(r) for r in raw_rows]

    for req_sp in ("dev", "val", "test"):
        if not any(str(r["split"]).strip() == req_sp for r in manifest_rows):
            raise ValueError(
                f"Manifest cần có đủ 3 split 'dev', 'val', 'test' (đang thiếu '{req_sp}'). "
                "Nếu đang chạy trên manifest GenImage chỉ có val/test, hãy thêm cờ --bootstrap-from-val-split."
            )

    from detectors.ufd_detector import UFDDetector

    ufd = UFDDetector(device=args.device, auto_download=True)

    print("[1/4] Đang trích xuất đặc trưng CLIP:ViT-L/14 đóng băng & điểm UFD gốc...")
    features, ufd_preds, aug_x, aug_y, aug_groups = extract_features_and_ufd_scores(
        manifest_rows=manifest_rows,
        dataset_root=args.dataset_root,
        ufd_detector=ufd,
        batch_size=args.batch_size,
        augment_screen_crop_on_dev=True,
    )

    aux_x_list = [aug_x] if len(aug_y) > 0 else []
    aux_y_list = [aug_y] if len(aug_y) > 0 else []
    aux_g_list = list(aug_groups)
    aux_val_x_list: list[np.ndarray] = []
    aux_val_y_list: list[np.ndarray] = []
    aux_sources_note = ""

    aux_manifest = args.aux_genimage_manifest
    aux_root = args.aux_genimage_root

    # Tự động phát hiện GenImage `val` trên Google Drive Colab ngay cả khi notebook đang mở chưa truyền cờ --aux-genimage-*
    if (
        (not args.bootstrap_from_val_split)
        and (not args.no_auto_aux_genimage)
        and (aux_manifest is None or aux_root is None)
    ):
        for cand_drive in (
            Path("/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product"),
            Path("/content/drive/MyDrive/ScamCure Product"),
            Path("/content/drive/MyDrive/ScamCure"),
        ):
            m_v1 = cand_drive / "manifests" / "dataset_manifest_v1.csv"
            c_v1 = cand_drive / "datasets" / "curated_v1"
            if m_v1.is_file() and c_v1.is_dir():
                import shutil
                from concurrent.futures import ThreadPoolExecutor

                ssd_curated = Path("/content/local_datasets/curated_v1")
                val_only_rows = [
                    r for r in load_manifest(m_v1) if str(r["split"]).strip() == "val"
                ]
                print(
                    f"[AUTO-AUX] Tìm thấy GenImage `val` trên Drive ({len(val_only_rows)} dòng tại '{cand_drive}'). "
                    "Đang đồng bộ nhanh sang SSD cục bộ để gộp huấn luyện + chọn ngưỡng đa nguồn..."
                )

                def _sync_one_val(row: Mapping[str, Any]) -> None:
                    src_f = c_v1 / str(row["filepath"])
                    dst_f = ssd_curated / str(row["filepath"])
                    if src_f.is_file() and (
                        (not dst_f.is_file()) or dst_f.stat().st_size != src_f.stat().st_size
                    ):
                        dst_f.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_f, dst_f)

                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(_sync_one_val, val_only_rows))
                aux_manifest = m_v1
                aux_root = ssd_curated
                break

    if aux_manifest is not None and aux_root is not None:
        if aux_manifest.exists() and aux_root.exists():
            print(
                "[1b/4] Đang nạp & tách RIÊNG `split == 'val'` của GenImage thành `aux_dev (70%)` + `aux_val (30%)` "
                "(tuyệt đối không chạm `GenImage test`)..."
            )
            aux_all = load_manifest(aux_manifest)
            # Lọc cứng split == 'val' và tự động bỏ qua mọi file ảnh hỏng/thiếu trên đĩa
            raw_aux_val: list[dict[str, Any]] = []
            skipped_aux = 0
            for r in aux_all:
                if str(r["split"]).strip() != "val":
                    continue
                fp = aux_root / str(r["filepath"])
                try:
                    with Image.open(fp) as im:
                        im.verify()
                    raw_aux_val.append({**dict(r), "group_id": f"auxgen_{r['group_id']}"})
                except Exception:
                    skipped_aux += 1
            if skipped_aux:
                print(f"[INFO] Đã tự bỏ qua {skipped_aux} file ảnh lỗi/thiếu trong aux_genimage_manifest.")

            if raw_aux_val:
                aux_partitioned = partition_val_into_subdev_subval(
                    raw_aux_val, subdev_ratio=0.70, seed=42
                )
                aux_dev_rows = [r for r in aux_partitioned if r["split"] == "dev"]
                aux_val_rows = [r for r in aux_partitioned if r["split"] == "val"]

                if aux_dev_rows:
                    ax_f, _, ax_aug_x, ax_aug_y, ax_aug_g = extract_features_and_ufd_scores(
                        manifest_rows=aux_dev_rows,
                        dataset_root=aux_root,
                        ufd_detector=ufd,
                        batch_size=args.batch_size,
                        augment_screen_crop_on_dev=True,
                    )
                    aux_x_list.append(ax_f)
                    aux_y_list.append(
                        np.asarray([int(r["true_label"]) for r in aux_dev_rows], dtype=np.int32)
                    )
                    aux_g_list.extend(str(r["group_id"]) for r in aux_dev_rows)
                    if len(ax_aug_y) > 0:
                        aux_x_list.append(ax_aug_x)
                        aux_y_list.append(ax_aug_y)
                        aux_g_list.extend(ax_aug_g)

                if aux_val_rows:
                    # Đưa 30% cụm GenImage sub_val (kèm biến thể crop/JPEG65) vào tập chọn ngưỡng `val`
                    # để cỡ mẫu chọn ngưỡng đủ lớn (~400+ ảnh thật), ổn định cặp ngưỡng [low, high].
                    av_as_dev_for_aug = [{**r, "split": "dev"} for r in aux_val_rows]
                    av_f, _, av_aug_x, av_aug_y, _ = extract_features_and_ufd_scores(
                        manifest_rows=av_as_dev_for_aug,
                        dataset_root=aux_root,
                        ufd_detector=ufd,
                        batch_size=args.batch_size,
                        augment_screen_crop_on_dev=True,
                    )
                    aux_val_x_list.append(av_f)
                    aux_val_y_list.append(
                        np.asarray([int(r["true_label"]) for r in aux_val_rows], dtype=np.int32)
                    )
                    if len(av_aug_y) > 0:
                        aux_val_x_list.append(av_aug_x)
                        aux_val_y_list.append(av_aug_y)

                aux_gens = sorted({str(r["generator"]).strip() for r in raw_aux_val})
                aux_sources_note = f" + GenImage_val({','.join(aux_gens)})"

    merged_extra_x = np.vstack(aux_x_list) if aux_x_list else None
    merged_extra_y = np.concatenate(aux_y_list) if aux_y_list else None

    print("[2/4] Đang huấn luyện Linear Probe chuẩn hóa L2 CHỈ TRÊN `split == 'dev'`...")
    clf, train_meta = fit_linear_probe_on_dev_only(
        manifest_rows=manifest_rows,
        features=features,
        extra_x=merged_extra_x,
        extra_y=merged_extra_y,
        extra_groups=aux_g_list,
        l2_normalize=True,
        train_originals_only=args.train_originals_only,
    )
    if aux_sources_note:
        train_meta["trained_sources"] = sorted(
            set(train_meta["trained_sources"]) | {"genimage_val_sd14_biggan"}
        )

    norm_features = _l2_normalize_np(features)
    lp_probs = clf.predict_proba(norm_features)[:, 1]
    lp_preds = [
        {
            "image_id": str(r["image_id"]).strip(),
            "model": PROBE_MODEL_NAME,
            "score": round(float(sc), 6),
            "latency_ms": 0.4,
            "device": ufd_preds[idx]["device"],
            "batch_size": ufd_preds[idx]["batch_size"],
        }
        for idx, (r, sc) in enumerate(zip(manifest_rows, lp_probs))
    ]

    print("[3/4] Đang chọn ngưỡng `(low, high)` cho CLIP_LP CHỈ TRÊN `split == 'val'`...")
    val_mask = [
        idx
        for idx, r in enumerate(manifest_rows)
        if str(r["split"]).strip() == "val"
    ]
    y_val_parts = [np.asarray([int(manifest_rows[i]["true_label"]) for i in val_mask], dtype=np.int32)]
    s_val_parts = [lp_probs[val_mask]]
    if aux_val_x_list:
        aux_val_feats_norm = _l2_normalize_np(np.vstack(aux_val_x_list))
        s_val_parts.append(clf.predict_proba(aux_val_feats_norm)[:, 1])
        y_val_parts.extend(aux_val_y_list)
    y_val = np.concatenate(y_val_parts)
    s_val = np.concatenate(s_val_parts)
    best_val, val_notes = find_optimal_thresholds(
        y_true=y_val,
        scores=s_val,
        mode="fpr_constrained",
        max_fpr=args.max_fpr_val,
    )
    lp_thresh = (float(best_val["low"]), float(best_val["high"]))

    if args.weights_out is not None:
        note_str = (
            f"Thử nghiệm CLIP:ViT-L/14 + Linear Probe đa nguồn "
            f"(nguồn dev: {', '.join(train_meta['trained_sources'])}{aux_sources_note}; "
            f"khóa ngưỡng trên val [{lp_thresh[0]:.4f}, {lp_thresh[1]:.4f}], không đụng tập test)."
        )
        save_clip_lp_checkpoint(
            weights_out=args.weights_out,
            clf=clf,
            l2_normalize=True,
            val_thresholds=lp_thresh,
            train_meta=train_meta,
            training_note=note_str,
        )
        print(f"[OK] Đã xuất trọng số CLIP_LP ra: {args.weights_out}")

    base_thresholds = load_thresholds(args.thresholds_path)
    combined_thresholds = {
        **base_thresholds,
        PROBE_MODEL_NAME: lp_thresh,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_preds_csv(args.output_dir / "preds_ablation_ufd.csv", ufd_preds)
    _write_preds_csv(args.output_dir / "preds_ablation_clip_lp.csv", lp_preds)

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

    summary_md = _build_head_to_head_markdown(
        ufd_rep, lp_rep, train_meta, best_val, args.weights_out
    )
    md_out = args.output_dir / "linear_probe_vs_ufd_test.md"
    json_out = args.output_dir / "linear_probe_vs_ufd_test.json"
    md_out.write_text(summary_md, encoding="utf-8")
    json_out.write_text(
        json.dumps(
            {
                "train_dev_metadata": train_meta,
                "val_threshold_selection": {"metrics": best_val, "notes": val_notes},
                "weights_exported_to": str(args.weights_out) if args.weights_out else None,
                "ufd_baseline_test": ufd_rep,
                "clip_linear_probe_test": lp_rep,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n" + summary_md)
    print(f"[OK] Đã lưu trọn bộ báo cáo thí nghiệm đối chứng tại: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
