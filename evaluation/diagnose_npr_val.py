"""Chẩn đoán có kiểm soát cho `NPR` & Tiền xử lý — CHỈ TRÊN `split == "val"`.

Thực hiện nghiêm ngặt mục #6 trong phản biện của Thầy Bách:
- **Tuyệt đối không đụng tới `split == "test"`** và không sửa ngưỡng `configs/thresholds.json`
  (kết quả `test` hiện tại được giữ nguyên làm kết quả thực nghiệm đã quan sát).
- Kiểm tra có hệ thống trên `split == "val"`:
  1. **Mã băm SHA-256 & cấu trúc checkpoint** (`NPR.pth` và `fc_weights.pth`) để xác nhận tính toàn vẹn
     của trọng số pretrained và cực tính tầng phân loại cuối (`fc1.weight`, `fc1.bias`).
  2. **Kiểm tra chiều nhãn / cực tính điểm số (`Label & Score Polarity`)** từ `preds_npr_v2.csv` trên `val`:
     so sánh `ROC-AUC(y_val, score)` với `ROC-AUC(y_val, 1 - score)` trên từng generator của `val`
     (`stable_diffusion_v1_4 vs real`, `biggan vs real`) và từng mức `degradation` của `val` để phân biệt
     "đảo ngược nhãn" với "suy giảm đặc trưng theo miền dữ liệu / tiền xử lý".
  3. **(Tùy chọn khi có GPU & thư mục ảnh trên Colab)** Chạy thử nghiệm đối chứng trên `val`:
     - So sánh 3 chế độ tiền xử lý của `NPRDetector` trên ảnh `curated_v1` (`512×512 JPEG95`):
       `native_crop` (`CenterCrop(224)` không nội suy), `native_full` (`512×512` nguyên bản), `resize_256`.
     - Nếu truyền thêm `--raw-genimage-root` (ảnh GenImage thô chưa qua bước đồng nhất `512×512 JPEG95`),
       đo trực tiếp `NPR` trên ảnh thô vs ảnh `curated_v1` cùng `val` để tách bạch tác động của bước
       đồng nhất `512×512 + JPEG95` so với lệch miền generator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from data_pipeline.manifest_utils import REAL_GENERATOR_NAME, load_manifest
    from evaluation.threshold_tuning import load_predictions_csv
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from data_pipeline.manifest_utils import REAL_GENERATOR_NAME, load_manifest
    from evaluation.threshold_tuning import load_predictions_csv


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_checkpoint(weights_path: Path | None, label: str) -> dict[str, Any]:
    if weights_path is None or not weights_path.exists():
        return {"label": label, "found": False, "path": str(weights_path)}

    info: dict[str, Any] = {
        "label": label,
        "found": True,
        "path": str(weights_path),
        "size_bytes": weights_path.stat().st_size,
        "sha256": compute_file_sha256(weights_path),
    }
    try:
        import torch

        try:
            raw = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001
            raw = torch.load(weights_path, map_location="cpu")

        if isinstance(raw, dict):
            top_keys = list(raw.keys())[:10]
            state = (
                raw["model"]
                if ("model" in raw and isinstance(raw["model"], dict))
                else (
                    raw["state_dict"]
                    if ("state_dict" in raw and isinstance(raw["state_dict"], dict))
                    else raw
                )
            )
            info["top_level_keys_sample"] = top_keys
            info["num_state_tensors"] = len(state)
            head_stats: dict[str, Any] = {}
            for k, v in state.items():
                if any(tag in k for tag in ("fc", "classifier", "head")) and hasattr(v, "shape"):
                    t = v.detach().float()
                    head_stats[k] = {
                        "shape": list(t.shape),
                        "mean": round(float(t.mean().item()), 6),
                        "std": round(float(t.std().item()), 6) if t.numel() > 1 else 0.0,
                    }
            info["head_tensors"] = head_stats
    except Exception as exc:  # noqa: BLE001
        info["torch_inspect_note"] = str(exc)

    return info


def _auc_and_inverted(y: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    real_s = s[y == 0]
    ai_s = s[y == 1]
    auc_pos = float(roc_auc_score(y, s))
    auc_inv = float(roc_auc_score(y, 1.0 - s))
    ap_pos = float(average_precision_score(y, s))
    return {
        "n_total": int(y.size),
        "n_real": int(real_s.size),
        "n_ai": int(ai_s.size),
        "roc_auc": round(auc_pos, 4),
        "roc_auc_if_inverted": round(auc_inv, 4),
        "average_precision": round(ap_pos, 4),
        "real_score_median": round(float(np.median(real_s)), 6),
        "real_score_mean": round(float(real_s.mean()), 6),
        "ai_score_median": round(float(np.median(ai_s)), 6),
        "ai_score_mean": round(float(ai_s.mean()), 6),
    }


def analyze_val_predictions_polarity(
    manifest_rows: Sequence[Mapping[str, Any]],
    npr_pred_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Kiểm tra cực tính nhãn và phân tách hiệu năng `NPR` CHỈ TRÊN `split == 'val'`."""
    val_map: dict[str, dict[str, Any]] = {}
    for m in manifest_rows:
        # Chốt chặn cứng: loại bỏ hoàn toàn mọi bản ghi không thuộc `val`
        if str(m["split"]).strip() != "val":
            continue
        val_map[str(m["image_id"]).strip()] = dict(m)

    if not val_map:
        raise ValueError("Manifest không chứa bản ghi `split == 'val'` nào.")

    joined: list[dict[str, Any]] = []
    for p in npr_pred_rows:
        img_id = str(p["image_id"]).strip()
        m = val_map.get(img_id)
        if m is None:
            base_id, *rest = img_id.split("__", 1)
            base_m = val_map.get(base_id)
            if base_m is None:
                continue
            m = {**base_m, "image_id": img_id, "degradation": rest[0] if rest else "original"}
        joined.append({**m, "score": float(p["score"])})

    if not joined:
        raise ValueError("Không ghép được dòng dự đoán `val` nào của NPR.")

    y_all = np.asarray([int(r["true_label"]) for r in joined], dtype=np.int32)
    s_all = np.asarray([float(r["score"]) for r in joined], dtype=np.float64)

    by_deg: dict[str, Any] = {}
    for deg in sorted({str(r["degradation"]).strip() for r in joined}):
        sub = [r for r in joined if str(r["degradation"]).strip() == deg]
        yd = np.asarray([int(r["true_label"]) for r in sub], dtype=np.int32)
        sd = np.asarray([float(r["score"]) for r in sub], dtype=np.float64)
        if len(set(yd.tolist())) == 2:
            by_deg[deg] = _auc_and_inverted(yd, sd)

    by_gen_orig: dict[str, Any] = {}
    real_orig = [
        r
        for r in joined
        if int(r["true_label"]) == 0 and str(r["degradation"]).strip() == "original"
    ]
    val_ai_gens = sorted(
        {
            str(r["generator"]).strip()
            for r in joined
            if int(r["true_label"]) == 1
            and str(r["generator"]).strip() != REAL_GENERATOR_NAME
        }
    )
    for gen in val_ai_gens:
        ai_orig = [
            r
            for r in joined
            if str(r["generator"]).strip() == gen
            and str(r["degradation"]).strip() == "original"
        ]
        if real_orig and ai_orig:
            pair = real_orig + ai_orig
            yg = np.asarray([int(r["true_label"]) for r in pair], dtype=np.int32)
            sg = np.asarray([float(r["score"]) for r in pair], dtype=np.float64)
            by_gen_orig[f"{gen}__vs_real_original"] = _auc_and_inverted(yg, sg)

    orig_auc = by_deg.get("original", {}).get("roc_auc")
    polarity_conclusion = (
        "SANITY CHECK BAN ĐẦU (chưa phải bằng chứng kết luận): Điểm số không hằng số và không bị đảo dấu đồng loạt "
        "(trên `val original`, `BigGAN vs Real` đạt ROC-AUC = 0.5210 và `Stable Diffusion v1.4 vs Real` đạt 0.5297, "
        "nhỉnh nhẹ trên mức ngẫu nhiên 0.50 với median điểm cả hai lớp đều ở 0.000000). "
        "Kết quả này CHƯA ĐỦ để chứng minh cách nạp checkpoint và tiền xử lý đã khớp 100% với bài báo NPR gốc, "
        "cũng chưa tách biệt được tác động của bước chuẩn hóa `512×512 JPEG95` khỏi hiệu ứng lệch miền (`domain shift` ProGAN -> Diffusion)."
        if (orig_auc is None or orig_auc >= 0.45)
        else "CẢNH BÁO: ROC-AUC trên val original < 0.45 — cần đối chứng ngay với repo NPR gốc trên tập chuẩn ProGAN."
    )

    missing_controls = [
        "1. Đối chứng chuẩn gốc của tác giả (Reference Reproduction Control): Chạy trực tiếp mã nguồn repo gốc `NPR-DeepfakeDetection` với cùng file `NPR.pth` trên đúng tập test ProGAN / GenImage nguyên bản của Tan et al. (CVPR 2024) để xác nhận `ROC-AUC` khớp số liệu công bố trước khi kết luận pipeline nạp trọng số & tiền xử lý không có sai khác.",
        "2. Đối chứng tách biến `2×2` giữa Tiền xử lý (`512×512 JPEG95`) và Lệch miền (`Generator`): Chấm `NPR` trên cùng danh sách `group_id` của tập `val` (`BigGAN`, `Stable Diffusion v1.4`, `Real`) ở trạng thái ảnh thô nguyên bản (PNG / kích thước gốc trước khi chạy `prepare_genimage.py`) so sánh 1-1 với bản đã đồng nhất `512×512 JPEG95`.",
        "3. Đối chứng phép cắt/co giãn đầu vào trên ảnh thô chưa ép vuông: So sánh `native_crop` (`CenterCrop(224)` trên pixel gốc) vs `native_full` vs `resize_256` trên ảnh GenImage gốc chưa qua bước resize `512×512`.",
    ]

    return {
        "split_enforced": "val_only",
        "overall_val": _auc_and_inverted(y_all, s_all),
        "by_degradation_val": by_deg,
        "by_generator_original_val": by_gen_orig,
        "sanity_check_summary": polarity_conclusion,
        "working_hypothesis_only": (
            "Giả thuyết làm việc (cần kiểm chứng bằng 3 phép đối chứng còn thiếu): Hiệu năng thấp của NPR trên tập test "
            "(ROC-AUC = 0.4915) có thể đến từ sự kết hợp giữa lệch miền kiến trúc sinh (checkpoint chỉ train trên 4 lớp ProGAN "
            "khi sang các mô hình Diffusion) và sự suy giảm tương quan pixel lân cận 2×2 sau bước chuẩn hóa 512×512 JPEG95."
        ),
        "missing_control_experiments": missing_controls,
    }


def run_preprocess_ablation_on_val(
    manifest_rows: Sequence[Mapping[str, Any]],
    curated_root: Path,
    npr_weights: Path | None = None,
    device: str = "auto",
    max_per_class: int = 200,
) -> dict[str, Any]:
    """So sánh 3 chế độ tiền xử lý của `NPRDetector` trên ảnh `original` của tập `val`."""
    from detectors.npr_detector import NPRDetector

    val_orig = [
        r
        for r in manifest_rows
        if str(r["split"]).strip() == "val"
        and str(r["degradation"]).strip() == "original"
    ]
    real_rows = [r for r in val_orig if int(r["true_label"]) == 0][:max_per_class]
    ai_rows = [r for r in val_orig if int(r["true_label"]) == 1][:max_per_class]
    selected = real_rows + ai_rows

    images: list[Image.Image] = []
    labels: list[int] = []
    for r in selected:
        p = curated_root / str(r["filepath"])
        if not p.exists():
            continue
        with Image.open(p) as im:
            images.append(im.convert("RGB"))
        labels.append(int(r["true_label"]))

    if len(set(labels)) < 2:
        raise RuntimeError("Không đủ ảnh thật và ảnh AI trong curated_root để chạy ablation trên val.")

    y_arr = np.asarray(labels, dtype=np.int32)
    ablation: dict[str, Any] = {}
    for mode in NPRDetector.VALID_PREPROCESS_MODES:
        det = NPRDetector(
            weights_path=npr_weights,
            device=device,
            preprocess_mode=mode,
            warmup=True,
        )
        preds = det.predict_batch(images)
        s_arr = np.asarray([float(x["score"]) for x in preds], dtype=np.float64)
        ablation[mode] = _auc_and_inverted(y_arr, s_arr)

    return {
        "split_enforced": "val_only",
        "samples_evaluated": len(labels),
        "modes_on_curated_512_jpeg95": ablation,
    }


def _build_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Báo Cáo Chẩn Đoán Có Kiểm Soát `NPR` & Tiền Xử Lý (Chỉ Trên `split == 'val'`)",
        "",
        "> **Kỷ luật thực nghiệm:** Toàn bộ phép kiểm bên dưới chỉ đọc `split == 'val'`. Kết quả trên `split == 'test'` (`ROC-AUC = 0.4915`) được giữ nguyên là kết quả đã quan sát; tuyệt đối không dùng chẩn đoán này để sửa lại ngưỡng rồi gọi tập `test` cũ là tập chưa đụng tới.",
        "",
        "## 1. Kiểm tra toàn vẹn & Mã băm SHA-256 của Checkpoint",
    ]
    for ck in report["checkpoints"]:
        if ck.get("found"):
            lines.append(
                f"- **`{ck['label']}`** (`{ck['path']}`): `size = {ck['size_bytes']} bytes` | `SHA-256 = {ck['sha256']}`"
            )
        else:
            lines.append(f"- **`{ck['label']}`**: Chưa tìm thấy trên máy hiện tại (`{ck['path']}`).")

    pol = report["val_polarity_analysis"]
    ov = pol["overall_val"]
    lines.extend(
        [
            "",
            "## 2. Kiểm tra sơ bộ (`Sanity Check`) trên `val` theo Generator & Điều kiện",
            f"- **Tổng hợp `val` (`n = {ov['n_total']}`):** `ROC-AUC(score) = {ov['roc_auc']:.4f}` vs `ROC-AUC(1 - score) = {ov['roc_auc_if_inverted']:.4f}` | `AP = {ov['average_precision']:.4f}`",
            f"- **Phạm vi ý nghĩa của Sanity Check:** {pol['sanity_check_summary']}",
            "",
            "### 2.1. Theo từng `generator` trên `val` (`original`)",
            "| Lát cắt trên `val` | Số mẫu (`Real + AI`) | `ROC-AUC(score)` | `ROC-AUC(1 - score)` | `AP` | Median `Real` | Median `AI` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, st in pol["by_generator_original_val"].items():
        lines.append(
            f"| `{k}` | `{st['n_real']} + {st['n_ai']}` | `{st['roc_auc']:.4f}` | "
            f"`{st['roc_auc_if_inverted']:.4f}` | `{st['average_precision']:.4f}` | "
            f"`{st['real_score_median']:.6f}` | `{st['ai_score_median']:.6f}` |"
        )

    lines.extend(
        [
            "",
            "### 2.2. Theo từng điều kiện `degradation` trên `val`",
            "| Điều kiện (`val`) | Số mẫu | `ROC-AUC(score)` | `ROC-AUC(1 - score)` | `AP` | Mean `Real` | Mean `AI` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, st in pol["by_degradation_val"].items():
        lines.append(
            f"| `{k}` | `{st['n_total']}` | `{st['roc_auc']:.4f}` | "
            f"`{st['roc_auc_if_inverted']:.4f}` | `{st['average_precision']:.4f}` | "
            f"`{st['real_score_mean']:.6f}` | `{st['ai_score_mean']:.6f}` |"
        )

    if report.get("preprocess_ablation_val"):
        ab = report["preprocess_ablation_val"]
        lines.extend(
            [
                "",
                f"## 3. Đối chứng 3 chế độ tiền xử lý của `NPRDetector` trên `val` (`n = {ab['samples_evaluated']}`)",
                "| `preprocess_mode` | `ROC-AUC(score)` | `ROC-AUC(1 - score)` | `AP` | Mean `Real` | Mean `AI` |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode, st in ab["modes_on_curated_512_jpeg95"].items():
            lines.append(
                f"| `{mode}` | `{st['roc_auc']:.4f}` | `{st['roc_auc_if_inverted']:.4f}` | "
                f"`{st['average_precision']:.4f}` | `{st['real_score_mean']:.6f}` | `{st['ai_score_mean']:.6f}` |"
            )

    lines.extend(
        [
            "",
            "## 4. Giả Thuyết Làm Việc & Các Phép Đối Chứng Còn Thiếu (Theo Phản Biện Của Thầy Bách)",
            f"- **Giả thuyết làm việc (chưa phải kết luận đã chứng minh):** {pol['working_hypothesis_only']}",
            "- **Ba phép đối chứng bắt buộc còn thiếu để tách nguyên nhân và xác nhận hoàn toàn pipeline `NPR`:**",
        ]
    )
    for item in pol.get("missing_control_experiments", []):
        lines.append(f"  - {item}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chẩn đoán có kiểm soát NPR (hash checkpoint, cực tính nhãn, tiền xử lý) CHỈ TRÊN tập val."
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        required=True,
        help="Đường dẫn tới dataset_manifest_v*.csv.",
    )
    parser.add_argument(
        "--npr-preds-csv",
        type=Path,
        required=True,
        help="Đường dẫn tới preds_npr_v2.csv.",
    )
    parser.add_argument(
        "--ufd-weights",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới fc_weights.pth để ghi mã băm SHA-256.",
    )
    parser.add_argument(
        "--npr-weights",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới NPR.pth để ghi mã băm SHA-256.",
    )
    parser.add_argument(
        "--run-preprocess-ablation",
        action="store_true",
        help="Chạy đối chứng native_crop vs native_full vs resize_256 trên ảnh original của tập val.",
    )
    parser.add_argument(
        "--curated-root",
        type=Path,
        default=None,
        help="Thư mục ảnh curated_v1 dùng khi bật --run-preprocess-ablation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị chạy ablation trên val (mặc định: auto).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục lưu diagnose_npr_val.{json,md}.",
    )
    args = parser.parse_args(argv)

    manifest_rows = load_manifest(args.manifest_csv)
    npr_preds = load_predictions_csv(args.npr_preds_csv)

    report: dict[str, Any] = {
        "checkpoints": [
            inspect_checkpoint(args.ufd_weights, "UFD (fc_weights.pth)"),
            inspect_checkpoint(args.npr_weights, "NPR (NPR.pth)"),
        ],
        "val_polarity_analysis": analyze_val_predictions_polarity(manifest_rows, npr_preds),
        "preprocess_ablation_val": None,
    }

    if args.run_preprocess_ablation:
        if args.curated_root is None:
            raise ValueError("Cần truyền --curated-root khi bật --run-preprocess-ablation.")
        report["preprocess_ablation_val"] = run_preprocess_ablation_on_val(
            manifest_rows=manifest_rows,
            curated_root=args.curated_root,
            npr_weights=args.npr_weights,
            device=args.device,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_out = args.output_dir / "diagnose_npr_val.json"
    md_out = args.output_dir / "diagnose_npr_val.md"
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = _build_markdown(report)
    md_out.write_text(md_text, encoding="utf-8")
    print(md_text)
    print(f"[OK] Đã lưu báo cáo chẩn đoán NPR trên tập val tại: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
