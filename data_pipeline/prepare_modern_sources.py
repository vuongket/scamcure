"""Chuẩn bị Bộ kiểm thử Nguồn Mới (ChatGPT, Gemini, ảnh thật đối chứng...) & Biến thể `Crop / Screenshot`.

Thiết kế bám sát phản hồi ngày 21/12 của Thầy Bách (`ScamCure-followup.md`):
1. **Truy vết nguồn & phiên bản bắt buộc (`Provenance Verification`):**
   - Không gom chung tên sản phẩm mơ hồ (`"ChatGPT"`, `"Gemini"`) mà bắt buộc ghi rõ:
     `source_platform`, `generator` (slug chuẩn), `model_version` (vd: `OpenAI_GPT-4o_GPT-Image-1`,
     `Google_Gemini_Imagen-3`, `iPhone_15_camera_unedited`), `created_date` (`YYYY-MM-DD`),
     `prompt_or_context`, `collector` và `license_or_permission`.
   - Kiểm tra trùng lặp nhị phân bằng `SHA-256` trên file gốc trước khi chia tập để đảm bảo
     không có cùng một bức ảnh lọt vào hai `split` khác nhau.
2. **Chia tập `dev / val / test` theo ảnh gốc (`group_id`) + Hỗ trợ giấu Generator ở `test`:**
   - Mọi biến thể của cùng 1 ảnh gốc kế thừa nguyên vẹn `group_id` và `split` của ảnh gốc.
   - Cho phép truyền `--holdout-test-generators` (ví dụ giấu hẳn `gemini_imagen_3` vào riêng `test`
     để đo khả năng tổng quát hóa sang generator mới chưa từng thấy trong `dev`/`val`), trong khi các
     nguồn còn lại và ảnh thật (`real`) được chia phân tầng ngẫu nhiên cố định (`--seed 42`) vào
     `dev` (dùng chẩn đoán / train linear probe), `val` (chỉ dùng chọn ngưỡng), và `test` (khóa cứng).
3. **Sinh đồng thời cả biến thể truyền tải mạng xã hội lẫn đường đi Chrome Extension (`Crop / Screenshot`):**
   - `original`: Giữ nguyên định dạng và kích thước gốc (không ép về `512×512 JPEG95` để quan sát tín hiệu nguyên bản).
   - `jpeg_75`, `jpeg_50`, `resize_50pct`: Biến thể nén và thu nhỏ thường gặp khi gửi qua ứng dụng nhắn tin.
   - `crop_center_70pct`: Cắt vùng trung tâm `70%` và xuất lại dạng `PNG` không metadata (mô phỏng thao tác
     người dùng kéo khung chọn vùng chủ thể trên Chrome Extension `<canvas>.toBlob('image/png')`).
   - `screen_dpr125_crop`: Mô phỏng hiển thị trên màn hình có tỷ lệ scale/zoom `1.25x` (nội suy Bilinear
     của trình duyệt khi render ảnh lên viewport + chụp `captureVisibleTab` + cắt vùng `75%` lưu `PNG`).

Đầu ra:
- `modern_manifest_v1.csv` (10 cột chuẩn `MANIFEST_COLUMNS` — chạy trực tiếp được với `run_inference.py`,
  `metrics.py`, `compare_models.py`, `linear_probe_experiment.py`).
- `modern_provenance_full_v1.csv` (bảng mở rộng lưu kèm `sha256`, `source_platform`, `model_version`,
  `created_date`, `prompt_or_context`, `collector`, `license_or_permission` phục vụ kiểm toán tái lập).
- `modern_audit_v1.json` (báo cáo phân bố mẫu theo `split × generator × degradation` và kiểm tra bias định dạng).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageOps

try:
    from contracts import MANIFEST_COLUMNS
    from data_pipeline.degradation import _apply_jpeg_degradation, _apply_resize_degradation
    from data_pipeline.manifest_utils import (
        REAL_GENERATOR_NAME,
        audit_format_and_size_bias,
        save_manifest,
        validate_manifest,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import MANIFEST_COLUMNS
    from data_pipeline.degradation import _apply_jpeg_degradation, _apply_resize_degradation
    from data_pipeline.manifest_utils import (
        REAL_GENERATOR_NAME,
        audit_format_and_size_bias,
        save_manifest,
        validate_manifest,
    )

PROVENANCE_REQUIRED_COLUMNS = (
    "raw_filepath",
    "true_label",
    "source_platform",
    "generator",
    "model_version",
    "created_date",
    "prompt_or_context",
    "collector",
    "license_or_permission",
)

VAGUE_VERSION_TOKENS = {
    "",
    "unknown",
    "n/a",
    "na",
    "none",
    "ai",
    "chatgpt",
    "gemini",
    "gpt",
    "google",
    "openai",
}

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "unknown"


def _even_dim(val: int, floor: int = 16) -> int:
    v = max(floor, int(val))
    return v if v % 2 == 0 else v - 1


def _apply_crop_png_variant(
    img: Image.Image,
    dest_stem: Path,
    crop_ratio: float = 0.70,
) -> tuple[Path, str, int, int]:
    """Mô phỏng người dùng khoanh vùng chủ thể trên Extension và xuất canvas PNG (mất EXIF/metadata)."""
    rgb = img.convert("RGB")
    cw = _even_dim(round(rgb.width * crop_ratio))
    ch = _even_dim(round(rgb.height * crop_ratio))
    left = max(0, (rgb.width - cw) // 2)
    top = max(0, (rgb.height - ch) // 2)
    cropped = rgb.crop((left, top, left + cw, top + ch))

    dest_path = dest_stem.with_suffix(".png")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(dest_path, format="PNG")
    return dest_path, "png", cw, ch


def _apply_screen_dpr_crop_variant(
    img: Image.Image,
    dest_stem: Path,
    css_downscale: float = 0.80,
    dpr: float = 1.25,
    crop_ratio: float = 0.75,
) -> tuple[Path, str, int, int]:
    """Mô phỏng ảnh hiển thị trong khung chat/trình duyệt (CSS fit + màn hình DPR 1.25x) rồi chụp captureVisibleTab."""
    rgb = img.convert("RGB")
    # Bước 1: Trình duyệt thu ảnh vừa khung hiển thị CSS rồi nhân lên theo devicePixelRatio bằng nội suy Bilinear
    css_w = max(32, int(round(rgb.width * css_downscale)))
    css_h = max(32, int(round(rgb.height * css_downscale)))
    rendered_w = _even_dim(round(css_w * dpr))
    rendered_h = _even_dim(round(css_h * dpr))
    screen_rendered = rgb.resize((rendered_w, rendered_h), Image.Resampling.BILINEAR)

    # Bước 2: Người dùng khoanh chọn vùng trên ảnh đã render và Extension cắt trên <canvas> lưu ra PNG
    cw = _even_dim(round(rendered_w * crop_ratio))
    ch = _even_dim(round(rendered_h * crop_ratio))
    left = max(0, (rendered_w - cw) // 2)
    top = max(0, (rendered_h - ch) // 2)
    cropped = screen_rendered.crop((left, top, left + cw, top + ch))

    dest_path = dest_stem.with_suffix(".png")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(dest_path, format="PNG")
    return dest_path, "png", cw, ch


def load_and_verify_provenance_csv(
    metadata_csv: Path,
    raw_root: Path,
    allow_unversioned: bool = False,
) -> list[dict[str, Any]]:
    """Đọc bảng metadata thu thập thủ công và kiểm tra chặt nguồn gốc, phiên bản, ngày tạo & trùng lặp."""
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy file metadata nguồn mới: {metadata_csv}")

    with metadata_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"File metadata rỗng: {metadata_csv}")
        headers = [h.strip() for h in reader.fieldnames]
        missing = [c for c in PROVENANCE_REQUIRED_COLUMNS if c not in headers]
        if missing:
            raise ValueError(
                f"File metadata thiếu các cột bắt buộc {missing}. "
                f"Xem mẫu chuẩn tại data_pipeline/modern_sources_template.csv."
            )

        verified: list[dict[str, Any]] = []
        seen_hashes: dict[str, str] = {}
        errors: list[str] = []

        for idx, raw in enumerate(reader, start=2):
            rel_str = str(raw["raw_filepath"]).strip()
            if not rel_str or rel_str.startswith("#"):
                continue
            img_path = raw_root / rel_str
            if not img_path.is_file():
                errors.append(f"Dòng {idx}: Không tìm thấy file ảnh '{img_path}'.")
                continue

            try:
                lbl = int(str(raw["true_label"]).strip())
                if lbl not in {0, 1}:
                    raise ValueError
            except ValueError:
                errors.append(f"Dòng {idx} ({rel_str}): true_label phải là 0 hoặc 1.")
                continue

            platform_str = str(raw["source_platform"]).strip()
            gen_raw = str(raw["generator"]).strip()
            gen_slug = REAL_GENERATOR_NAME if lbl == 0 else _slugify(gen_raw)
            if lbl == 1 and gen_slug == REAL_GENERATOR_NAME:
                errors.append(f"Dòng {idx} ({rel_str}): Ảnh AI (true_label=1) phải ghi tên generator khác 'real'.")
                continue

            version_str = str(raw["model_version"]).strip()
            if lbl == 1 and (not allow_unversioned) and version_str.lower() in VAGUE_VERSION_TOKENS:
                errors.append(
                    f"Dòng {idx} ({rel_str}): model_version='{version_str}' quá mơ hồ. "
                    "Hãy ghi rõ phiên bản mô hình sinh (vd: 'GPT-4o / GPT-Image-1', 'Gemini 2.0 / Imagen 3')."
                )
                continue

            created_date = str(raw["created_date"]).strip()
            if not DATE_PATTERN.match(created_date):
                errors.append(
                    f"Dòng {idx} ({rel_str}): created_date='{created_date}' phải theo định dạng YYYY-MM-DD."
                )
                continue

            prompt_ctx = str(raw["prompt_or_context"]).strip()
            if not prompt_ctx:
                errors.append(
                    f"Dòng {idx} ({rel_str}): Cột prompt_or_context không được để trống "
                    "(ghi prompt đã dùng cho ảnh AI hoặc bối cảnh chụp cho ảnh thật)."
                )
                continue

            collector = str(raw["collector"]).strip() or "unspecified"
            lic = str(raw["license_or_permission"]).strip()
            if not lic:
                errors.append(f"Dòng {idx} ({rel_str}): Thiếu thông tin license_or_permission.")
                continue

            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im2:
                    transposed = ImageOps.exif_transpose(im2)
                    w, h = transposed.size
                    fmt = (im2.format or img_path.suffix.lstrip(".")).lower()
                    if fmt == "jpeg":
                        fmt = "jpg"
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Dòng {idx} ({rel_str}): File ảnh hỏng ({exc}).")
                continue

            sha = _sha256_file(img_path)
            if sha in seen_hashes:
                errors.append(
                    f"Dòng {idx} ({rel_str}): Trùng nội dung nhị phân (SHA-256) với '{seen_hashes[sha]}'. "
                    "Mỗi ảnh gốc chỉ được đưa vào bộ dữ liệu 1 lần để chống rò rỉ split."
                )
                continue
            seen_hashes[sha] = rel_str

            verified.append(
                {
                    "raw_filepath": rel_str,
                    "abs_path": img_path,
                    "sha256": sha,
                    "true_label": lbl,
                    "source_platform": platform_str,
                    "generator": gen_slug,
                    "model_version": version_str,
                    "created_date": created_date,
                    "prompt_or_context": prompt_ctx,
                    "collector": collector,
                    "license_or_permission": lic,
                    "orig_format": fmt,
                    "orig_width": int(w),
                    "orig_height": int(h),
                }
            )

    if errors:
        joined = "\n  - ".join(errors[:15])
        raise ValueError(
            f"Phát hiện {len(errors)} lỗi kiểm chứng metadata nguồn mới:\n  - {joined}"
        )
    if not verified:
        raise ValueError("Không có bản ghi ảnh hợp lệ nào trong file metadata.")
    return verified


def assign_group_splits(
    items: Sequence[dict[str, Any]],
    dev_ratio: float = 0.40,
    val_ratio: float = 0.30,
    holdout_test_generators: Sequence[str] = (),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Chia `dev / val / test` ở mức ảnh gốc (`group_id`), phân tầng theo từng `generator`."""
    if not (0.0 <= dev_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and dev_ratio + val_ratio < 1.0):
        raise ValueError("Cần đảm bảo 0 <= dev_ratio, val_ratio và dev_ratio + val_ratio < 1.0.")

    holdout_set = {_slugify(g) for g in holdout_test_generators if g.strip()}
    by_gen: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, item in enumerate(items, start=1):
        enriched = {
            **item,
            "group_id": f"mgrp_{idx:05d}",
            "base_image_id": f"mimg_{idx:05d}",
        }
        by_gen[enriched["generator"]].append(enriched)

    rng = random.Random(seed)
    assigned: list[dict[str, Any]] = []

    for gen_name, bucket in sorted(by_gen.items()):
        shuffled = list(bucket)
        rng.shuffle(shuffled)
        n = len(shuffled)

        if gen_name in holdout_set and gen_name != REAL_GENERATOR_NAME:
            for it in shuffled:
                assigned.append({**it, "split": "test"})
            continue

        n_dev = int(round(n * dev_ratio))
        n_val = int(round(n * val_ratio))
        # Đảm bảo khi bucket có >= 3 mẫu và ratio > 0 thì mỗi split có ít nhất 1 mẫu
        if n >= 3 and dev_ratio > 0 and n_dev == 0:
            n_dev = 1
        if n >= 3 and val_ratio > 0 and n_val == 0:
            n_val = 1
        if n_dev + n_val >= n and n >= 2:
            n_val = max(1 if val_ratio > 0 else 0, n - 1 - n_dev)

        for pos, it in enumerate(shuffled):
            if pos < n_dev:
                sp = "dev"
            elif pos < n_dev + n_val:
                sp = "val"
            else:
                sp = "test"
            assigned.append({**it, "split": sp})

    assigned.sort(key=lambda r: r["group_id"])
    return assigned


def build_modern_dataset(
    metadata_csv: Path,
    raw_root: Path,
    output_root: Path,
    manifest_out: Path,
    provenance_out: Path,
    audit_json_out: Path | None = None,
    dev_ratio: float = 0.40,
    val_ratio: float = 0.30,
    holdout_test_generators: Sequence[str] = (),
    include_extension_variants: bool = True,
    seed: int = 42,
    allow_unversioned: bool = False,
) -> dict[str, Any]:
    """Xây dựng trọn bộ ảnh `original` + biến thể mạng xã hội + biến thể `crop/screenshot`."""
    verified = load_and_verify_provenance_csv(
        metadata_csv=metadata_csv,
        raw_root=raw_root,
        allow_unversioned=allow_unversioned,
    )
    split_items = assign_group_splits(
        verified,
        dev_ratio=dev_ratio,
        val_ratio=val_ratio,
        holdout_test_generators=holdout_test_generators,
        seed=seed,
    )

    out_dir = output_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []

    for item in split_items:
        base_id = item["base_image_id"]
        gid = item["group_id"]
        sp = item["split"]
        lbl = int(item["true_label"])
        gen = item["generator"]
        src_path: Path = item["abs_path"]
        orig_ext = "." + item["orig_format"]

        # 1. Lưu bản gốc nguyên trạng (giữ nguyên hệ màu/nén gốc để không tự đưa thêm nhiễu JPEG95)
        orig_rel = Path("original") / sp / gen / f"{base_id}{orig_ext}"
        orig_dest = out_dir / orig_rel
        orig_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, orig_dest)

        variants_created: list[tuple[str, str, Path, str, int, int]] = [
            (
                base_id,
                "original",
                orig_dest,
                item["orig_format"],
                item["orig_width"],
                item["orig_height"],
            )
        ]

        with Image.open(src_path) as raw_im:
            base_rgb = ImageOps.exif_transpose(raw_im).convert("RGB")

            # 2. Biến thể nén mạng xã hội & thu nhỏ
            for q in (75, 50):
                deg_name = f"jpeg_{q}"
                stem = out_dir / deg_name / sp / gen / base_id
                p_saved, fmt, w, h = _apply_jpeg_degradation(base_rgb, stem, quality=q)
                variants_created.append((f"{base_id}__{deg_name}", deg_name, p_saved, fmt, w, h))

            stem_res = out_dir / "resize_50pct" / sp / gen / base_id
            p_res, fmt_res, w_res, h_res = _apply_resize_degradation(
                base_rgb, stem_res, scale_percent=50, preserve_format="jpg"
            )
            variants_created.append(
                (f"{base_id}__resize_50pct", "resize_50pct", p_res, fmt_res, w_res, h_res)
            )

            # 3. Biến thể đường đi Chrome Extension (Crop & Screenshot render DPR)
            if include_extension_variants:
                stem_crop = out_dir / "crop_center_70pct" / sp / gen / base_id
                p_c, fmt_c, w_c, h_c = _apply_crop_png_variant(base_rgb, stem_crop, crop_ratio=0.70)
                variants_created.append(
                    (f"{base_id}__crop_center_70pct", "crop_center_70pct", p_c, fmt_c, w_c, h_c)
                )

                stem_scr = out_dir / "screen_dpr125_crop" / sp / gen / base_id
                p_s, fmt_s, w_s, h_s = _apply_screen_dpr_crop_variant(base_rgb, stem_scr)
                variants_created.append(
                    (f"{base_id}__screen_dpr125_crop", "screen_dpr125_crop", p_s, fmt_s, w_s, h_s)
                )

        for img_id, deg_name, saved_p, fmt, w, h in variants_created:
            rel_posix = saved_p.relative_to(out_dir).as_posix()
            m_row = {
                "image_id": img_id,
                "group_id": gid,
                "filepath": rel_posix,
                "true_label": lbl,
                "generator": gen,
                "degradation": deg_name,
                "split": sp,
                "format": fmt,
                "width": w,
                "height": h,
            }
            manifest_rows.append(m_row)
            provenance_rows.append(
                {
                    **m_row,
                    "orig_sha256": item["sha256"],
                    "source_platform": item["source_platform"],
                    "model_version": item["model_version"],
                    "created_date": item["created_date"],
                    "prompt_or_context": item["prompt_or_context"],
                    "collector": item["collector"],
                    "license_or_permission": item["license_or_permission"],
                }
            )

    val_errors = validate_manifest(
        manifest_rows,
        dataset_root=out_dir,
        enforce_disjoint_generators=False,
    )
    if val_errors:
        raise RuntimeError(f"Manifest nguồn mới vi phạm hợp đồng dữ liệu: {val_errors[:5]}")

    save_manifest(manifest_rows, manifest_out)

    provenance_out.parent.mkdir(parents=True, exist_ok=True)
    prov_fields = [
        *MANIFEST_COLUMNS,
        "orig_sha256",
        "source_platform",
        "model_version",
        "created_date",
        "prompt_or_context",
        "collector",
        "license_or_permission",
    ]
    with provenance_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=prov_fields)
        writer.writeheader()
        writer.writerows(provenance_rows)

    split_gen_groups: dict[str, Counter[str]] = defaultdict(Counter)
    for it in split_items:
        split_gen_groups[it["split"]][it["generator"]] += 1

    audit = {
        "total_original_groups": len(split_items),
        "total_manifest_rows": len(manifest_rows),
        "holdout_test_generators": list(holdout_test_generators),
        "groups_by_split_and_generator": {
            sp: dict(cnt) for sp, cnt in sorted(split_gen_groups.items())
        },
        "format_and_size_audit_original_only": audit_format_and_size_bias(
            [r for r in manifest_rows if r["degradation"] == "original"]
        ),
    }
    if audit_json_out is not None:
        audit_json_out.parent.mkdir(parents=True, exist_ok=True)
        audit_json_out.write_text(
            json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Chuẩn bị bộ kiểm thử nguồn mới (ChatGPT/Gemini/ảnh thật có xác minh phiên bản & prompt), "
            "chia dev/val/test theo group_id và sinh biến thể JPEG/Resize/Crop-Screenshot."
        )
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        required=True,
        help="File CSV ghi nhận nguồn gốc từng ảnh gốc (xem mẫu data_pipeline/modern_sources_template.csv).",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Thư mục gốc chứa các ảnh thô khớp với cột raw_filepath.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Thư mục xuất ảnh đã phân nhóm và các biến thể (original, jpeg_*, resize_50pct, crop/screenshot).",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        required=True,
        help="Đường dẫn xuất modern_manifest_v1.csv (10 cột chuẩn).",
    )
    parser.add_argument(
        "--provenance-out",
        type=Path,
        required=True,
        help="Đường dẫn xuất modern_provenance_full_v1.csv (kèm SHA-256, model_version, prompt, ngày tạo).",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn lưu báo cáo kiểm toán phân bố & định dạng.",
    )
    parser.add_argument(
        "--dev-ratio",
        type=float,
        default=0.40,
        help="Tỷ lệ cụm ảnh gốc đưa vào split='dev' (mặc định: 0.40; đặt 0.0 nếu chỉ cần val/test).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.30,
        help="Tỷ lệ cụm ảnh gốc đưa vào split='val' để chọn ngưỡng (mặc định: 0.30; phần còn lại là test).",
    )
    parser.add_argument(
        "--holdout-test-generators",
        nargs="*",
        default=[],
        help="Danh sách generator giấu hoàn toàn vào split='test' để đo tổng quát hóa sang nguồn chưa thấy.",
    )
    parser.add_argument(
        "--no-extension-variants",
        action="store_true",
        help="Tắt sinh 2 biến thể crop_center_70pct và screen_dpr125_crop.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed cố định khi chia cụm group_id (mặc định: 42).",
    )
    parser.add_argument(
        "--allow-unversioned",
        action="store_true",
        help="Cho phép tạm các dòng chưa xác định rõ model_version (không khuyến nghị cho báo cáo chính thức).",
    )
    args = parser.parse_args(argv)

    audit = build_modern_dataset(
        metadata_csv=args.metadata_csv,
        raw_root=args.raw_root,
        output_root=args.output_root,
        manifest_out=args.manifest_out,
        provenance_out=args.provenance_out,
        audit_json_out=args.audit_json,
        dev_ratio=args.dev_ratio,
        val_ratio=args.val_ratio,
        holdout_test_generators=args.holdout_test_generators,
        include_extension_variants=not args.no_extension_variants,
        seed=args.seed,
        allow_unversioned=args.allow_unversioned,
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"[OK] Đã xuất manifest chuẩn tại: {args.manifest_out}")
    print(f"[OK] Đã xuất bảng provenance đầy đủ tại: {args.provenance_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
