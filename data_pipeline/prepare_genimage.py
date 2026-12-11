"""Tạo tập con (subset) GenImage, cân bằng định dạng/kích thước và xuất dataset_manifest.csv.

Script hoạt động linh hoạt trên cả Google Colab (/content/drive/MyDrive/...)
và máy cá nhân (local) thông qua các tham số đường dẫn CLI.

Nguyên tắc bắt buộc:
- Chia split (`val` / `test`) hoàn toàn theo `generator` (không chia ngẫu nhiên).
- Không để trùng ảnh thật (cùng tên/hash) giữa `val` và `test`.
- Hỗ trợ chuẩn hóa định dạng (`--harmonize-format jpg`) và kích thước (`--harmonize-size`)
  cho cả ảnh thật lẫn ảnh AI nhằm loại bỏ sai lệch đuôi file (ví dụ ảnh thật JPG vs ảnh AI PNG).
- Xuất đúng 10 cột `MANIFEST_COLUMNS` và tự động chạy kiểm chứng + kiểm tra bias.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageOps

try:
    from data_pipeline.manifest_utils import (
        REAL_GENERATOR_NAME,
        audit_format_and_size_bias,
        format_audit_report,
        save_manifest,
        validate_manifest,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from data_pipeline.manifest_utils import (
        REAL_GENERATOR_NAME,
        audit_format_and_size_bias,
        format_audit_report,
        save_manifest,
        validate_manifest,
    )

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
REAL_DIR_NAMES = {"nature", "real", "0_real"}
AI_DIR_NAMES = {"ai", "fake", "1_fake"}


def _is_image_file(path: Path) -> bool:
    return path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_EXTENSIONS


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_generator_images(generator_dir: Path) -> tuple[list[Path], list[Path]]:
    """Tìm toàn bộ ảnh thật (nature/real) và ảnh AI (ai/fake) trong thư mục một generator.

    Hỗ trợ linh hoạt nhiều cách tổ chức phổ biến của GenImage:
    - `<gen>/val/nature` & `<gen>/val/ai` (hoặc `train/...`)
    - `<gen>/nature` & `<gen>/ai`
    - `<gen>/real` & `<gen>/fake` (hoặc `0_real` & `1_fake`)
    """
    if not generator_dir.exists() or not generator_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục generator: {generator_dir}")

    real_images: list[Path] = []
    ai_images: list[Path] = []

    for path in sorted(generator_dir.rglob("*")):
        if not _is_image_file(path):
            continue
        rel_parts = {part.lower() for part in path.relative_to(generator_dir).parts[:-1]}
        is_real = bool(rel_parts & REAL_DIR_NAMES)
        is_ai = bool(rel_parts & AI_DIR_NAMES)
        if is_real and not is_ai:
            real_images.append(path)
        elif is_ai and not is_real:
            ai_images.append(path)

    return real_images, ai_images


def _resize_center_crop(image: Image.Image, target_size: int) -> Image.Image:
    """Resize cạnh ngắn về `target_size` (giữ tỷ lệ) rồi center-crop vuông."""
    return ImageOps.fit(
        image,
        (target_size, target_size),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )


def _export_image(
    src_path: Path,
    dest_stem_path: Path,
    harmonize_format: str = "none",
    jpeg_quality: int = 95,
    harmonize_size: int | None = None,
) -> tuple[Path, str, int, int]:
    """Sao chép hoặc chuẩn hóa ảnh ra `dest_stem_path`, trả về (path, fmt, width, height)."""
    dest_stem_path.parent.mkdir(parents=True, exist_ok=True)

    need_reencode = harmonize_format != "none" or harmonize_size is not None
    if not need_reencode:
        ext = src_path.suffix.lower()
        fmt = "jpg" if ext in {".jpg", ".jpeg"} else ext.lstrip(".")
        dest_path = dest_stem_path.with_suffix(f".{fmt}")
        shutil.copy2(src_path, dest_path)
        with Image.open(dest_path) as img:
            width, height = img.size
        return dest_path, fmt, width, height

    with Image.open(src_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
        if harmonize_size is not None:
            img = _resize_center_crop(img, harmonize_size)

        if harmonize_format == "none":
            ext = src_path.suffix.lower()
            fmt = "jpg" if ext in {".jpg", ".jpeg"} else ext.lstrip(".")
        else:
            fmt = harmonize_format

        dest_path = dest_stem_path.with_suffix(f".{fmt}")
        if fmt == "jpg":
            img.save(dest_path, format="JPEG", quality=jpeg_quality, subsampling=0)
        elif fmt == "png":
            img.save(dest_path, format="PNG")
        else:
            img.save(dest_path)

        width, height = img.size
        return dest_path, fmt, width, height


def prepare_genimage_subset(
    source_dir: str | Path,
    output_dir: str | Path,
    manifest_out: str | Path,
    val_generators: Sequence[str],
    test_generators: Sequence[str],
    max_per_class: int = 300,
    seed: int = 42,
    harmonize_format: str = "none",
    jpeg_quality: int = 95,
    harmonize_size: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Xây dựng subset GenImage sạch, chia theo generator và xuất file manifest CSV."""
    src_root = Path(source_dir)
    out_root = Path(output_dir)
    manifest_path = Path(manifest_out)

    val_gens = [g.strip() for g in val_generators if g.strip()]
    test_gens = [g.strip() for g in test_generators if g.strip()]

    if not val_gens or not test_gens:
        raise ValueError("Cần truyền ít nhất 1 generator cho cả --val-generators và --test-generators.")

    overlap = set(val_gens) & set(test_gens)
    if overlap:
        raise ValueError(
            f"Generator bị trùng giữa val và test: {sorted(overlap)}. "
            "Bắt buộc tách rời generator để đánh giá tổng quát hóa."
        )

    if harmonize_format not in {"none", "jpg", "png"}:
        raise ValueError("harmonize_format chỉ nhận 'none', 'jpg', hoặc 'png'.")

    if harmonize_size is not None and harmonize_size <= 0:
        raise ValueError("harmonize_size phải là số nguyên dương.")

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen_real_hashes: set[str] = set()
    seq_idx = 0

    split_plan = [("val", val_gens), ("test", test_gens)]
    for split, generators in split_plan:
        for gen_name in generators:
            gen_dir = src_root / gen_name
            real_candidates, ai_candidates = discover_generator_images(gen_dir)

            if not real_candidates:
                raise ValueError(
                    f"Không tìm thấy ảnh thật (nature/real) trong '{gen_dir}'."
                )
            if not ai_candidates:
                raise ValueError(
                    f"Không tìm thấy ảnh AI (ai/fake) trong '{gen_dir}'."
                )

            rng.shuffle(real_candidates)
            rng.shuffle(ai_candidates)

            # Lọc bỏ ảnh thật trùng nội dung (tránh rò rỉ cùng 1 ảnh gốc sang tập khác)
            chosen_real: list[Path] = []
            for img_path in real_candidates:
                if len(chosen_real) >= max_per_class:
                    break
                digest = _file_sha1(img_path)
                if digest in seen_real_hashes:
                    continue
                seen_real_hashes.add(digest)
                chosen_real.append(img_path)

            chosen_ai = ai_candidates[:max_per_class]

            # Xuất ảnh thật (true_label=0, generator="real")
            for idx, src_img in enumerate(chosen_real, start=1):
                seq_idx += 1
                stem_path = out_root / "real" / split / f"{gen_name}_real_{idx:05d}"
                saved_path, fmt, width, height = _export_image(
                    src_img,
                    stem_path,
                    harmonize_format=harmonize_format,
                    jpeg_quality=jpeg_quality,
                    harmonize_size=harmonize_size,
                )
                rows.append(
                    {
                        "image_id": f"img_{seq_idx:05d}",
                        "group_id": f"grp_{seq_idx:05d}",
                        "filepath": saved_path.relative_to(out_root).as_posix(),
                        "true_label": 0,
                        "generator": REAL_GENERATOR_NAME,
                        "degradation": "original",
                        "split": split,
                        "format": fmt,
                        "width": width,
                        "height": height,
                    }
                )

            # Xuất ảnh AI (true_label=1, generator=gen_name)
            for idx, src_img in enumerate(chosen_ai, start=1):
                seq_idx += 1
                stem_path = out_root / gen_name / split / f"fake_{idx:05d}"
                saved_path, fmt, width, height = _export_image(
                    src_img,
                    stem_path,
                    harmonize_format=harmonize_format,
                    jpeg_quality=jpeg_quality,
                    harmonize_size=harmonize_size,
                )
                rows.append(
                    {
                        "image_id": f"img_{seq_idx:05d}",
                        "group_id": f"grp_{seq_idx:05d}",
                        "filepath": saved_path.relative_to(out_root).as_posix(),
                        "true_label": 1,
                        "generator": gen_name,
                        "degradation": "original",
                        "split": split,
                        "format": fmt,
                        "width": width,
                        "height": height,
                    }
                )

    errors = validate_manifest(rows, dataset_root=out_root, require_both_splits=True)
    if errors:
        joined = "\n  - ".join(errors)
        raise RuntimeError(f"Manifest sinh ra không đạt kiểm chứng:\n  - {joined}")

    save_manifest(rows, manifest_path)
    report = audit_format_and_size_bias(rows)
    return rows, report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Chuẩn bị tập con GenImage theo generator, cân bằng format/kích thước "
            "và xuất dataset_manifest.csv chuẩn 10 cột."
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Thư mục gốc chứa các thư mục generator của GenImage (vd: /content/drive/MyDrive/ScamCure/datasets/raw_genimage).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục lưu bộ ảnh subset đã chuẩn hóa (vd: /content/drive/MyDrive/ScamCure/datasets/curated_v1).",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        required=True,
        help="Đường dẫn file CSV đầu ra (vd: /content/drive/MyDrive/ScamCure/manifests/dataset_manifest_v1.csv).",
    )
    parser.add_argument(
        "--val-generators",
        nargs="+",
        required=True,
        help="Danh sách tên thư mục generator đưa vào tập val (vd: stable_diffusion_v1_4 biggan).",
    )
    parser.add_argument(
        "--test-generators",
        nargs="+",
        required=True,
        help="Danh sách tên thư mục generator chưa thấy dành riêng cho tập test (vd: midjourney wukong).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=300,
        help="Số lượng ảnh thật và ảnh AI tối đa lấy từ mỗi generator (mặc định: 300).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed cố định để tái lập kết quả chọn mẫu (mặc định: 42).",
    )
    parser.add_argument(
        "--harmonize-format",
        choices=("none", "jpg", "png"),
        default="none",
        help="Chuẩn hóa định dạng cho cả ảnh thật và ảnh AI để tránh lệch JPG/PNG (mặc định: none).",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="Chất lượng nén JPEG khi --harmonize-format jpg (mặc định: 95).",
    )
    parser.add_argument(
        "--harmonize-size",
        type=int,
        default=None,
        help="Nếu đặt (vd: 512), resize cạnh ngắn & center-crop cả ảnh thật và AI về cùng kích thước vuông.",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn để lưu báo cáo thống kê phân bố dạng JSON.",
    )
    args = parser.parse_args(argv)

    rows, report = prepare_genimage_subset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        manifest_out=args.manifest_out,
        val_generators=args.val_generators,
        test_generators=args.test_generators,
        max_per_class=args.max_per_class,
        seed=args.seed,
        harmonize_format=args.harmonize_format,
        jpeg_quality=args.jpeg_quality,
        harmonize_size=args.harmonize_size,
    )

    print(f"[OK] Đã xuất {len(rows)} bản ghi hợp lệ ra: {args.manifest_out}")
    print(format_audit_report(report))

    if args.audit_json is not None:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[OK] Đã lưu báo cáo audit JSON tại: {args.audit_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
