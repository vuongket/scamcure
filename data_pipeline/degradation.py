"""Sinh biến thể nén JPEG và giảm kích thước (resize) bằng Pillow để kiểm thử độ bền.

Nguyên tắc chống rò rỉ dữ liệu (Data Leakage Prevention):
- Chỉ lấy các bản ghi ảnh gốc (`degradation == "original"`) từ manifest đầu vào.
- Mọi ảnh biến thể bắt buộc kế thừa NGUYÊN VẸN `group_id`, `split`, `true_label`,
  và `generator` của ảnh gốc.
- Sinh `image_id` mới có tính truy vết rõ ràng: `<orig_image_id>__<deg_name>`
  (ví dụ: `img_00001__jpeg_75`, `img_00001__resize_50pct`).
- Tự động gọi `validate_manifest()` và `audit_format_and_size_bias()` trước khi lưu
  manifest mới để đảm bảo 0 lỗi hợp đồng và 0 rò rỉ giữa `val` và `test`.

Ví dụ chạy trên Google Colab:
    python data_pipeline/degradation.py \
        --manifest-in /content/drive/MyDrive/ScamCure/manifests/dataset_manifest_v1.csv \
        --source-root /content/drive/MyDrive/ScamCure/datasets/curated_v1 \
        --output-dir /content/drive/MyDrive/ScamCure/datasets/degraded_v2 \
        --manifest-out /content/drive/MyDrive/ScamCure/manifests/dataset_manifest_v2_degraded.csv
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageOps

try:
    from data_pipeline.manifest_utils import (
        audit_format_and_size_bias,
        format_audit_report,
        load_manifest,
        save_manifest,
        validate_manifest,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from data_pipeline.manifest_utils import (
        audit_format_and_size_bias,
        format_audit_report,
        load_manifest,
        save_manifest,
        validate_manifest,
    )

DEFAULT_JPEG_QUALITIES = (90, 75, 50)
DEFAULT_RESIZE_SCALES = (50,)  # Phần trăm kích thước gốc (50 -> resize_50pct)


def _apply_jpeg_degradation(
    img: Image.Image,
    dest_stem: Path,
    quality: int,
) -> tuple[Path, str, int, int]:
    """Lưu ảnh nén JPEG với `quality` chỉ định (mặc định subsampling chuẩn của JPEG)."""
    if not (1 <= quality <= 100):
        raise ValueError(f"JPEG quality phải nằm trong [1, 100], nhận được {quality}.")
    dest_path = dest_stem.with_suffix(".jpg")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    rgb.save(dest_path, format="JPEG", quality=quality)
    return dest_path, "jpg", rgb.width, rgb.height


def _apply_resize_degradation(
    img: Image.Image,
    dest_stem: Path,
    scale_percent: int,
    preserve_format: str = "jpg",
    base_jpeg_quality: int = 95,
) -> tuple[Path, str, int, int]:
    """Thu nhỏ ảnh theo tỷ lệ `scale_percent`% bằng LANCZOS, giữ định dạng gốc."""
    if not (5 <= scale_percent <= 200):
        raise ValueError(f"scale_percent phải nằm trong [5, 200], nhận được {scale_percent}.")

    rgb = img.convert("RGB")
    scale = scale_percent / 100.0
    # Làm tròn về số chẵn (>= 16) để tương thích tốt với các phép lấy mẫu 2x2 như NPR
    raw_w = max(16, int(round(rgb.width * scale)))
    raw_h = max(16, int(round(rgb.height * scale)))
    new_w = raw_w if raw_w % 2 == 0 else raw_w + 1
    new_h = raw_h if raw_h % 2 == 0 else raw_h + 1

    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    fmt = "png" if preserve_format.lower() == "png" else "jpg"
    dest_path = dest_stem.with_suffix(f".{fmt}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jpg":
        resized.save(dest_path, format="JPEG", quality=base_jpeg_quality, subsampling=0)
    else:
        resized.save(dest_path, format="PNG")

    return dest_path, fmt, new_w, new_h


def _resolve_dataset_root(
    source_root: Path,
    output_dir: Path,
    common_root: Path | None,
) -> tuple[Path, bool]:
    """Xác định `dataset_root` chung cho manifest mới.

    Trả về `(resolved_root, need_copy_originals)`:
    - Nếu `source_root` và `output_dir` nằm chung trong 1 thư mục cha (ví dụ cùng dưới
      `MyDrive/ScamCure/datasets/`), dùng thư mục cha làm `dataset_root` để KHÔNG phải
      copy trùng lặp 2.400 ảnh gốc trên Google Drive.
    - Ngược lại, nếu không có gốc chung thuận tiện, tự động copy ảnh gốc vào
      `output_dir/original/` để `output_dir` trở thành `dataset_root` độc lập.
    """
    src_abs = source_root.resolve()
    out_abs = output_dir.resolve()

    if common_root is not None:
        root_abs = common_root.resolve()
        return root_abs, False

    if src_abs == out_abs:
        return out_abs, False

    if src_abs.parent == out_abs.parent:
        return src_abs.parent, False

    try:
        common = Path(os.path.commonpath([str(src_abs), str(out_abs)]))
        # Chỉ dùng commonpath nếu không quá xa (tối đa 2 cấp cha)
        if len(src_abs.relative_to(common).parts) <= 2 and len(
            out_abs.relative_to(common).parts
        ) <= 2:
            return common, False
    except ValueError:
        pass

    return out_abs, True


def generate_degraded_dataset(
    manifest_in: str | Path,
    source_root: str | Path,
    output_dir: str | Path,
    manifest_out: str | Path,
    jpeg_qualities: Sequence[int] = DEFAULT_JPEG_QUALITIES,
    resize_scales: Sequence[int] = DEFAULT_RESIZE_SCALES,
    target_splits: Sequence[str] = ("val", "test"),
    include_originals: bool = True,
    common_root: str | Path | None = None,
) -> tuple[list[dict[str, Any]], Path, dict[str, Any]]:
    """Sinh các biến thể nén JPEG / resize từ ảnh gốc và xuất manifest mở rộng.

    Trả về `(new_manifest_rows, resolved_dataset_root, audit_report)`.
    """
    src_root = Path(source_root).resolve()
    out_root = Path(output_dir).resolve()
    manifest_out_path = Path(manifest_out)
    explicit_common = Path(common_root) if common_root is not None else None

    input_rows = load_manifest(manifest_in)
    in_errors = validate_manifest(input_rows, dataset_root=src_root)
    if in_errors:
        joined = "\n  - ".join(in_errors[:10])
        raise RuntimeError(
            f"Manifest đầu vào không hợp lệ ({len(in_errors)} lỗi):\n  - {joined}"
        )

    original_rows = [
        r for r in input_rows if str(r["degradation"]).strip().lower() == "original"
    ]
    if not original_rows:
        raise ValueError("Không tìm thấy bản ghi `degradation == 'original'` nào trong manifest.")

    if include_originals:
        dataset_root, copy_originals = _resolve_dataset_root(
            src_root, out_root, explicit_common
        )
    else:
        dataset_root, copy_originals = out_root, False

    splits_set = {s.strip() for s in target_splits if s.strip()}
    output_rows: list[dict[str, Any]] = []

    try:
        from tqdm import tqdm

        iterator = tqdm(original_rows, desc="Generating degradations", unit="img")
    except ModuleNotFoundError:
        iterator = original_rows

    for orig in iterator:
        orig_id = str(orig["image_id"]).strip()
        group_id = str(orig["group_id"]).strip()
        split = str(orig["split"]).strip()
        true_label = int(orig["true_label"])
        generator = str(orig["generator"]).strip()
        orig_fmt = str(orig["format"]).strip().lower()
        orig_rel = Path(str(orig["filepath"]).strip())
        src_img_path = src_root / orig_rel

        if include_originals:
            if copy_originals:
                copied_dest = out_root / "original" / orig_rel
                copied_dest.parent.mkdir(parents=True, exist_ok=True)
                if not copied_dest.exists():
                    shutil.copy2(src_img_path, copied_dest)
                rel_for_manifest = copied_dest.relative_to(dataset_root).as_posix()
            else:
                rel_for_manifest = src_img_path.relative_to(dataset_root).as_posix()

            output_rows.append(
                {
                    "image_id": orig_id,
                    "group_id": group_id,
                    "filepath": rel_for_manifest,
                    "true_label": true_label,
                    "generator": generator,
                    "degradation": "original",
                    "split": split,
                    "format": orig_fmt,
                    "width": int(orig["width"]),
                    "height": int(orig["height"]),
                }
            )

        if split not in splits_set:
            continue

        rel_no_ext = orig_rel.with_suffix("")
        with Image.open(src_img_path) as raw_im:
            base_img = ImageOps.exif_transpose(raw_im).convert("RGB")

            # 1. Biến thể nén JPEG (vd: jpeg_90, jpeg_75, jpeg_50)
            for q in jpeg_qualities:
                deg_name = f"jpeg_{int(q)}"
                dest_stem = out_root / deg_name / rel_no_ext
                saved_path, fmt, w, h = _apply_jpeg_degradation(
                    base_img, dest_stem=dest_stem, quality=int(q)
                )
                output_rows.append(
                    {
                        "image_id": f"{orig_id}__{deg_name}",
                        "group_id": group_id,  # Giữ nguyên group_id chống data leakage
                        "filepath": saved_path.relative_to(dataset_root).as_posix(),
                        "true_label": true_label,
                        "generator": generator,
                        "degradation": deg_name,
                        "split": split,  # Giữ nguyên split của ảnh gốc
                        "format": fmt,
                        "width": w,
                        "height": h,
                    }
                )

            # 2. Biến thể giảm kích thước (vd: resize_50pct)
            for sc in resize_scales:
                deg_name = f"resize_{int(sc)}pct"
                dest_stem = out_root / deg_name / rel_no_ext
                saved_path, fmt, w, h = _apply_resize_degradation(
                    base_img,
                    dest_stem=dest_stem,
                    scale_percent=int(sc),
                    preserve_format=orig_fmt,
                )
                output_rows.append(
                    {
                        "image_id": f"{orig_id}__{deg_name}",
                        "group_id": group_id,
                        "filepath": saved_path.relative_to(dataset_root).as_posix(),
                        "true_label": true_label,
                        "generator": generator,
                        "degradation": deg_name,
                        "split": split,
                        "format": fmt,
                        "width": w,
                        "height": h,
                    }
                )

    out_errors = validate_manifest(output_rows, dataset_root=dataset_root)
    if out_errors:
        joined = "\n  - ".join(out_errors[:10])
        raise RuntimeError(
            f"Manifest sau khi sinh biến thể không đạt kiểm chứng:\n  - {joined}"
        )

    save_manifest(output_rows, manifest_out_path)
    report = audit_format_and_size_bias(output_rows)
    return output_rows, dataset_root, report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Tạo bộ ảnh biến thể nén JPEG & resize bằng Pillow, bảo toàn group_id và split "
            "để kiểm thử độ bền mô hình không gây rò rỉ dữ liệu."
        )
    )
    parser.add_argument(
        "--manifest-in",
        type=Path,
        required=True,
        help="Đường dẫn tới dataset_manifest_v1.csv (chứa ảnh gốc).",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Thư mục gốc chứa ảnh của --manifest-in (vd: .../datasets/curated_v1).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục lưu ảnh biến thể mới sinh ra (vd: .../datasets/degraded_v2).",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        required=True,
        help="Đường dẫn file manifest CSV đầu ra (vd: .../manifests/dataset_manifest_v2_degraded.csv).",
    )
    parser.add_argument(
        "--jpeg-qualities",
        type=int,
        nargs="*",
        default=list(DEFAULT_JPEG_QUALITIES),
        help="Danh sách mức quality nén JPEG cần sinh (mặc định: 90 75 50).",
    )
    parser.add_argument(
        "--resize-scales",
        type=int,
        nargs="*",
        default=list(DEFAULT_RESIZE_SCALES),
        help="Danh sách tỷ lệ phần trăm kích thước cần resize (mặc định: 50 -> resize_50pct).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("val", "test"),
        default=["val", "test"],
        help=(
            "Các split cần sinh thêm biến thể (mặc định: val test). "
            "Có thể truyền `--splits test` nếu chỉ muốn kiểm thử độ bền trên tập test để chạy nhanh hơn."
        ),
    )
    parser.add_argument(
        "--degraded-only",
        action="store_true",
        help="Chỉ ghi các dòng ảnh biến thể vào manifest mới (mặc định gộp cả dòng original).",
    )
    parser.add_argument(
        "--common-root",
        type=Path,
        default=None,
        help="Thư mục gốc chung tùy chọn để tính cột `filepath` tương đối.",
    )
    args = parser.parse_args(argv)

    rows, resolved_root, report = generate_degraded_dataset(
        manifest_in=args.manifest_in,
        source_root=args.source_root,
        output_dir=args.output_dir,
        manifest_out=args.manifest_out,
        jpeg_qualities=args.jpeg_qualities,
        resize_scales=args.resize_scales,
        target_splits=args.splits,
        include_originals=not args.degraded_only,
        common_root=args.common_root,
    )

    print(f"\n[OK] Đã lưu {len(rows)} bản ghi hợp lệ tại: {args.manifest_out}")
    print(f"[INFO] Khi chạy `detectors/run_inference.py` trên manifest này, hãy truyền:")
    print(f"       --dataset-root {resolved_root}")
    print(format_audit_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
