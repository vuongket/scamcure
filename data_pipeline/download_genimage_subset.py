"""Tải tập con (subset) GenImage gọn nhẹ từ Hugging Face (`nebula/GenImage-arrow`).

Thay vì phải tải toàn bộ bộ dữ liệu GenImage (~500 GB), script này chỉ tải đúng
1–2 shard `.arrow` cần thiết ở đầu và cuối mỗi generator trên Hugging Face,
giữ nguyên byte ảnh gốc (.JPEG/.png) để phục vụ bước kiểm tra sai lệch định dạng
(format/size bias audit) trước khi chuẩn hóa bằng `prepare_genimage.py`.

Cấu trúc đầu ra tương thích trực tiếp với `data_pipeline/prepare_genimage.py`:
    <output_dir>/
      ├── stable_diffusion_v1_4/
      │   ├── nature/   (ảnh thật, label=0)
      │   └── ai/       (ảnh AI, label=1)
      ├── biggan/
      ├── midjourney/
      └── wukong/

Cách dùng trên Google Colab:
    python data_pipeline/download_genimage_subset.py \
        --output-dir /content/tmp_raw_genimage \
        --generators stable_diffusion_v1_4 biggan midjourney wukong \
        --max-per-class 350 \
        --seed 42 \
        --clean-cache
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

DEFAULT_REPO_ID = "nebula/GenImage-arrow"
DEFAULT_SPLIT = "test"  # Official GenImage `val` benchmark set

# Ánh xạ tên chuẩn trong dự án `scamcure` -> tên thư mục trên `nebula/GenImage-arrow`
CANONICAL_TO_HF_GENERATOR: dict[str, str] = {
    "stable_diffusion_v1_4": "stable_diffusion_v_1_4",
    "stable_diffusion_v1_5": "stable_diffusion_v_1_5",
    "biggan": "BigGAN",
    "adm": "ADM",
    "midjourney": "Midjourney",
    "wukong": "wukong",
    "glide": "glide",
    "vqdm": "VQDM",
}

# Cho phép người dùng truyền tên chuẩn hoặc tên gốc trên HF đều khớp được
ALIAS_TO_CANONICAL: dict[str, str] = {
    **{k.lower(): k for k in CANONICAL_TO_HF_GENERATOR},
    **{v.lower(): k for k, v in CANONICAL_TO_HF_GENERATOR.items()},
    "sd14": "stable_diffusion_v1_4",
    "sd15": "stable_diffusion_v1_5",
}


def resolve_generator_name(name: str) -> tuple[str, str]:
    """Chuyển tên generator người dùng nhập sang `(canonical_name, hf_dir_name)`."""
    key = name.strip().lower()
    if key not in ALIAS_TO_CANONICAL:
        supported = ", ".join(sorted(CANONICAL_TO_HF_GENERATOR))
        raise ValueError(
            f"Generator '{name}' không được hỗ trợ. Danh sách hợp lệ: {supported}"
        )
    canonical = ALIAS_TO_CANONICAL[key]
    return canonical, CANONICAL_TO_HF_GENERATOR[canonical]


def _extract_image_bytes(raw_val: Any) -> bytes | None:
    """Lấy raw image bytes từ cột `image` của Arrow (hỗ trợ cả binary lẫn struct)."""
    if isinstance(raw_val, (bytes, bytearray, memoryview)):
        return bytes(raw_val)
    if isinstance(raw_val, dict):
        data = raw_val.get("bytes")
        if isinstance(data, (bytes, bytearray, memoryview)):
            return bytes(data)
    return None


def _normalize_ext(image_path: str, img_bytes: bytes) -> str:
    """Xác định đuôi file gốc (.jpg / .png / ...) để bảo toàn đúng định dạng ban đầu."""
    suffix = Path(image_path).suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return ".jpg"
    if suffix in {".png", ".webp", ".bmp"}:
        return suffix
    # Fallback theo header ảnh nếu image_path thiếu đuôi
    with Image.open(io.BytesIO(img_bytes)) as im:
        fmt = (im.format or "JPEG").lower()
    return ".jpg" if fmt == "jpeg" else f".{fmt}"


def _read_arrow_rows(arrow_path: Path) -> list[dict[str, Any]]:
    """Đọc toàn bộ bản ghi từ 1 shard `.arrow` (hỗ trợ cả IPC stream và IPC file)."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    with pa.memory_map(str(arrow_path), "r") as source:
        try:
            table = ipc.open_stream(source).read_all()
        except pa.ArrowInvalid:
            source.seek(0)
            table = ipc.open_file(source).read_all()

    cols = table.column_names
    images = table["image"].to_pylist()
    labels = table["label"].to_pylist()
    paths = (
        table["image_path"].to_pylist()
        if "image_path" in cols
        else [f"row_{i}.jpg" for i in range(len(labels))]
    )

    rows: list[dict[str, Any]] = []
    for img_val, lbl, img_path in zip(images, labels, paths):
        img_bytes = _extract_image_bytes(img_val)
        if not img_bytes:
            continue
        rows.append(
            {
                "image_bytes": img_bytes,
                "label": int(lbl),
                "image_path": str(img_path),
            }
        )
    return rows


def _download_shard(
    repo_id: str,
    rel_path: str,
    cache_dir: Path | None,
) -> Path:
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=rel_path,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    return Path(downloaded)


def _fetch_shard_filenames(
    repo_id: str,
    split: str,
    hf_generator: str,
    cache_dir: Path | None,
) -> list[str]:
    """Đọc `state.json` (~300 byte) để lấy danh sách tên shard `.arrow` theo thứ tự."""
    state_rel = f"data/{split}/{hf_generator}/state.json"
    state_path = _download_shard(repo_id, state_rel, cache_dir=cache_dir)
    state_data = json.loads(state_path.read_text(encoding="utf-8"))
    data_files = state_data.get("_data_files", [])
    shards = [item["filename"] for item in data_files if "filename" in item]
    if not shards:
        raise RuntimeError(f"Không tìm thấy shard `.arrow` trong {state_rel}.")
    return shards


def _build_interleaved_shard_order(num_shards: int) -> list[int]:
    """Tạo thứ tự quét xen kẽ từ đầu và cuối (0, N-1, 1, N-2, ...).

    Trong `nebula/GenImage-arrow`, ảnh thật (`nature`, label=0) thường nằm ở các shard đầu
    và ảnh AI (`ai`, label=1) nằm ở các shard cuối. Quét xen kẽ từ 2 đầu giúp thu đủ
    cả 2 lớp chỉ sau 2 shard thay vì phải tải cả thư mục.
    """
    order: list[int] = []
    left, right = 0, num_shards - 1
    while left <= right:
        order.append(left)
        if right != left:
            order.append(right)
        left += 1
        right -= 1
    return order


def download_generator_subset(
    canonical_name: str,
    hf_generator: str,
    output_dir: Path,
    max_per_class: int,
    seed: int,
    seen_real_hashes: set[str],
    repo_id: str = DEFAULT_REPO_ID,
    split: str = DEFAULT_SPLIT,
    cache_dir: Path | None = None,
    min_ai_shards: int = 1,
) -> dict[str, Any]:
    """Tải và giải nén subset gồm `max_per_class` ảnh thật + AI cho 1 generator."""
    shards = _fetch_shard_filenames(repo_id, split, hf_generator, cache_dir=cache_dir)
    shard_order = _build_interleaved_shard_order(len(shards))

    real_pool: list[tuple[str, bytes, str]] = []  # (sha1, bytes, orig_path)
    ai_pool: list[tuple[str, bytes, str]] = []
    local_real_hashes: set[str] = set()
    seen_ai_hashes: set[str] = set()
    ai_shards_loaded = 0
    shards_downloaded: list[str] = []

    for shard_idx in shard_order:
        if (
            len(real_pool) >= max_per_class
            and len(ai_pool) >= max_per_class
            and ai_shards_loaded >= min_ai_shards
        ):
            break

        shard_name = shards[shard_idx]
        shard_rel = f"data/{split}/{hf_generator}/{shard_name}"
        print(f"  -> Đang tải shard {shard_rel} ({shard_idx + 1}/{len(shards)})...")
        shard_path = _download_shard(repo_id, shard_rel, cache_dir=cache_dir)
        shards_downloaded.append(shard_name)

        rows = _read_arrow_rows(shard_path)
        found_ai_in_shard = False
        for row in rows:
            img_bytes = row["image_bytes"]
            digest = hashlib.sha1(img_bytes).hexdigest()
            if row["label"] == 0:
                if digest not in seen_real_hashes and digest not in local_real_hashes:
                    local_real_hashes.add(digest)
                    real_pool.append((digest, img_bytes, row["image_path"]))
            elif row["label"] == 1:
                found_ai_in_shard = True
                if digest not in seen_ai_hashes:
                    seen_ai_hashes.add(digest)
                    ai_pool.append((digest, img_bytes, row["image_path"]))
        if found_ai_in_shard:
            ai_shards_loaded += 1

    rng = random.Random(seed)
    rng.shuffle(real_pool)
    rng.shuffle(ai_pool)

    # Chọn ảnh thật không trùng lặp toàn cục giữa các generator
    chosen_real: list[tuple[str, bytes, str]] = []
    for digest, img_bytes, orig_path in real_pool:
        if len(chosen_real) >= max_per_class:
            break
        if digest in seen_real_hashes:
            continue
        seen_real_hashes.add(digest)
        chosen_real.append((digest, img_bytes, orig_path))

    chosen_ai = ai_pool[:max_per_class]

    if len(chosen_real) < max_per_class or len(chosen_ai) < max_per_class:
        print(
            f"  [Cảnh báo] {canonical_name}: chỉ thu được "
            f"{len(chosen_real)} ảnh thật và {len(chosen_ai)} ảnh AI "
            f"(mục tiêu {max_per_class}/lớp)."
        )

    nature_dir = output_dir / canonical_name / "nature"
    ai_dir = output_dir / canonical_name / "ai"
    nature_dir.mkdir(parents=True, exist_ok=True)
    ai_dir.mkdir(parents=True, exist_ok=True)

    fmt_counts: dict[str, Counter[str]] = {"real": Counter(), "ai": Counter()}
    widths: dict[str, list[int]] = {"real": [], "ai": []}
    heights: dict[str, list[int]] = {"real": [], "ai": []}

    for cls_key, target_dir, items in (
        ("real", nature_dir, chosen_real),
        ("ai", ai_dir, chosen_ai),
    ):
        saved_count = 0
        for _digest, img_bytes, orig_path in items:
            try:
                with Image.open(io.BytesIO(img_bytes)) as im:
                    w, h = im.size
                    im.load()
            except Exception as exc:  # noqa: BLE001
                print(f"  [Bỏ qua ảnh lỗi] {orig_path}: {exc}")
                continue

            saved_count += 1
            ext = _normalize_ext(orig_path, img_bytes)
            stem = Path(orig_path).stem or f"{cls_key}_{saved_count:05d}"
            # Làm sạch tên file để tránh ký tự lạ và giữ tính dễ truy vết
            safe_stem = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in stem)
            dest = target_dir / f"{saved_count:05d}_{safe_stem}{ext}"
            dest.write_bytes(img_bytes)

            fmt_counts[cls_key][ext.lstrip(".")] += 1
            widths[cls_key].append(w)
            heights[cls_key].append(h)

    return {
        "generator": canonical_name,
        "hf_generator": hf_generator,
        "shards_downloaded": shards_downloaded,
        "total_shards_available": len(shards),
        "real_count": sum(fmt_counts["real"].values()),
        "ai_count": sum(fmt_counts["ai"].values()),
        "raw_format_counts": {
            "real": dict(fmt_counts["real"]),
            "ai": dict(fmt_counts["ai"]),
        },
        "raw_median_size": {
            "real": {
                "width": float(statistics.median(widths["real"])) if widths["real"] else 0.0,
                "height": float(statistics.median(heights["real"])) if heights["real"] else 0.0,
            },
            "ai": {
                "width": float(statistics.median(widths["ai"])) if widths["ai"] else 0.0,
                "height": float(statistics.median(heights["ai"])) if heights["ai"] else 0.0,
            },
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Tải tập con GenImage gọn nhẹ từ Hugging Face (`nebula/GenImage-arrow`) "
            "theo từng generator để chuẩn bị đầu vào cho `prepare_genimage.py`."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục lưu ảnh gốc theo cấu trúc <gen>/{nature,ai} (vd: /content/tmp_raw_genimage).",
    )
    parser.add_argument(
        "--generators",
        nargs="+",
        default=["stable_diffusion_v1_4", "biggan", "midjourney", "wukong"],
        help=(
            "Danh sách generator cần tải "
            "(mặc định: stable_diffusion_v1_4 biggan midjourney wukong)."
        ),
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=350,
        help=(
            "Số ảnh thật và ảnh AI tối đa cần trích xuất cho mỗi generator "
            "(khuyên lấy dư nhẹ ~350 nếu `prepare_genimage.py` lấy 300; mặc định: 350)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed cố định để tái lập kết quả (mặc định: 42).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face dataset repo ID (mặc định: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_SPLIT,
        help=f"Tên thư mục split trên repo HF (mặc định: {DEFAULT_SPLIT}).",
    )
    parser.add_argument(
        "--min-ai-shards",
        type=int,
        default=1,
        help=(
            "Số shard AI tối thiểu sẽ đọc mỗi generator (tăng lên 2 nếu muốn tăng "
            "độ đa dạng lớp ImageNet của ảnh AI; mặc định: 1)."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Thư mục cache tạm của Hugging Face (vd: /content/hf_cache).",
    )
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="Xóa `--cache-dir` sau khi tải xong để tiết kiệm dung lượng đĩa Colab.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn để lưu thống kê định dạng/kích thước gốc trước chuẩn hóa.",
    )
    args = parser.parse_args(argv)

    if args.max_per_class <= 0:
        raise ValueError("--max-per-class phải là số nguyên dương.")

    resolved_gens = [resolve_generator_name(g) for g in args.generators]
    cache_dir = args.cache_dir
    if args.clean_cache and cache_dir is None:
        cache_dir = args.output_dir.parent / "_hf_genimage_cache"

    seen_real_hashes: set[str] = set()
    summaries: list[dict[str, Any]] = []

    print(
        f"[INFO] Bắt đầu tải subset GenImage từ `{args.repo_id}` (split={args.split}), "
        f"mục tiêu {args.max_per_class} ảnh/lớp cho {len(resolved_gens)} generator."
    )
    for idx, (canonical_name, hf_gen) in enumerate(resolved_gens):
        print(f"\n[{idx + 1}/{len(resolved_gens)}] Generator: {canonical_name} (HF: {hf_gen})")
        summary = download_generator_subset(
            canonical_name=canonical_name,
            hf_generator=hf_gen,
            output_dir=args.output_dir,
            max_per_class=args.max_per_class,
            seed=args.seed + idx,
            seen_real_hashes=seen_real_hashes,
            repo_id=args.repo_id,
            split=args.split,
            cache_dir=cache_dir,
            min_ai_shards=max(1, args.min_ai_shards),
        )
        summaries.append(summary)
        print(
            f"  [OK] {canonical_name}: real={summary['real_count']}, ai={summary['ai_count']} | "
            f"raw_fmt={summary['raw_format_counts']} | "
            f"raw_median_size={summary['raw_median_size']}"
        )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(summaries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n[OK] Đã lưu thống kê ảnh gốc (trước chuẩn hóa) tại: {args.summary_json}")

    if args.clean_cache and cache_dir is not None and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"[OK] Đã dọn cache tạm: {cache_dir}")

    print(f"\n[DONE] Dữ liệu gốc đã sẵn sàng tại: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
