"""Tự động quét thư mục `datasets/modern_raw_v1/` và điền sẵn `modern_sources_metadata.csv`.

Giúp Kiệt và các thành viên nhóm KHÔNG phải ngồi gõ tay từng tên file vào CSV:
- Chỉ cần kéo thả ảnh vào các thư mục con trên Google Drive:
  + `modern_raw_v1/real/`    -> `true_label=0`, `generator="real"`
  + `modern_raw_v1/chatgpt/` -> `true_label=1`, `generator="gpt_image_1"`, version mặc định `OpenAI ChatGPT (GPT-4o / GPT-Image-1)`
  + `modern_raw_v1/gemini/`  -> `true_label=1`, `generator="gemini_imagen_3"`, version mặc định `Google Gemini (Imagen 3)`
  + Hoặc bất kỳ thư mục con nào khác (`modern_raw_v1/<ten_nguon>/`, vd: `dalle3/`, `flux1/`, `midjourney_v6/`).
- Bảo toàn 100% các dòng mà thành viên đã tự điền/chỉnh sửa thủ công trước đó trong `modern_sources_metadata.csv`
  (ví dụ câu prompt chi tiết hoặc tên máy ảnh), chỉ tự động đăng ký thêm các file ảnh mới vừa bỏ vào thư mục!
- Nếu trong cùng thư mục có file `.txt` trùng tên ảnh (vd `gpt_01.png` đi kèm `gpt_01.txt`), script tự đọc
  nội dung file `.txt` làm cột `prompt_or_context`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

PROVENANCE_HEADERS = [
    "raw_filepath",
    "true_label",
    "source_platform",
    "generator",
    "model_version",
    "created_date",
    "prompt_or_context",
    "collector",
    "license_or_permission",
]

PRESET_FOLDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "real": {
        "true_label": 0,
        "source_platform": "verified_camera_or_cc",
        "generator": "real",
        "model_version": "Real Camera / Unedited Verified Photo",
        "default_context": "Anh chup goc doi chung khong qua chinh sua AI",
        "license": "team_own_photo_or_cc_verified_research",
    },
    "chatgpt": {
        "true_label": 1,
        "source_platform": "chatgpt_web",
        "generator": "gpt_image_1",
        "model_version": "OpenAI ChatGPT (GPT-4o / GPT-Image-1)",
        "default_context": "Team generated image on ChatGPT web interface",
        "license": "team_generated_for_noncommercial_research",
    },
    "gemini": {
        "true_label": 1,
        "source_platform": "gemini_web",
        "generator": "gemini_imagen_3",
        "model_version": "Google Gemini (Imagen 3)",
        "default_context": "Team generated image on Google Gemini web interface",
        "license": "team_generated_for_noncommercial_research",
    },
    "dalle3": {
        "true_label": 1,
        "source_platform": "bing_or_openai_dalle3",
        "generator": "dalle_3",
        "model_version": "OpenAI DALL-E 3",
        "default_context": "Team generated image via DALL-E 3",
        "license": "team_generated_for_noncommercial_research",
    },
    "flux": {
        "true_label": 1,
        "source_platform": "flux_generator",
        "generator": "flux_1",
        "model_version": "Black Forest Labs FLUX.1",
        "default_context": "Team generated image via FLUX.1",
        "license": "team_generated_for_noncommercial_research",
    },
}


def _extract_image_date(img_path: Path) -> str:
    """Ưu tiên đọc ngày chụp gốc từ EXIF (36867 DateTimeOriginal), fallback sang ngày tạo/sửa file."""
    try:
        with Image.open(img_path) as im:
            exif = im.getexif()
            if exif:
                for tag_id in (36867, 306):
                    raw_dt = exif.get(tag_id)
                    if isinstance(raw_dt, str) and len(raw_dt) >= 10:
                        candidate = raw_dt[:10].replace(":", "-")
                        if re.match(r"^\d{4}-\d{2}-\d{2}$", candidate):
                            return candidate
    except Exception:  # noqa: BLE001
        pass
    mtime = dt.datetime.fromtimestamp(img_path.stat().st_mtime)
    return mtime.strftime("%Y-%m-%d")


def auto_register_modern_folder(
    raw_root: Path,
    metadata_csv: Path,
    chatgpt_version: str | None = None,
    gemini_version: str | None = None,
    default_collector: str = "Team_ScamCure",
) -> dict[str, int]:
    """Quét toàn bộ thư mục con trong `raw_root` và cập nhật `metadata_csv` không ghi đè dòng cũ."""
    if not raw_root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu nguồn mới: {raw_root}")

    existing_by_rel: dict[str, dict[str, Any]] = {}
    if metadata_csv.exists():
        with metadata_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                for row in reader:
                    rel = str(row.get("raw_filepath", "") or "").strip()
                    if not rel or rel.startswith("#"):
                        continue
                    existing_by_rel[rel.replace("\\", "/")] = dict(row)

    kept_existing = 0
    newly_added = 0
    skipped_corrupted: list[str] = []
    all_rows: list[dict[str, Any]] = []

    subdirs = sorted([d for d in raw_root.iterdir() if d.is_dir()])
    for sub in subdirs:
        folder_key = sub.name.strip().lower()
        preset = dict(
            PRESET_FOLDER_DEFAULTS.get(
                folder_key,
                {
                    "true_label": 1,
                    "source_platform": f"{folder_key}_source",
                    "generator": re.sub(r"[^a-z0-9]+", "_", folder_key).strip("_") or "custom_ai",
                    "model_version": f"{sub.name} (verified team test source)",
                    "default_context": f"Team test sample from {sub.name}",
                    "license": "team_generated_for_noncommercial_research",
                },
            )
        )
        if folder_key == "chatgpt" and chatgpt_version:
            preset["model_version"] = chatgpt_version
        if folder_key == "gemini" and gemini_version:
            preset["model_version"] = gemini_version

        img_files = sorted(
            p
            for p in sub.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_p in img_files:
            rel_posix = img_p.relative_to(raw_root).as_posix()
            # Kiểm tra nhanh ảnh đọc được bằng PIL để tự bỏ qua file hỏng/0-byte
            try:
                with Image.open(img_p) as im:
                    im.load()
            except Exception:
                skipped_corrupted.append(rel_posix)
                continue

            if rel_posix in existing_by_rel:
                all_rows.append(existing_by_rel[rel_posix])
                kept_existing += 1
                continue

            sidecar_txt = img_p.with_suffix(".txt")
            if sidecar_txt.is_file():
                prompt_text = sidecar_txt.read_text(encoding="utf-8", errors="ignore").strip()
                prompt_text = " ".join(prompt_text.split())
            else:
                stem_hint = img_p.stem.replace("_", " ").replace("-", " ").strip()
                prompt_text = f"{preset['default_context']} (file: {stem_hint})"

            all_rows.append(
                {
                    "raw_filepath": rel_posix,
                    "true_label": preset["true_label"],
                    "source_platform": preset["source_platform"],
                    "generator": preset["generator"],
                    "model_version": preset["model_version"],
                    "created_date": _extract_image_date(img_p),
                    "prompt_or_context": prompt_text,
                    "collector": default_collector,
                    "license_or_permission": preset["license"],
                }
            )
            newly_added += 1

    metadata_csv.parent.mkdir(parents=True, exist_ok=True)
    with metadata_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PROVENANCE_HEADERS)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r.get(k, "") for k in PROVENANCE_HEADERS})

    if skipped_corrupted:
        print(
            f"[CẢNH BÁO] Đã tự động bỏ qua {len(skipped_corrupted)} file ảnh hỏng/không đọc được: "
            + ", ".join(skipped_corrupted[:10])
        )

    return {
        "total_registered": len(all_rows),
        "kept_existing": kept_existing,
        "newly_added": newly_added,
        "skipped_corrupted": len(skipped_corrupted),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tự động quét thư mục ảnh nguồn mới (real/, chatgpt/, gemini/...) và cập nhật modern_sources_metadata.csv."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Thư mục gốc chứa các thư mục con real/, chatgpt/, gemini/...",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        required=True,
        help="Đường dẫn file modern_sources_metadata.csv cần tạo/cập nhật.",
    )
    parser.add_argument(
        "--chatgpt-version",
        type=str,
        default=None,
        help="Ghi đè chuỗi model_version cho thư mục chatgpt/ (mặc định: 'OpenAI ChatGPT (GPT-4o / GPT-Image-1)').",
    )
    parser.add_argument(
        "--gemini-version",
        type=str,
        default=None,
        help="Ghi đè chuỗi model_version cho thư mục gemini/ (mặc định: 'Google Gemini (Imagen 3)').",
    )
    parser.add_argument(
        "--collector",
        type=str,
        default="Team_ScamCure",
        help="Tên người thu thập mặc định cho các file mới đăng ký.",
    )
    args = parser.parse_args(argv)

    stats = auto_register_modern_folder(
        raw_root=args.raw_root,
        metadata_csv=args.metadata_csv,
        chatgpt_version=args.chatgpt_version,
        gemini_version=args.gemini_version,
        default_collector=args.collector,
    )
    print(
        f"[OK] Đã đồng bộ metadata tại '{args.metadata_csv}': "
        f"tổng={stats['total_registered']} ảnh (giữ nguyên={stats['kept_existing']}, thêm mới={stats['newly_added']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
