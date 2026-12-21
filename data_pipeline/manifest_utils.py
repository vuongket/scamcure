"""Tiện ích đọc, ghi, kiểm chứng và kiểm tra sai lệch cho dataset manifest.

Mọi manifest của dự án `scamcure` đều tuân thủ đúng 10 cột chuẩn
`MANIFEST_COLUMNS` định nghĩa trong `contracts.py`.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from contracts import MANIFEST_COLUMNS
except ModuleNotFoundError:  # Cho phép chạy trực tiếp file script từ thư mục khác
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import MANIFEST_COLUMNS

VALID_LABELS = {0, 1}
VALID_SPLITS = {"dev", "val", "test"}
REAL_GENERATOR_NAME = "real"
REQUIRED_STR_COLUMNS = (
    "image_id",
    "group_id",
    "filepath",
    "generator",
    "degradation",
    "split",
    "format",
)
INT_COLUMNS = ("true_label", "width", "height")


def _normalize_format(fmt: str) -> str:
    cleaned = fmt.strip().lower().lstrip(".")
    if cleaned == "jpeg":
        return "jpg"
    return cleaned


def load_manifest(csv_path: str | Path) -> list[dict[str, Any]]:
    """Đọc file manifest CSV và ép kiểu các cột số nguyên."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file manifest: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"File manifest rỗng hoặc thiếu dòng tiêu đề: {path}")

        fieldnames = [name.strip() for name in reader.fieldnames]
        if fieldnames != MANIFEST_COLUMNS:
            missing = [col for col in MANIFEST_COLUMNS if col not in fieldnames]
            extra = [col for col in fieldnames if col not in MANIFEST_COLUMNS]
            raise ValueError(
                "Tiêu đề cột manifest không khớp MANIFEST_COLUMNS. "
                f"Thiếu: {missing}; Thừa: {extra}; Thứ tự hiện tại: {fieldnames}"
            )

        rows: list[dict[str, Any]] = []
        for idx, raw_row in enumerate(reader, start=2):
            row: dict[str, Any] = {}
            for col in MANIFEST_COLUMNS:
                val = raw_row.get(col)
                if val is None:
                    raise ValueError(f"Dòng {idx}: thiếu giá trị ở cột '{col}'.")
                text = val.strip()
                if col in INT_COLUMNS:
                    try:
                        row[col] = int(text)
                    except ValueError as exc:
                        raise ValueError(
                            f"Dòng {idx}: cột '{col}' phải là số nguyên, nhận được '{text}'."
                        ) from exc
                elif col == "format":
                    row[col] = _normalize_format(text)
                else:
                    row[col] = text
            rows.append(row)

    return rows


def save_manifest(rows: Sequence[Mapping[str, Any]], csv_path: str | Path) -> Path:
    """Ghi danh sách dòng manifest ra file CSV theo đúng thứ tự MANIFEST_COLUMNS."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            missing = [col for col in MANIFEST_COLUMNS if col not in row]
            if missing:
                raise ValueError(f"Bản ghi #{idx} thiếu cột bắt buộc: {missing}")
            out_row = {col: row[col] for col in MANIFEST_COLUMNS}
            out_row["format"] = _normalize_format(str(out_row["format"]))
            writer.writerow(out_row)

    return path


def validate_manifest(
    rows: Sequence[Mapping[str, Any]],
    dataset_root: str | Path | None = None,
    require_both_splits: bool = False,
    enforce_disjoint_generators: bool = True,
) -> list[str]:
    """Kiểm tra tự động toàn bộ quy tắc hợp đồng và chống rò rỉ dữ liệu.

    Trả về danh sách lỗi (danh sách rỗng nghĩa là hợp lệ hoàn toàn).
    """
    errors: list[str] = []
    if not rows:
        return ["Manifest không có bản ghi nào."]

    seen_image_ids: set[str] = set()
    group_splits: dict[str, set[str]] = defaultdict(set)
    group_labels: dict[str, set[int]] = defaultdict(set)
    group_generators: dict[str, set[str]] = defaultdict(set)
    split_ai_generators: dict[str, set[str]] = defaultdict(set)
    splits_present: set[str] = set()

    root_path = Path(dataset_root) if dataset_root is not None else None

    for idx, row in enumerate(rows, start=1):
        missing_cols = [col for col in MANIFEST_COLUMNS if col not in row]
        if missing_cols:
            errors.append(f"Dòng #{idx}: thiếu cột {missing_cols}.")
            continue

        for col in REQUIRED_STR_COLUMNS:
            val = str(row[col]).strip()
            if not val:
                errors.append(f"Dòng #{idx}: cột '{col}' bị rỗng.")

        image_id = str(row["image_id"]).strip()
        if image_id in seen_image_ids:
            errors.append(f"Dòng #{idx}: trùng image_id '{image_id}'.")
        else:
            seen_image_ids.add(image_id)

        try:
            true_label = int(row["true_label"])
        except (TypeError, ValueError):
            errors.append(f"Dòng #{idx} ({image_id}): true_label không phải số nguyên.")
            continue

        if true_label not in VALID_LABELS:
            errors.append(
                f"Dòng #{idx} ({image_id}): true_label phải là 0 hoặc 1, nhận được {true_label}."
            )

        split = str(row["split"]).strip()
        if split not in VALID_SPLITS:
            errors.append(
                f"Dòng #{idx} ({image_id}): split phải thuộc {sorted(VALID_SPLITS)}, nhận được '{split}'."
            )
        else:
            splits_present.add(split)

        for dim_col in ("width", "height"):
            try:
                dim_val = int(row[dim_col])
                if dim_val <= 0:
                    errors.append(
                        f"Dòng #{idx} ({image_id}): {dim_col} phải > 0, nhận được {dim_val}."
                    )
            except (TypeError, ValueError):
                errors.append(f"Dòng #{idx} ({image_id}): {dim_col} không phải số nguyên.")

        generator = str(row["generator"]).strip()
        if true_label == 0 and generator != REAL_GENERATOR_NAME:
            errors.append(
                f"Dòng #{idx} ({image_id}): ảnh thật (true_label=0) phải có generator='real', "
                f"nhận được '{generator}'."
            )
        if true_label == 1 and generator == REAL_GENERATOR_NAME:
            errors.append(
                f"Dòng #{idx} ({image_id}): ảnh AI (true_label=1) không được có generator='real'."
            )

        group_id = str(row["group_id"]).strip()
        group_splits[group_id].add(split)
        group_labels[group_id].add(true_label)
        group_generators[group_id].add(generator)

        if true_label == 1 and split in VALID_SPLITS:
            split_ai_generators[split].add(generator)

        if root_path is not None:
            rel_path = str(row["filepath"]).strip()
            full_path = root_path / rel_path
            if not full_path.exists():
                errors.append(
                    f"Dòng #{idx} ({image_id}): không tìm thấy file ảnh '{full_path}'."
                )

    # Kiểm tra rò rỉ theo group_id (ảnh gốc và biến thể nén/resize phải cùng split)
    for group_id, sp_set in sorted(group_splits.items()):
        if len(sp_set) > 1:
            errors.append(
                f"Rò rỉ group_id '{group_id}': xuất hiện ở nhiều split {sorted(sp_set)}."
            )
    for group_id, lbl_set in sorted(group_labels.items()):
        if len(lbl_set) > 1:
            errors.append(
                f"Không nhất quán group_id '{group_id}': có nhiều true_label {sorted(lbl_set)}."
            )
    for group_id, gen_set in sorted(group_generators.items()):
        if len(gen_set) > 1:
            errors.append(
                f"Không nhất quán group_id '{group_id}': có nhiều generator {sorted(gen_set)}."
            )

    # Kiểm tra rò rỉ generator giữa val và test (mặc định bật cho bài toán cross-generator GenImage;
    # có thể tắt có kiểm soát khi đánh giá bộ đa nguồn chia theo group_id dev/val/test)
    if enforce_disjoint_generators:
        leaked_generators = split_ai_generators["val"] & split_ai_generators["test"]
        if leaked_generators:
            errors.append(
                "Rò rỉ generator giữa val và test: các generator AI sau xuất hiện ở cả hai tập "
                f"{sorted(leaked_generators)}. Hãy chia split theo generator hoặc truyền "
                "--allow-shared-generators khi dùng bộ đa nguồn chia theo group_id."
            )

    if require_both_splits:
        missing_splits = {"val", "test"} - splits_present
        if missing_splits:
            errors.append(f"Manifest thiếu split bắt buộc: {sorted(missing_splits)}.")

    return errors


def _summarize_dims(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "median": 0.0, "max": 0}
    return {
        "min": min(values),
        "median": float(statistics.median(values)),
        "max": max(values),
    }


def audit_format_and_size_bias(
    rows: Sequence[Mapping[str, Any]],
    format_skew_threshold: float = 0.25,
    median_size_ratio_threshold: float = 1.5,
) -> dict[str, Any]:
    """Thống kê phân bố format (jpg/png) và kích thước (width/height) giữa ảnh thật vs ảnh AI.

    Giúp phát hiện sớm nguy cơ mô hình học mẹo theo đuôi file hoặc độ phân giải.
    """
    class_names = {0: "real", 1: "ai"}
    format_counts: dict[str, Counter[str]] = {"real": Counter(), "ai": Counter()}
    widths: dict[str, list[int]] = {"real": [], "ai": []}
    heights: dict[str, list[int]] = {"real": [], "ai": []}
    resolutions: dict[str, Counter[str]] = {"real": Counter(), "ai": Counter()}
    split_counts: Counter[str] = Counter()
    generator_counts: dict[str, Counter[str]] = defaultdict(Counter)
    degradation_counts: Counter[str] = Counter()

    for row in rows:
        lbl = int(row["true_label"])
        cls = class_names.get(lbl, f"unknown_{lbl}")
        fmt = _normalize_format(str(row["format"]))
        w = int(row["width"])
        h = int(row["height"])
        split = str(row["split"]).strip()
        gen = str(row["generator"]).strip()
        deg = str(row["degradation"]).strip()

        format_counts[cls][fmt] += 1
        widths[cls].append(w)
        heights[cls].append(h)
        resolutions[cls][f"{w}x{h}"] += 1
        split_counts[split] += 1
        generator_counts[split][gen] += 1
        degradation_counts[deg] += 1

    format_ratios: dict[str, dict[str, float]] = {}
    for cls in ("real", "ai"):
        total = sum(format_counts[cls].values())
        format_ratios[cls] = {
            fmt: round(cnt / total, 4) for fmt, cnt in sorted(format_counts[cls].items())
        } if total > 0 else {}

    warnings: list[str] = []
    all_formats = set(format_ratios["real"]) | set(format_ratios["ai"])
    max_format_skew = 0.0
    skew_details: list[str] = []
    if format_ratios["real"] and format_ratios["ai"]:
        for fmt in sorted(all_formats):
            r_ratio = format_ratios["real"].get(fmt, 0.0)
            a_ratio = format_ratios["ai"].get(fmt, 0.0)
            diff = abs(r_ratio - a_ratio)
            if diff > max_format_skew:
                max_format_skew = diff
            if diff >= format_skew_threshold:
                skew_details.append(
                    f"'{fmt}' (ảnh thật: {r_ratio:.1%}, ảnh AI: {a_ratio:.1%}, lệch {diff:.1%})"
                )

    if skew_details:
        warnings.append(
            "CẢNH BÁO SAI LỆCH ĐỊNH DẠNG (format bias): "
            + "; ".join(skew_details)
            + ". Khuyến nghị cân bằng định dạng (ví dụ chạy prepare_genimage.py với "
            "--harmonize-format jpg --jpeg-quality 95) trước khi đánh giá."
        )

    width_stats = {cls: _summarize_dims(widths[cls]) for cls in ("real", "ai")}
    height_stats = {cls: _summarize_dims(heights[cls]) for cls in ("real", "ai")}

    for axis_name, stats in (("width", width_stats), ("height", height_stats)):
        m_real = stats["real"]["median"]
        m_ai = stats["ai"]["median"]
        if m_real > 0 and m_ai > 0:
            ratio = max(m_real, m_ai) / min(m_real, m_ai)
            if ratio >= median_size_ratio_threshold:
                warnings.append(
                    f"CẢNH BÁO SAI LỆCH KÍCH THƯỚC ({axis_name}): trung vị ảnh thật = {m_real:.0f}px, "
                    f"ảnh AI = {m_ai:.0f}px (chênh {ratio:.2f}x). Cân nhắc chuẩn hóa kích thước bằng "
                    "--harmonize-size."
                )

    return {
        "total_rows": len(rows),
        "split_counts": dict(split_counts),
        "generator_counts_by_split": {
            sp: dict(sorted(cnt.items())) for sp, cnt in sorted(generator_counts.items())
        },
        "degradation_counts": dict(sorted(degradation_counts.items())),
        "format_counts": {cls: dict(sorted(format_counts[cls].items())) for cls in ("real", "ai")},
        "format_ratios": format_ratios,
        "max_format_skew": round(max_format_skew, 4),
        "width_stats": width_stats,
        "height_stats": height_stats,
        "top_resolutions": {
            cls: resolutions[cls].most_common(5) for cls in ("real", "ai")
        },
        "warnings": warnings,
    }


def format_audit_report(report: Mapping[str, Any]) -> str:
    """Định dạng báo cáo kiểm tra phân bố dữ liệu dễ đọc cho terminal/Colab."""
    lines = [
        "=== BÁO CÁO KIỂM TRA MANIFEST & PHÂN BỐ DỮ LIỆU ===",
        f"Tổng số dòng: {report['total_rows']}",
        f"Phân bổ split: {report['split_counts']}",
        f"Phân bổ degradation: {report['degradation_counts']}",
        "Phân bổ generator theo split:",
    ]
    for split, gens in report["generator_counts_by_split"].items():
        lines.append(f"  - {split}: {gens}")

    lines.append("Phân bố định dạng (format):")
    for cls, label in (("real", "Ảnh thật (0)"), ("ai", "Ảnh AI (1)")):
        lines.append(
            f"  - {label}: số lượng={report['format_counts'][cls]}, "
            f"tỷ lệ={report['format_ratios'][cls]}"
        )

    lines.append("Thống kê kích thước (px):")
    for cls, label in (("real", "Ảnh thật (0)"), ("ai", "Ảnh AI (1)")):
        w = report["width_stats"][cls]
        h = report["height_stats"][cls]
        top_res = report["top_resolutions"][cls]
        lines.append(
            f"  - {label}: width(min={w['min']}, median={w['median']:.0f}, max={w['max']}), "
            f"height(min={h['min']}, median={h['median']:.0f}, max={h['max']}), "
            f"top_res={top_res}"
        )

    if report["warnings"]:
        lines.append("Cảnh báo sai lệch:")
        for w_msg in report["warnings"]:
            lines.append(f"  [!] {w_msg}")
    else:
        lines.append("Kiểm tra sai lệch định dạng & kích thước: ỔN ĐỊNH (không phát hiện lệch nghiêm trọng).")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kiểm tra tính hợp lệ và sai lệch format/kích thước của file dataset_manifest.csv."
    )
    parser.add_argument("manifest_csv", type=Path, help="Đường dẫn tới file manifest CSV.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Thư mục gốc chứa ảnh (nếu truyền vào sẽ kiểm tra mọi filepath có tồn tại không).",
    )
    parser.add_argument(
        "--require-both-splits",
        action="store_true",
        help="Bắt buộc manifest phải có cả hai tập val và test.",
    )
    args = parser.parse_args(argv)

    rows = load_manifest(args.manifest_csv)
    errors = validate_manifest(
        rows,
        dataset_root=args.dataset_root,
        require_both_splits=args.require_both_splits,
    )
    report = audit_format_and_size_bias(rows)
    print(format_audit_report(report))

    if errors:
        print("\n=== LỖI KIỂM CHỨNG MANIFEST ===")
        for err in errors:
            print(f"  [ERROR] {err}")
        return 1

    print("\n[OK] Manifest hợp lệ hoàn toàn (đủ 10 cột, không rò rỉ group_id/generator).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
