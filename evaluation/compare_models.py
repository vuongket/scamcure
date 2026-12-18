"""Đối chiếu trực tiếp `UFD` vs `NPR` trên cùng tập `test` theo bảng phân loại 4 nhóm.

Bốn nhóm đối chiếu chuẩn:
1. `1_both_correct`          — (1) Cùng đúng
2. `2_both_wrong`            — (2) Cùng sai (hoặc chưa kết luận đúng)
3. `3_ufd_correct_npr_wrong` — (3) UFD đúng / NPR sai
4. `4_npr_correct_ufd_wrong` — (4) NPR đúng / UFD sai

Ngoài thống kê tổng thể và tách lớp theo `generator` / `degradation`, script xuất sẵn:
- Danh sách toàn bộ các ca có ít nhất 1 mô hình sai (`error_cases_all_<split>.csv`).
- Danh sách 20 mẫu lỗi tiêu biểu, phân tầng đa dạng giữa 3 nhóm lỗi (2, 3, 4), ưu tiên các ca
  sai dứt khoát (hard False Positive / False Negative) để phục vụ trực tiếp phần phân tích lỗi
  15–20 ảnh trong báo cáo Mốc 3 (`representative_errors_top20_<split>.csv`).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from contracts import (
        DEFAULT_THRESHOLDS_PATH,
        classify_with_uncertainty,
        load_thresholds,
    )
    from data_pipeline.manifest_utils import load_manifest
    from evaluation.metrics import (
        VERDICT_AI,
        VERDICT_REAL,
        VERDICT_UNCERTAIN,
        join_manifest_and_predictions,
    )
    from evaluation.threshold_tuning import load_predictions_csv
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import (
        DEFAULT_THRESHOLDS_PATH,
        classify_with_uncertainty,
        load_thresholds,
    )
    from data_pipeline.manifest_utils import load_manifest
    from evaluation.metrics import (
        VERDICT_AI,
        VERDICT_REAL,
        VERDICT_UNCERTAIN,
        join_manifest_and_predictions,
    )
    from evaluation.threshold_tuning import load_predictions_csv

GROUP_KEYS = (
    "1_both_correct",
    "2_both_wrong",
    "3_ufd_correct_npr_wrong",
    "4_npr_correct_ufd_wrong",
)

GROUP_LABELS = {
    "1_both_correct": "(1) Cùng đúng",
    "2_both_wrong": "(2) Cùng sai",
    "3_ufd_correct_npr_wrong": "(3) UFD đúng / NPR sai",
    "4_npr_correct_ufd_wrong": "(4) NPR đúng / UFD sai",
}

ERROR_CSV_COLUMNS = [
    "group",
    "group_label",
    "image_id",
    "group_id",
    "filepath",
    "generator",
    "degradation",
    "true_label",
    "true_verdict",
    "ufd_score",
    "ufd_verdict",
    "ufd_outcome",
    "npr_score",
    "npr_verdict",
    "npr_outcome",
    "agreement",
    "is_hard_error",
]


def _classify_outcome(true_label: int, verdict: str) -> str:
    if verdict == VERDICT_UNCERTAIN:
        return "abstained"
    if true_label == 1:
        return "correct" if verdict == VERDICT_AI else "false_negative"
    return "correct" if verdict == VERDICT_REAL else "false_positive"


def _assign_four_group(ufd_correct: bool, npr_correct: bool) -> str:
    if ufd_correct and npr_correct:
        return "1_both_correct"
    if (not ufd_correct) and (not npr_correct):
        return "2_both_wrong"
    if ufd_correct and (not npr_correct):
        return "3_ufd_correct_npr_wrong"
    return "4_npr_correct_ufd_wrong"


def _error_severity(
    record: Mapping[str, Any],
    thresholds: Mapping[str, tuple[float, float]],
) -> tuple[int, float]:
    """Xếp hạng độ nghiêm trọng của lỗi để chọn mẫu tiêu biểu dễ phân tích.

    Ưu tiên:
    1. Lỗi cứng (hard FP / hard FN, không rơi vào vùng lưỡng lự) lên trước (`priority=1`).
    2. Khoảng cách điểm vượt qua ngưỡng sai càng xa càng đáng chú ý.
    """
    hard = 1 if record["is_hard_error"] else 0
    true_lbl = int(record["true_label"])

    margin = 0.0
    for prefix, model_key in (("ufd", "UFD"), ("npr", "NPR")):
        outcome = record[f"{prefix}_outcome"]
        score = float(record[f"{prefix}_score"])
        low_t, high_t = thresholds[model_key]
        if outcome == "false_positive":
            margin += max(0.0, score - high_t)
        elif outcome == "false_negative":
            margin += max(0.0, low_t - score)
        elif outcome == "abstained":
            # Nếu lưỡng lự, lấy độ lệch về phía nhãn ngược lại
            margin += (1.0 - score) * 0.1 if true_lbl == 1 else score * 0.1

    return (hard, round(margin, 6))


def select_representative_errors(
    error_rows: Sequence[dict[str, Any]],
    thresholds: Mapping[str, tuple[float, float]],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Chọn `top_k` mẫu lỗi tiêu biểu, rải đều qua 3 nhóm lỗi (2, 3, 4) và nhiều generator/degradation."""
    if not error_rows or top_k <= 0:
        return []

    error_groups = (
        "2_both_wrong",
        "3_ufd_correct_npr_wrong",
        "4_npr_correct_ufd_wrong",
    )
    # Ưu tiên ảnh gốc (original) và lỗi cứng lên đầu mỗi bucket (group, generator, degradation)
    buckets: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = {
        g: defaultdict(list) for g in error_groups
    }
    for row in error_rows:
        grp = row["group"]
        if grp not in buckets:
            continue
        key = (str(row["generator"]), str(row["degradation"]))
        buckets[grp][key].append(row)

    for grp in error_groups:
        for key in buckets[grp]:
            buckets[grp][key].sort(
                key=lambda r: _error_severity(r, thresholds),
                reverse=True,
            )

    selected: list[dict[str, Any]] = []
    seen_group_ids: set[str] = set()

    # Phân bổ đều giữa 3 nhóm lỗi (ví dụ 20 mẫu -> ~7, 7, 6)
    quotas = {
        "2_both_wrong": top_k // 3 + (1 if top_k % 3 >= 1 else 0),
        "3_ufd_correct_npr_wrong": top_k // 3 + (1 if top_k % 3 >= 2 else 0),
        "4_npr_correct_ufd_wrong": top_k // 3,
    }

    for grp in error_groups:
        target_q = quotas[grp]
        if target_q <= 0 or not buckets[grp]:
            continue
        # Sắp xếp key sao cho `original` được lấy trước rồi đến các mức biến thể
        ordered_keys = sorted(
            buckets[grp].keys(),
            key=lambda kd: (0 if kd[1] == "original" else 1, kd[0], kd[1]),
        )
        picked_in_grp = 0
        made_progress = True
        while picked_in_grp < target_q and made_progress:
            made_progress = False
            for kd in ordered_keys:
                if picked_in_grp >= target_q:
                    break
                candidates = buckets[grp][kd]
                while candidates:
                    cand = candidates.pop(0)
                    # Ưu tiên mỗi ảnh gốc (`group_id`) chỉ xuất hiện 1 lần để 20 mẫu thật sự đa dạng
                    if cand["group_id"] in seen_group_ids:
                        continue
                    seen_group_ids.add(cand["group_id"])
                    selected.append(cand)
                    picked_in_grp += 1
                    made_progress = True
                    break

    # Nếu vẫn chưa đủ `top_k`, bù thêm các ca nghiêm trọng nhất còn lại
    if len(selected) < top_k:
        chosen_img_ids = {r["image_id"] for r in selected}
        remaining = [r for r in error_rows if r["image_id"] not in chosen_img_ids]
        remaining.sort(key=lambda r: _error_severity(r, thresholds), reverse=True)
        for cand in remaining:
            if len(selected) >= top_k:
                break
            selected.append(cand)

    return selected


def _summarize_counts(counter: Counter[str], total: int) -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    for g_key in GROUP_KEYS:
        cnt = int(counter.get(g_key, 0))
        ratio = (cnt / total) if total > 0 else 0.0
        out[g_key] = {
            "label": GROUP_LABELS[g_key],
            "count": cnt,
            "ratio": round(ratio, 4),
        }
    return out


def _build_comparison_markdown(summary: Mapping[str, Any]) -> str:
    split = summary["split"]
    total = summary["total_samples"]
    ufd_t = summary["thresholds"]["UFD"]
    npr_t = summary["thresholds"]["NPR"]

    lines = [
        f"# Báo Cáo Đối Chiếu 4 Nhóm: `UFD` vs `NPR` (Tập `{split}`)",
        "",
        f"- **Tổng số mẫu đối chiếu:** `{total}`",
        f"- **Ngưỡng `UFD`:** `low = {ufd_t['low']:.6f}`, `high = {ufd_t['high']:.6f}`",
        f"- **Ngưỡng `NPR`:** `low = {npr_t['low']:.6f}`, `high = {npr_t['high']:.6f}`",
        f"- **Tỷ lệ 2 mô hình ra cùng kết luận (Đồng thuận):** `{summary['agreement_rate']:.2%}` (`{summary['agreement_count']}/{total}`)",
        "",
        "## 1. Bảng Phân Loại 4 Nhóm Tổng Thể",
        "",
        "| Nhóm phân loại | Số lượng mẫu | Tỷ lệ (%) | Trong đó: Lỗi cứng (không lưỡng lự) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    hard_by_grp = summary["hard_error_counts_by_group"]
    for g_key in GROUP_KEYS:
        info = summary["four_groups_overall"][g_key]
        hard_cnt = hard_by_grp.get(g_key, 0)
        lines.append(
            f"| **{info['label']}** | {info['count']} | {info['ratio']:.2%} | {hard_cnt} |"
        )

    lines.extend(
        [
            "",
            "## 2. Phân Bố 4 Nhóm Theo Từng `generator`",
            "",
            "| Generator | Tổng | (1) Cùng đúng | (2) Cùng sai | (3) UFD đúng / NPR sai | (4) NPR đúng / UFD sai |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for gen_name, g_map in summary["by_generator"].items():
        tot_g = sum(int(g_map[k]["count"]) for k in GROUP_KEYS)
        lines.append(
            f"| `{gen_name}` | {tot_g} | "
            f"{g_map['1_both_correct']['count']} ({g_map['1_both_correct']['ratio']:.1%}) | "
            f"{g_map['2_both_wrong']['count']} ({g_map['2_both_wrong']['ratio']:.1%}) | "
            f"{g_map['3_ufd_correct_npr_wrong']['count']} ({g_map['3_ufd_correct_npr_wrong']['ratio']:.1%}) | "
            f"{g_map['4_npr_correct_ufd_wrong']['count']} ({g_map['4_npr_correct_ufd_wrong']['ratio']:.1%}) |"
        )

    lines.extend(
        [
            "",
            "## 3. Phân Bố 4 Nhóm Theo Từng Mức `degradation`",
            "",
            "| Degradation | Tổng | (1) Cùng đúng | (2) Cùng sai | (3) UFD đúng / NPR sai | (4) NPR đúng / UFD sai |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for deg_name, d_map in summary["by_degradation"].items():
        tot_d = sum(int(d_map[k]["count"]) for k in GROUP_KEYS)
        lines.append(
            f"| `{deg_name}` | {tot_d} | "
            f"{d_map['1_both_correct']['count']} ({d_map['1_both_correct']['ratio']:.1%}) | "
            f"{d_map['2_both_wrong']['count']} ({d_map['2_both_wrong']['ratio']:.1%}) | "
            f"{d_map['3_ufd_correct_npr_wrong']['count']} ({d_map['3_ufd_correct_npr_wrong']['ratio']:.1%}) | "
            f"{d_map['4_npr_correct_ufd_wrong']['count']} ({d_map['4_npr_correct_ufd_wrong']['ratio']:.1%}) |"
        )

    return "\n".join(lines) + "\n"


def _write_error_csv(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ERROR_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in ERROR_CSV_COLUMNS})


def compare_ufd_and_npr(
    manifest_rows: Sequence[Mapping[str, Any]],
    ufd_pred_rows: Sequence[Mapping[str, Any]],
    npr_pred_rows: Sequence[Mapping[str, Any]],
    thresholds: Mapping[str, tuple[float, float]],
    split: str = "test",
    top_k_errors: int = 20,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Đối chiếu kết quả `UFD` và `NPR` trên cùng `split` và xuất báo cáo + mẫu lỗi."""
    ufd_name, ufd_joined = join_manifest_and_predictions(
        manifest_rows, ufd_pred_rows, split=split
    )
    npr_name, npr_joined = join_manifest_and_predictions(
        manifest_rows, npr_pred_rows, split=split
    )

    if ufd_name != "UFD":
        raise ValueError(f"File --ufd-preds phải có model='UFD', nhận được '{ufd_name}'.")
    if npr_name != "NPR":
        raise ValueError(f"File --npr-preds phải có model='NPR', nhận được '{npr_name}'.")
    for req_model in ("UFD", "NPR"):
        if req_model not in thresholds:
            raise KeyError(f"Thiếu ngưỡng của '{req_model}' trong configs/thresholds.json.")

    npr_by_id = {str(r["image_id"]): r for r in npr_joined}

    overall_counts: Counter[str] = Counter()
    hard_error_counts: Counter[str] = Counter()
    by_gen_counts: dict[str, Counter[str]] = defaultdict(Counter)
    by_deg_counts: dict[str, Counter[str]] = defaultdict(Counter)
    agreement_count = 0
    error_rows: list[dict[str, Any]] = []

    for u_row in ufd_joined:
        img_id = str(u_row["image_id"])
        n_row = npr_by_id.get(img_id)
        if n_row is None:
            raise ValueError(f"Không tìm thấy image_id='{img_id}' trong dự đoán NPR.")

        true_lbl = int(u_row["true_label"])
        true_verdict = VERDICT_AI if true_lbl == 1 else VERDICT_REAL

        u_score = float(u_row["score"])
        n_score = float(n_row["score"])
        u_verdict = classify_with_uncertainty(
            u_score, model_name="UFD", thresholds=thresholds
        )
        n_verdict = classify_with_uncertainty(
            n_score, model_name="NPR", thresholds=thresholds
        )

        u_outcome = _classify_outcome(true_lbl, u_verdict)
        n_outcome = _classify_outcome(true_lbl, n_verdict)
        u_ok = u_outcome == "correct"
        n_ok = n_outcome == "correct"

        grp = _assign_four_group(u_ok, n_ok)
        agreement = "Đồng thuận" if u_verdict == n_verdict else "Bất đồng"
        if u_verdict == n_verdict:
            agreement_count += 1

        # Lỗi cứng: mô hình sai thuộc nhóm kết luận ngược hẳn (FP hoặc FN), không phải lưỡng lự
        is_hard_error = (
            u_outcome in {"false_positive", "false_negative"}
            or n_outcome in {"false_positive", "false_negative"}
        )

        gen = str(u_row["generator"]).strip()
        deg = str(u_row["degradation"]).strip()
        overall_counts[grp] += 1
        by_gen_counts[gen][grp] += 1
        by_deg_counts[deg][grp] += 1
        if is_hard_error:
            hard_error_counts[grp] += 1

        if grp != "1_both_correct":
            error_rows.append(
                {
                    "group": grp,
                    "group_label": GROUP_LABELS[grp],
                    "image_id": img_id,
                    "group_id": str(u_row["group_id"]),
                    "filepath": str(u_row["filepath"]),
                    "generator": gen,
                    "degradation": deg,
                    "true_label": true_lbl,
                    "true_verdict": true_verdict,
                    "ufd_score": round(u_score, 6),
                    "ufd_verdict": u_verdict,
                    "ufd_outcome": u_outcome,
                    "npr_score": round(n_score, 6),
                    "npr_verdict": n_verdict,
                    "npr_outcome": n_outcome,
                    "agreement": agreement,
                    "is_hard_error": is_hard_error,
                }
            )

    total_samples = len(ufd_joined)
    error_rows.sort(key=lambda r: _error_severity(r, thresholds), reverse=True)
    rep_errors = select_representative_errors(
        error_rows, thresholds=thresholds, top_k=top_k_errors
    )

    all_degs = sorted(by_deg_counts.keys())
    ordered_degs = (
        ["original"] + [d for d in all_degs if d != "original"]
        if "original" in all_degs
        else all_degs
    )

    summary: dict[str, Any] = {
        "split": split,
        "total_samples": total_samples,
        "thresholds": {
            "UFD": {"low": thresholds["UFD"][0], "high": thresholds["UFD"][1]},
            "NPR": {"low": thresholds["NPR"][0], "high": thresholds["NPR"][1]},
        },
        "agreement_count": agreement_count,
        "agreement_rate": round(agreement_count / max(1, total_samples), 4),
        "four_groups_overall": _summarize_counts(overall_counts, total_samples),
        "hard_error_counts_by_group": dict(hard_error_counts),
        "by_generator": {
            g: _summarize_counts(cnt, sum(cnt.values()))
            for g, cnt in sorted(by_gen_counts.items())
        },
        "by_degradation": {
            d: _summarize_counts(by_deg_counts[d], sum(by_deg_counts[d].values()))
            for d in ordered_degs
        },
        "total_non_both_correct_cases": len(error_rows),
        "representative_errors_selected": len(rep_errors),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        md_path = output_dir / f"compare_ufd_vs_npr_{split}.md"
        json_path = output_dir / f"compare_ufd_vs_npr_{split}.json"
        all_err_csv = output_dir / f"error_cases_all_{split}.csv"
        top_err_csv = output_dir / f"representative_errors_top{top_k_errors}_{split}.csv"

        md_path.write_text(_build_comparison_markdown(summary), encoding="utf-8")
        json_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_error_csv(all_err_csv, error_rows)
        _write_error_csv(top_err_csv, rep_errors)

    return {
        "summary": summary,
        "representative_errors": rep_errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Đối chiếu kết quả UFD vs NPR theo bảng 4 nhóm và xuất danh sách ảnh lỗi tiêu biểu."
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        required=True,
        help="Đường dẫn tới dataset_manifest_v*.csv.",
    )
    parser.add_argument(
        "--ufd-preds",
        type=Path,
        required=True,
        help="Đường dẫn tới file dự đoán CSV của UFD.",
    )
    parser.add_argument(
        "--npr-preds",
        type=Path,
        required=True,
        help="Đường dẫn tới file dự đoán CSV của NPR.",
    )
    parser.add_argument(
        "--thresholds-path",
        type=Path,
        default=DEFAULT_THRESHOLDS_PATH,
        help=f"Đường dẫn tới configs/thresholds.json đã khóa (mặc định: {DEFAULT_THRESHOLDS_PATH}).",
    )
    parser.add_argument(
        "--split",
        choices=("test", "val"),
        default="test",
        help="Tập dữ liệu cần đối chiếu (mặc định: test).",
    )
    parser.add_argument(
        "--top-k-errors",
        type=int,
        default=20,
        help="Số mẫu lỗi tiêu biểu cần trích xuất cho báo cáo (mặc định: 20).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục lưu bảng 4 nhóm và danh sách mẫu lỗi CSV (vd: .../outputs/reports).",
    )
    args = parser.parse_args(argv)

    thresholds = load_thresholds(args.thresholds_path)
    manifest_rows = load_manifest(args.manifest_csv)
    ufd_preds = load_predictions_csv(args.ufd_preds)
    npr_preds = load_predictions_csv(args.npr_preds)

    result = compare_ufd_and_npr(
        manifest_rows=manifest_rows,
        ufd_pred_rows=ufd_preds,
        npr_pred_rows=npr_preds,
        thresholds=thresholds,
        split=args.split,
        top_k_errors=args.top_k_errors,
        output_dir=args.output_dir,
    )

    print("\n" + _build_comparison_markdown(result["summary"]))
    print(f"[OK] Đã xuất báo cáo 4 nhóm & danh sách mẫu lỗi tại: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
