"""Lệnh đơn tái lập tất định 100% toàn bộ bảng báo cáo, khoảng tin cậy `95% CI` và kiểm toán.

Thực hiện đúng yêu cầu phản biện ngày 22/12 của Thầy Bách:
- Khóa phiên bản thư viện (`requirements_eval_lock.txt`), khóa thứ tự `group_id`
  (`sorted(group_id)`) và thứ tự bản ghi đầu vào (`sorted((group_id, image_id))`).
- Sinh lại toàn bộ báo cáo (`metrics_ufd_test.*`, `metrics_npr_test.*`, `compare_ufd_vs_npr_test.*`,
  `latency_audit_and_benchmark.*`, `diagnose_npr_val.*`, và `reproducibility_run_receipt.json`)
  **chỉ từ một lệnh duy nhất**, tuyệt đối không sửa cận CI hay bất kỳ con số nào bằng tay.
- Tự động chạy phép kiểm bất biến thứ tự dòng (`Permutation Invariance Check`): xáo trộn ngẫu nhiên
  thứ tự dòng của manifest và CSV dự đoán trên RAM, tính lại `95% CI` và khẳng định kết quả khớp
  tuyệt đối từng chữ số thập phân.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import PIL
import sklearn

try:
    from contracts import DEFAULT_THRESHOLDS_PATH, load_thresholds
    from data_pipeline.manifest_utils import load_manifest
    from evaluation.benchmark_latency import main as run_latency_main
    from evaluation.compare_models import compare_ufd_and_npr
    from evaluation.diagnose_npr_val import main as run_diagnose_npr_main
    from evaluation.metrics import (
        compute_binary_metrics_with_abstention,
        evaluate_model_predictions,
        join_manifest_and_predictions,
    )
    from evaluation.threshold_tuning import load_predictions_csv
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from contracts import DEFAULT_THRESHOLDS_PATH, load_thresholds
    from data_pipeline.manifest_utils import load_manifest
    from evaluation.benchmark_latency import main as run_latency_main
    from evaluation.compare_models import compare_ufd_and_npr
    from evaluation.diagnose_npr_val import main as run_diagnose_npr_main
    from evaluation.metrics import (
        compute_binary_metrics_with_abstention,
        evaluate_model_predictions,
        join_manifest_and_predictions,
    )
    from evaluation.threshold_tuning import load_predictions_csv


AUTO_README_START = "<!-- BEGIN_AUTO_GENERATED_METRICS -->"
AUTO_README_END = "<!-- END_AUTO_GENERATED_METRICS -->"


def _fmt_pct_ci(val: float, ci: Sequence[float] | None) -> str:
    if not ci or len(ci) != 2:
        return f"{val:.2%}"
    return f"{val:.2%} `[{ci[0]:.2%}, {ci[1]:.2%}]`"


def build_readme_metrics_block(
    ufd_rep: dict[str, Any],
    npr_rep: dict[str, Any],
    receipt: dict[str, Any],
) -> str:
    """Sinh tự động khối bảng số liệu Ma trận 2×3, Degradation, Generator & Latency cho README.md."""
    u_ov = ufd_rep["overall"]
    n_ov = npr_rep["overall"]
    u_cm = u_ov["confusion_matrix_decided"]
    n_cm = n_ov["confusion_matrix_decided"]
    u_ci = u_ov["ci95_cluster_bootstrap"]["metrics"]
    n_ci = n_ov["ci95_cluster_bootstrap"]["metrics"]
    env = receipt["environment"]
    b_cfg = receipt["bootstrap_configuration"]

    lines = [
        AUTO_README_START,
        f"*(Khối bảng số liệu dưới đây được sinh tự động 100% từ lệnh đơn `evaluation/reproduce_all_reports.py` — Python `{env['python_version']}`, NumPy `{env['numpy_version']}`, scikit-learn `{env['scikit_learn_version']}`, `{b_cfg['prng']}`, `B={b_cfg['n_bootstrap']}`, `seed={b_cfg['seed']}`, thứ tự cụm `{b_cfg['cluster_ordering']}`; không chỉnh tay bất kỳ cận CI nào).* ",
        "",
        "### 3.2. Ma trận quyết định `2×3` trên toàn bộ tập `test` (`1.200` cụm ảnh gốc / `6.000` bản ghi)",
        "",
        "| Mô hình & Ngưỡng khóa (`val`) | Lớp nhãn thật (`N`, `n_groups`) | `Chưa phát hiện dấu hiệu AI theo mô hình này` | `Chưa đủ cơ sở kết luận` | `Có dấu hiệu ảnh AI` | `Coverage [95% CI]` & Chỉ số phụ trợ |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
        (
            f"| **`UFD`** `[{ufd_rep['thresholds']['low']:.6f}, {ufd_rep['thresholds']['high']:.6f}]` | "
            f"**Ảnh thật (`0`)** (`{u_ov['real_samples']}`, `{u_ov['unique_groups_real']}` gốc) | "
            f"`{u_cm['tn']}` ({_fmt_pct_ci(u_ov['tnr_real_overall'], u_ci['tnr_real_overall'])}) | "
            f"`{u_cm['uncertain_real']}` ({_fmt_pct_ci(u_ov['abstention_real_rate'], u_ci['abstention_real_rate'])}) | "
            f"**`{u_cm['fp']}` — FPR {_fmt_pct_ci(u_ov['fpr_real_overall'], u_ci['fpr_real_overall'])}** | "
            f"Coverage: **{_fmt_pct_ci(u_ov['coverage'], u_ci['coverage'])}**<br>ROC-AUC: `{u_ov['roc_auc']:.4f}` \\| AP: `{u_ov['average_precision']:.4f}` |"
        ),
        (
            f"| **`UFD`** `[{ufd_rep['thresholds']['low']:.6f}, {ufd_rep['thresholds']['high']:.6f}]` | "
            f"**Ảnh AI (`1`)** (`{u_ov['ai_samples']}`, `{u_ov['unique_groups_ai']}` gốc) | "
            f"**`{u_cm['fn']}` — FN {_fmt_pct_ci(u_ov['fnr_ai_overall'], u_ci['fnr_ai_overall'])}** | "
            f"`{u_cm['uncertain_ai']}` ({_fmt_pct_ci(u_ov['abstention_ai_rate'], u_ci['abstention_ai_rate'])}) | "
            f"**`{u_cm['tp']}` — Recall toàn lớp {_fmt_pct_ci(u_ov['overall_ai_recall'], u_ci['overall_ai_recall'])}** | "
            f"Decided Recall: `{u_ov['decided_recall']:.2%}`<br>Balanced Acc (toàn lớp / decided): `{u_ov['balanced_accuracy_overall']:.2%}` / `{u_ov['balanced_accuracy_decided']:.2%}` |"
        ),
        (
            f"| **`NPR`** `[{npr_rep['thresholds']['low']:.6f}, {npr_rep['thresholds']['high']:.6f}]` | "
            f"**Ảnh thật (`0`)** (`{n_ov['real_samples']}`, `{n_ov['unique_groups_real']}` gốc) | "
            f"`{n_cm['tn']}` ({_fmt_pct_ci(n_ov['tnr_real_overall'], n_ci['tnr_real_overall'])}) | "
            f"`{n_cm['uncertain_real']}` ({_fmt_pct_ci(n_ov['abstention_real_rate'], n_ci['abstention_real_rate'])}) | "
            f"**`{n_cm['fp']}` — FPR {_fmt_pct_ci(n_ov['fpr_real_overall'], n_ci['fpr_real_overall'])}** | "
            f"Coverage: **{_fmt_pct_ci(n_ov['coverage'], n_ci['coverage'])}**<br>ROC-AUC: `{n_ov['roc_auc']:.4f}` \\| AP: `{n_ov['average_precision']:.4f}` |"
        ),
        (
            f"| **`NPR`** `[{npr_rep['thresholds']['low']:.6f}, {npr_rep['thresholds']['high']:.6f}]` | "
            f"**Ảnh AI (`1`)** (`{n_ov['ai_samples']}`, `{n_ov['unique_groups_ai']}` gốc) | "
            f"**`{n_cm['fn']}` — FN {_fmt_pct_ci(n_ov['fnr_ai_overall'], n_ci['fnr_ai_overall'])}** | "
            f"`{n_cm['uncertain_ai']}` ({_fmt_pct_ci(n_ov['abstention_ai_rate'], n_ci['abstention_ai_rate'])}) | "
            f"**`{n_cm['tp']}` — Recall toàn lớp {_fmt_pct_ci(n_ov['overall_ai_recall'], n_ci['overall_ai_recall'])}** | "
            f"Decided Recall: `{n_ov['decided_recall']:.2%}`<br>Balanced Acc (toàn lớp / decided): `{n_ov['balanced_accuracy_overall']:.2%}` / `{n_ov['balanced_accuracy_decided']:.2%}` |"
        ),
        "",
        "### 3.3. Tách riêng theo từng điều kiện `degradation` (`1.200` cụm ảnh gốc / điều kiện)",
        "",
        "*Lưu ý: Mốc `FPR <= 5%` là mục tiêu chọn ngưỡng trên `val original`, **không phải bảo đảm** trên `test`.*",
        "",
        "| Điều kiện | `UFD` ROC-AUC | `UFD` Recall AI toàn lớp `[95% CI]` | `UFD` FN% (AI) | `UFD` FPR Real `[95% CI]` | `UFD` Coverage | `NPR` ROC-AUC | `NPR` Recall AI toàn lớp `[95% CI]` | `NPR` FN% (AI) | `NPR` FPR Real `[95% CI]` | `NPR` Coverage |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for deg, um in ufd_rep["by_degradation"].items():
        nm = npr_rep["by_degradation"][deg]
        uci_d = um["ci95_cluster_bootstrap"]["metrics"]
        nci_d = nm["ci95_cluster_bootstrap"]["metrics"]
        u_fpr_s = _fmt_pct_ci(um["fpr_real_overall"], uci_d["fpr_real_overall"]) + (
            " *(>5%)*" if um["exceeds_val_fpr_target_5pct"] else ""
        )
        n_fpr_s = _fmt_pct_ci(nm["fpr_real_overall"], nci_d["fpr_real_overall"]) + (
            " *(>5%)*" if nm["exceeds_val_fpr_target_5pct"] else ""
        )
        lines.append(
            f"| `{deg}` | `{um['roc_auc']:.4f}` | {_fmt_pct_ci(um['overall_ai_recall'], uci_d['overall_ai_recall'])} | "
            f"`{um['fnr_ai_overall']:.2%}` | {u_fpr_s} | `{um['coverage']:.2%}` | "
            f"`{nm['roc_auc']:.4f}` | {_fmt_pct_ci(nm['overall_ai_recall'], nci_d['overall_ai_recall'])} | "
            f"`{nm['fnr_ai_overall']:.2%}` | {n_fpr_s} | `{nm['coverage']:.2%}` |"
        )

    lines.extend(
        [
            "",
            "### 3.4. Tách riêng theo từng `generator` trên `test` (`Prevalence AI = 33.33%`, dùng chung `600` cụm `real`)",
            "",
            "| Generator & Phạm vi | Cụm gốc (`Real+AI`) | `UFD` ROC-AUC | `UFD` AP | `UFD` Recall AI toàn lớp `[95% CI]` | `UFD` FN% (AI) | `UFD` Bal. Acc (toàn lớp) | `NPR` ROC-AUC | `NPR` Recall AI toàn lớp `[95% CI]` | `NPR` FN% (AI) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, um in ufd_rep["by_generator_paired_with_real"].items():
        nm = npr_rep["by_generator_paired_with_real"][k]
        uci_g = um["ci95_cluster_bootstrap"]["metrics"]
        nci_g = nm["ci95_cluster_bootstrap"]["metrics"]
        lines.append(
            f"| `{k}` | `{um['unique_groups_real']}+{um['unique_groups_ai']}` | `{um['roc_auc']:.4f}` | `{um['average_precision']:.4f}` | "
            f"{_fmt_pct_ci(um['overall_ai_recall'], uci_g['overall_ai_recall'])} | `{um['fnr_ai_overall']:.2%}` | `{um['balanced_accuracy_overall']:.2%}` | "
            f"`{nm['roc_auc']:.4f}` | {_fmt_pct_ci(nm['overall_ai_recall'], nci_g['overall_ai_recall'])} | `{nm['fnr_ai_overall']:.2%}` |"
        )

    lines.append(AUTO_README_END)
    return "\n".join(lines)


def sync_readme_file(readme_path: Path, block_text: str) -> None:
    content = readme_path.read_text(encoding="utf-8")
    if AUTO_README_START not in content or AUTO_README_END not in content:
        raise ValueError(
            f"File '{readme_path}' chưa có cặp marker {AUTO_README_START} .. {AUTO_README_END}."
        )
    before, rest = content.split(AUTO_README_START, 1)
    _, after = rest.split(AUTO_README_END, 1)
    readme_path.write_text(before + block_text + after, encoding="utf-8")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_row_order_invariance(
    manifest_rows: Sequence[dict[str, Any]],
    pred_rows: Sequence[dict[str, Any]],
    thresholds: dict[str, tuple[float, float]],
    split: str,
    n_bootstrap: int,
    bootstrap_seed: int,
) -> bool:
    """Xác nhận rằng dù xáo trộn thứ tự dòng của manifest & predictions, CI 95% vẫn khớp 100%."""
    model_a, joined_a = join_manifest_and_predictions(manifest_rows, pred_rows, split=split)
    res_a = compute_binary_metrics_with_abstention(
        joined_a,
        model_name=model_a,
        thresholds=thresholds,
        compute_ci=True,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )

    rng = random.Random(20261222)
    shuffled_manifest = list(manifest_rows)
    shuffled_preds = list(pred_rows)
    rng.shuffle(shuffled_manifest)
    rng.shuffle(shuffled_preds)

    model_b, joined_b = join_manifest_and_predictions(
        shuffled_manifest, shuffled_preds, split=split
    )
    res_b = compute_binary_metrics_with_abstention(
        joined_b,
        model_name=model_b,
        thresholds=thresholds,
        compute_ci=True,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )

    ci_a = res_a["ci95_cluster_bootstrap"]["metrics"]
    ci_b = res_b["ci95_cluster_bootstrap"]["metrics"]
    if ci_a != ci_b:
        raise AssertionError(
            f"Phát hiện lệch CI khi xáo trộn thứ tự dòng đầu vào: {ci_a} != {ci_b}"
        )
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sinh lại toàn bộ bảng báo cáo đánh giá tất định từ một lệnh duy nhất."
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        required=True,
        help="Đường dẫn tới dataset_manifest_v2_degraded.csv.",
    )
    parser.add_argument(
        "--ufd-preds",
        type=Path,
        required=True,
        help="Đường dẫn tới log dự đoán của UFD (per_image_eval_log_ufd_v2.csv hoặc preds_ufd_v2.csv).",
    )
    parser.add_argument(
        "--npr-preds",
        type=Path,
        required=True,
        help="Đường dẫn tới log dự đoán của NPR (per_image_eval_log_npr_v2.csv hoặc preds_npr_v2.csv).",
    )
    parser.add_argument(
        "--thresholds-path",
        type=Path,
        default=DEFAULT_THRESHOLDS_PATH,
        help="Đường dẫn tới configs/thresholds.json đã khóa.",
    )
    parser.add_argument(
        "--ufd-weights",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới fc_weights.pth để kiểm tra SHA-256.",
    )
    parser.add_argument(
        "--npr-weights",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới NPR.pth để kiểm tra SHA-256.",
    )
    parser.add_argument(
        "--split",
        choices=("test", "val"),
        default="test",
        help="Split đánh giá chính thức (mặc định: test).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Số lần lấy mẫu lại cụm group_id (mặc định: 1000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=42,
        help="Seed cố định cho np.random.default_rng (mặc định: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục xuất toàn bộ báo cáo Markdown, JSON và CSV.",
    )
    parser.add_argument(
        "--sync-readme",
        type=Path,
        default=None,
        help="Đường dẫn tùy chọn tới README.md để tự động cập nhật khối bảng số liệu từ cùng một lệnh (không sửa tay).",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    thresholds = load_thresholds(args.thresholds_path)
    manifest_rows = load_manifest(args.manifest_csv)
    ufd_preds = load_predictions_csv(args.ufd_preds)
    npr_preds = load_predictions_csv(args.npr_preds)

    print("[1/5] Kiểm tra tính bất biến của 95% CI với thứ tự dòng đầu vào (Permutation Invariance)...")
    ufd_inv = verify_row_order_invariance(
        manifest_rows,
        ufd_preds,
        thresholds,
        split=args.split,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
    )
    npr_inv = verify_row_order_invariance(
        manifest_rows,
        npr_preds,
        thresholds,
        split=args.split,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(f"[OK] Permutation invariance verified: UFD={ufd_inv}, NPR={npr_inv}")

    print("[2/5] Sinh bảng Ma trận 2×3 & 95% CI theo group_id cho UFD và NPR...")
    ufd_rep = evaluate_model_predictions(
        manifest_rows=manifest_rows,
        pred_rows=ufd_preds,
        thresholds=thresholds,
        split=args.split,
        check_calibration_on_val=True,
        output_dir=args.output_dir,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
    )
    npr_rep = evaluate_model_predictions(
        manifest_rows=manifest_rows,
        pred_rows=npr_preds,
        thresholds=thresholds,
        split=args.split,
        check_calibration_on_val=True,
        output_dir=args.output_dir,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
    )

    print("[3/5] Sinh bảng đối chiếu song song UFD vs NPR & trích xuất 20 mẫu lỗi tiêu biểu...")
    compare_ufd_and_npr(
        manifest_rows=manifest_rows,
        ufd_pred_rows=ufd_preds,
        npr_pred_rows=npr_preds,
        thresholds=thresholds,
        split=args.split,
        top_k_errors=20,
        output_dir=args.output_dir,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
    )

    print("[4/5] Sinh báo cáo kiểm toán tách bạch Latency CPU vs GPU...")
    run_latency_main(
        [
            "--manifest-csv",
            str(args.manifest_csv),
            "--preds-csv",
            str(args.ufd_preds),
            str(args.npr_preds),
            "--output-dir",
            str(args.output_dir),
        ]
    )

    print("[5/5] Sinh báo cáo sanity check & giả thuyết chẩn đoán NPR trên tập val...")
    diag_args = [
        "--manifest-csv",
        str(args.manifest_csv),
        "--npr-preds-csv",
        str(args.npr_preds),
        "--output-dir",
        str(args.output_dir),
    ]
    if args.ufd_weights is not None and args.ufd_weights.exists():
        diag_args.extend(["--ufd-weights", str(args.ufd_weights)])
    if args.npr_weights is not None and args.npr_weights.exists():
        diag_args.extend(["--npr-weights", str(args.npr_weights)])
    run_diagnose_npr_main(diag_args)

    receipt = {
        "single_command_generator": "evaluation/reproduce_all_reports.py",
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
            "pillow_version": PIL.__version__,
        },
        "bootstrap_configuration": {
            "unit": "group_id",
            "cluster_ordering": "lexicographical_sorted_group_id",
            "input_row_ordering": "sorted_by_(group_id, image_id)",
            "prng": "numpy.random.default_rng (PCG64)",
            "percentile_method": "numpy.percentile linear",
            "n_bootstrap": args.n_bootstrap,
            "seed": args.bootstrap_seed,
            "permutation_invariance_verified": bool(ufd_inv and npr_inv),
        },
        "inputs_sha256": {
            "manifest_csv": _sha256(args.manifest_csv),
            "ufd_preds_csv": _sha256(args.ufd_preds),
            "npr_preds_csv": _sha256(args.npr_preds),
            "thresholds_json": _sha256(args.thresholds_path),
        },
        "headline_test_ci95_verification": {
            "UFD": {
                "overall_ai_recall": ufd_rep["overall"]["overall_ai_recall"],
                "overall_ai_recall_ci95": ufd_rep["overall"]["ci95_cluster_bootstrap"]["metrics"]["overall_ai_recall"],
                "fpr_real_overall": ufd_rep["overall"]["fpr_real_overall"],
                "fpr_real_overall_ci95": ufd_rep["overall"]["ci95_cluster_bootstrap"]["metrics"]["fpr_real_overall"],
                "coverage": ufd_rep["overall"]["coverage"],
                "coverage_ci95": ufd_rep["overall"]["ci95_cluster_bootstrap"]["metrics"]["coverage"],
            },
            "NPR": {
                "overall_ai_recall": npr_rep["overall"]["overall_ai_recall"],
                "overall_ai_recall_ci95": npr_rep["overall"]["ci95_cluster_bootstrap"]["metrics"]["overall_ai_recall"],
                "fpr_real_overall": npr_rep["overall"]["fpr_real_overall"],
                "fpr_real_overall_ci95": npr_rep["overall"]["ci95_cluster_bootstrap"]["metrics"]["fpr_real_overall"],
                "coverage": npr_rep["overall"]["coverage"],
                "coverage_ci95": npr_rep["overall"]["ci95_cluster_bootstrap"]["metrics"]["coverage"],
            },
        },
    }
    receipt_path = args.output_dir / "reproducibility_run_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if args.sync_readme is not None:
        block = build_readme_metrics_block(ufd_rep, npr_rep, receipt)
        sync_readme_file(args.sync_readme, block)
        print(f"[OK] Đã đồng bộ tự động khối bảng số liệu vào: {args.sync_readme}")

    print(f"\n[HOÀN TẤT 100%] Đã sinh tất định toàn bộ báo cáo và biên nhận tại: {args.output_dir}")
    print(
        "Kết quả CI chuẩn đã khóa:",
        json.dumps(receipt["headline_test_ci95_verification"], ensure_ascii=False),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
