# Hướng Dẫn Tái Lập Thực Nghiệm — Dự Án `scamcure`

Tài liệu này cung cấp đầy đủ thông tin để giảng viên và người phản biện tái lập độc lập toàn bộ kết quả thực nghiệm, bảng chỉ số `2×3`, log thời gian xử lý và giao diện demo web của dự án **`scamcure`**.

---

## 1. Môi Trường Thực Nghiệm Chuẩn
- **Nền tảng thực thi:** Google Colab Linux VM (`Ubuntu 22.04 x86_64`)
  - **GPU:** `NVIDIA Tesla T4` (`15 GB VRAM`, CUDA)
  - **CPU:** `Intel Xeon` (`2 vCPU`, `12.7 GB RAM`)
- **Phiên bản phần mềm:** Python `3.10+` (Colab runtime), PyTorch `2.x` + `torchvision`, `scikit-learn >= 1.3`, `gradio >= 4.0`, `Pillow >= 10.0`, `numpy`, `matplotlib`, và `clip` (`git+https://github.com/openai/CLIP.git`).
- **Cài đặt phụ thuộc:**
  ```bash
  pip install -r requirements_colab.txt
  ```

---

## 2. Nguồn Dữ Liệu, Giấy Phép (License) & Quy Tắc Split Theo `group_id`
- **Nguồn gốc ảnh:** Trích xuất từ tập benchmark học thuật công khai **[GenImage](https://github.com/GenImage-Dataset/GenImage)** (Zhu et al., NeurIPS 2023 Datasets & Benchmarks; ảnh thật nguồn ImageNet, ảnh tổng hợp toàn phần từ các generator AI).
- **Giấy phép & Quyền sử dụng:** Dữ liệu chỉ được sử dụng cho **mục đích nghiên cứu và giảng dạy phi thương mại** theo điều khoản nghiên cứu của **ImageNet** và giấy phép **CC BY-NC-SA 4.0** của GenImage. Không phân phối thương mại tập ảnh gốc; gói tái lập đính kèm đầy đủ `dataset_manifest_v1.csv` và `dataset_manifest_v2_degraded.csv` để truy vết từng file.
- **Quy tắc chống rò rỉ dữ liệu (`group_id`):**
  - Mỗi ảnh gốc có một mã cụm duy nhất `group_id` (`grp_00001` .. `grp_02400`).
  - Mọi biến thể nén/resize (`original`, `jpeg_90`, `jpeg_75`, `jpeg_50`, `resize_50pct`) kế thừa nguyên vẹn `group_id`, `split`, `true_label` và `generator` của ảnh gốc.
  - **`split == "val"` (`1.199` cụm ảnh gốc × 5 = `5.995` bản ghi):** gồm `600 real`, `299 stable_diffusion_v1_4`, `300 biggan` (1 file 0-byte bị loại tự động ở bước kiểm tra ảnh). Chỉ dùng để chọn ngưỡng trên `original`, kiểm tra calibration và chẩn đoán `NPR`.
  - **`split == "test"` (`1.200` cụm ảnh gốc × 5 = `6.000` bản ghi):** gồm `600 real`, `300 midjourney`, `300 wukong` (2 generator chưa từng xuất hiện ở `val`). Chỉ đánh giá với ngưỡng đã khóa từ `configs/thresholds.json`, tuyệt đối không tinh chỉnh lại ngưỡng trên `test`.
  - **Bộ 10 ảnh `demo_examples_20_12/`:** Chỉ là ví dụ định tính minh họa trực quan trên giao diện (có đủ ca khớp, bất đồng, lưỡng lự, cảnh báo nhầm `FP` và bỏ lọt `FN`), **không dùng để suy rộng hiệu năng mô hình**.

---

## 3. Trọng Số Pretrained & Mã Băm Toàn Vẹn (`SHA-256`)

Không thực hiện fine-tune trên cả hai mô hình để đánh giá trung thực khả năng tổng quát hóa:

| Mô hình | Tên file trọng số | Kích thước (`bytes`) | Mã băm `SHA-256` | Nguồn chính thức |
| :--- | :--- | ---: | :--- | :--- |
| **`UFD`** (`CLIP:ViT-L/14` + Linear) | `fc_weights.pth` | `4,173` | `477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847` | [UniversalFakeDetect (`fc_weights.pth`)](https://raw.githubusercontent.com/WisconsinAIVision/UniversalFakeDetect/main/pretrained_weights/fc_weights.pth) |
| **`NPR`** (`NPRResNet50`) | `NPR.pth` | `17,393,733` | `3939297e9399e0b992f87211610769d87d899de50d56da0204d6cbda2d483a53` | [NPR-DeepfakeDetection (`NPR.pth`)](https://raw.githubusercontent.com/chuangchuangtan/NPR-DeepfakeDetection/main/NPR.pth) |

*(Backbone `ViT-L/14` của OpenAI CLIP được thư viện `clip.load("ViT-L/14", device="cpu")` tự kiểm tra mã băm SHA-256 chính thức của OpenAI khi tải.)*

---

## 4. Cấu Hình Ngưỡng Đã Khóa (`configs/thresholds.json`)

```json
{
  "UFD": {
    "low": 0.005306,
    "high": 0.131646
  },
  "NPR": {
    "low": 0.000001,
    "high": 0.14
  }
}
```
- Quy tắc phân loại 3 nhánh (`contracts.py`):
  - `score >= high` → **`Có dấu hiệu ảnh AI`**
  - `score <= low` → **`Chưa phát hiện dấu hiệu AI theo mô hình này`**
  - `low < score < high` → **`Chưa đủ cơ sở kết luận`**

---

## 5. Lệnh Tái Lập Trọn Vẹn Từ Log Hoặc Từ Ảnh Gốc

### 5.1. Một lệnh đơn duy nhất tái lập tất định 100% toàn bộ bảng báo cáo & `95% CI` (khóa phiên bản thư viện & thứ tự `group_id`)
Giải nén gói `scamcure_reproducibility_package_revised.zip`, chuyển vào thư mục `source_code/` và chạy **đúng một lệnh duy nhất** dưới đây (tự động kiểm tra luôn tính bất biến của `95% CI` khi xáo trộn thứ tự dòng đầu vào và xuất biên nhận `reproducibility_run_receipt.json`):

```bash
# Khóa cứng Python 3.12 + numpy==2.2.6 + scipy==1.15.3 + scikit-learn==1.6.1 + pillow==11.2.1
uv run --python 3.12 --with-requirements requirements_eval_lock.txt \
    python evaluation/reproduce_all_reports.py \
    --manifest-csv ../manifests/dataset_manifest_v2_degraded.csv \
    --ufd-preds ../logs/per_image_eval_log_ufd_v2.csv \
    --npr-preds ../logs/per_image_eval_log_npr_v2.csv \
    --thresholds-path ../configs/thresholds.json \
    --n-bootstrap 1000 \
    --bootstrap-seed 42 \
    --output-dir ../reports_reproduced \
    --sync-readme README.md
```
*(Nếu dùng `venv`/`pip` truyền thống: `pip install -r requirements_eval_lock.txt` rồi chạy phần `python evaluation/reproduce_all_reports.py ...` như trên. Lý do chênh lệch nhỏ ở bản thảo trước `[10.18%, 14.88%]` vs `[10.26%, 15.05%]`: bản thảo Markdown trước được ước lượng tạm bằng bộ sinh số ngẫu nhiên `.NET System.Random(42)` trên PowerShell khi máy local chưa gọi Python, trong khi `evaluation/metrics.py` dùng `numpy.random.default_rng(42)` PCG64 + nội suy phân vị tuyến tính `np.percentile`. Hiện toàn bộ báo cáo và `README.md` đều được sinh tự động 100% từ lệnh đơn Python này với thứ tự cụm khóa cứng `sorted(group_id)`).*

### 5.2. Chạy lại suy luận từ ảnh trên Google Colab T4 GPU (không trộn phần cứng)
```bash
# Chạy toàn bộ trên T4 GPU (KHÔNG dùng --reuse-preds-csv nếu muốn đo thuần throughput GPU trên cả ảnh gốc)
python detectors/run_inference.py \
    --model ufd \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/dataset_manifest_v2_degraded.csv" \
    --dataset-root /content/local_datasets \
    --output-csv outputs/preds/preds_ufd_pure_gpu.csv \
    --batch-size 64 \
    --device cuda

# Đo trực tiếp tách biệt 3 chế độ: Batch Throughput vs Single Model vs End-to-End UI 1 ảnh
python evaluation/benchmark_latency.py \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/dataset_manifest_v1.csv" \
    --live-benchmark \
    --dataset-root "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/datasets/curated_v1" \
    --batch-size 64 \
    --num-images 128 \
    --warmup-runs 5 \
    --output-dir outputs/reports
```

### 5.3. Chạy giao diện Web Gradio
```bash
python app.py --share          # Chạy mô hình thật UFD + NPR song song (tự tải fc_weights.pth & NPR.pth nếu chưa có)
python app.py --model mock     # Kiểm tra nhanh luồng giao diện và 3 nhãn mới trên máy không có GPU
```

---

## 6. Cấu Trúc Log Điểm Số Từng Ảnh (`logs/per_image_eval_log_*.csv`)
Mỗi dòng trong `per_image_eval_log_ufd_v2.csv` và `per_image_eval_log_npr_v2.csv` (`11.995` dòng/mô hình) ghi đầy đủ 12 trường:
`image_id,group_id,split,true_label,generator,degradation,model,score,verdict,device,batch_size,latency_ms`
- Tương thích ngược trực tiếp với `evaluation/metrics.py`, `evaluation/compare_models.py`, `evaluation/threshold_tuning.py`, `evaluation/benchmark_latency.py` và `evaluation/diagnose_npr_val.py`.
