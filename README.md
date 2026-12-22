# ScamCure — Thử Nghiệm Kiểm Tra Dấu Hiệu Ảnh Tĩnh Sinh Bởi AI (`UFD` vs `NPR`)

Ứng dụng web Gradio và pipeline đánh giá thực nghiệm kiểm tra **dấu hiệu ảnh tĩnh sinh bởi AI**, đối chiếu giữa mô hình nền **`UFD` ([UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) — CVPR 2023, `CLIP:ViT-L/14` đóng băng + `fc_weights.pth`)** và mô hình đối chiếu **`NPR` ([Neighboring Pixel Relationships](https://github.com/chuangchuangtan/NPR-DeepfakeDetection) — CVPR 2024, `NPR.pth`)**.

> **⚠️ Giới hạn phạm vi & Cảnh báo diễn giải bắt buộc:**
> 1. **Điểm số không phải xác suất:** Giá trị `score` là **Điểm nghi ngờ** chưa hiệu chỉnh xác suất (`ECE(UFD) = 0.2652`, `ECE(NPR) = 0.4880` trên tập `val`). Hệ thống chỉ xuất 3 nhãn thận trọng: **`Có dấu hiệu ảnh AI`**, **`Chưa đủ cơ sở kết luận`**, và **`Chưa phát hiện dấu hiệu AI theo mô hình này`**.
> 2. **Không xác nhận ảnh thật hay giao dịch an toàn:** Nhãn *`"Chưa phát hiện dấu hiệu AI theo mô hình này"`* **không chứng minh bức ảnh là ảnh thật** — ảnh vẫn có thể do AI tạo hoặc chỉnh sửa (trên tập `test` GenImage, `UFD` chỉ phát hiện `12.57%` toàn lớp ảnh AI, đưa `48.43%` ảnh AI về nhánh chưa phát hiện và `39.00%` vào vùng chưa kết luận; `NPR` đưa `90.40%` ảnh AI về nhánh chưa phát hiện).
> 3. **Không kết luận lừa đảo:** Nhãn *`"Có dấu hiệu ảnh AI"`* **không đủ cơ sở để kết luận một người dùng, tài khoản hay giao dịch là lừa đảo** (mô hình vẫn có cảnh báo nhầm trên ảnh thật).
> 4. **Phạm vi dữ liệu đã kiểm chứng:** Thực nghiệm hiện tại chỉ đánh giá trên tập con ảnh tổng hợp toàn phần từ **GenImage** — **chưa kiểm chứng** trên toàn bộ deepfake khuôn mặt (face-swap/reenactment), ảnh chỉnh sửa cục bộ (inpainting/splicing), giấy tờ tùy thân/hóa đơn giả hay lưu lượng lừa đảo thực tế.

---

## 1. Danh Sách Chức Năng Tối Thiểu (MVP) & Phân Công Nhóm

Nhóm khóa chặt phạm vi **ảnh tĩnh** và sửa hoàn chỉnh diễn giải kết quả + gói tái lập trước khi mở bất kỳ tính năng mới nào:

| # | Hạng mục / Chức năng tối thiểu | Người phụ trách | Trạng thái |
| :-: | :--- | :--- | :---: |
| 1 | Giao diện Gradio 3 Tab chạy song song `UFD` + `NPR`, hiển thị **Điểm nghi ngờ**, 3 nhãn quyết định thận trọng (`Có dấu hiệu ảnh AI` / `Chưa đủ cơ sở kết luận` / `Chưa phát hiện dấu hiệu AI theo mô hình này`), thời gian xử lý và cảnh báo giới hạn (`app.py`) | **Kiệt** | **Hoàn thành** |
| 2 | Mô phỏng thử nén JPEG (`90 / 75 / 50`) & `Resize 50%` trực tiếp trên UI + kiểm tra hàng loạt xuất báo cáo `.csv` | **Kiệt** | **Hoàn thành** |
| 3 | Pipeline đánh giá không rò rỉ theo cụm ảnh gốc `group_id`: khóa ngưỡng trên `val`, báo cáo **ma trận `2×3`**, `Recall AI toàn lớp`, `Coverage`, `Balanced Accuracy`, **`95% CI` cluster bootstrap theo `1.200` ảnh gốc**, kiểm toán tách latency CPU/GPU/UI và chẩn đoán `NPR` trên `val` | **Kiệt** | **Hoàn thành** |
| 4 | Đóng gói tái lập thực nghiệm (commit, môi trường, lệnh chạy, manifest/split/license, SHA-256 checkpoint, `thresholds.json`, log từng ảnh) + bộ 10 ảnh minh họa có đủ lỗi FP/FN và lưỡng lự | **Kiệt** | **Hoàn thành** |
| 5 | Cập nhật tài liệu mô tả người dùng, tình huống sử dụng, dữ liệu đánh giá và giới hạn phạm vi đúng theo ma trận `2×3` | **Bảo Khang** | **Đang cập nhật theo bảng số liệu mới** |
| 6 | Cập nhật slide & video thao tác ngắn dùng đúng nhãn UI mới, ma trận `2×3` và giới hạn hệ thống | **Khánh Linh, Vĩ Khang** | **Đang cập nhật theo bản demo mới** |

---

## 2. Lưu Trữ Dữ Liệu, Trọng Số (SHA-256) & Gói Tái Lập (Google Drive Chung)

- **Thư mục dự án nhóm (`OPC | Team ScamCure`):** [https://drive.google.com/drive/folders/1QzXnvAk2DAXrBsrUel97S1bzYSKPOhSa](https://drive.google.com/drive/folders/1QzXnvAk2DAXrBsrUel97S1bzYSKPOhSa)
- **Thư mục sản phẩm & dữ liệu (`OPC | Team ScamCure / ScamCure Product`):** [https://drive.google.com/drive/folders/1y1ARQ9EbJvJLC5mebjoYu7NKjiL291MA](https://drive.google.com/drive/folders/1y1ARQ9EbJvJLC5mebjoYu7NKjiL291MA)
  - `manifests/`: `dataset_manifest_v1.csv`, `dataset_manifest_v2_degraded.csv` (`11.995` bản ghi = `1.199` cụm `val` × 5 + `1.200` cụm `test` × 5; bảo toàn `group_id` và `split`).
  - `datasets/curated_v1/` & `datasets/degraded_v2/`: Ảnh lấy từ benchmark nghiên cứu [GenImage](https://github.com/GenImage-Dataset/GenImage) (chỉ phục vụ nghiên cứu phi thương mại theo điều khoản ImageNet / GenImage CC BY-NC-SA 4.0).
  - `weights/` (trọng số pretrained gốc, không fine-tune):
    - `fc_weights.pth` (`UFD`, `4.173 bytes`): SHA-256 `477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847`
    - `NPR.pth` (`NPR`, `17.393.733 bytes`): SHA-256 `3939297e9399e0b992f87211610769d87d899de50d56da0204d6cbda2d483a53`
  - `outputs/preds/` & `outputs/reports/`: Log điểm số từng ảnh và trọn bộ báo cáo JSON/Markdown/CSV.
  - `demo_examples_20_12/`: **10 ảnh minh họa định tính** (`demo_examples_manifest.csv`) gồm cả ca khớp, bất đồng, lưỡng lự, cảnh báo nhầm (`FP`) và bỏ lọt (`FN`) — **chỉ dùng minh họa hành vi giao diện, không dùng để suy rộng hiệu năng**.

---

## 3. Kết Quả Thực Nghiệm Chuẩn Hóa (Ma Trận `2×3`, Cluster Bootstrap `95% CI` & Latency)

### 3.1. Thiết kế dữ liệu, tiền xử lý & kỷ luật `val` / `test`
- **Tiền xử lý đồng nhất định dạng:** Ảnh gốc trong GenImage có ảnh thật `100% JPEG` còn ảnh AI `100% PNG`. Pipeline `prepare_genimage.py` đồng nhất cả hai lớp về `512×512 px`, `JPEG quality=95` để tránh học đường tắt theo đuôi file. *Lưu ý:* bước này đồng nhất định dạng lưu trữ chứ **không chứng minh đã triệt tiêu mọi sai lệch dữ liệu**, đồng thời có thể làm biến đổi các dấu vết pixel tần số cao.
- **Chọn ngưỡng trên `val` (`1.199` cụm ảnh gốc: `600 real`, `299 stable_diffusion_v1_4`, `300 biggan`):** Khóa `configs/thresholds.json` với tiêu chí mục tiêu `FPR <= 5%` trên `val original` (`UFD: [0.005306, 0.131646]`; `NPR: [0.000001, 0.140000]`).
- **Đánh giá trên `test` (`1.200` cụm ảnh gốc `group_id`: `600 real`, `300 midjourney`, `300 wukong` × 5 điều kiện = `6.000` bản ghi):** Không tinh chỉnh lại ngưỡng trên `test`. Mọi khoảng tin cậy `[95% CI]` dưới đây được tính bằng **Cluster Bootstrap (`B = 1.000`) theo `1.200` cụm `group_id`** (giữ cả 5 biến thể của cùng ảnh gốc trong một cụm). Số gộp `6.000` dòng phản ánh hỗn hợp 5 điều kiện thực nghiệm đã chọn, không phải phân phối ngoài thực tế.

<!-- BEGIN_AUTO_GENERATED_METRICS -->
*(Khối bảng số liệu dưới đây được sinh tự động 100% từ lệnh đơn `evaluation/reproduce_all_reports.py` — Python `3.12.16`, NumPy `2.2.6`, scikit-learn `1.6.1`, `numpy.random.default_rng (PCG64)`, `B=1000`, `seed=42`, thứ tự cụm `lexicographical_sorted_group_id`; không chỉnh tay bất kỳ cận CI nào).* 

### 3.2. Ma trận quyết định `2×3` trên toàn bộ tập `test` (`1.200` cụm ảnh gốc / `6.000` bản ghi)

| Mô hình & Ngưỡng khóa (`val`) | Lớp nhãn thật (`N`, `n_groups`) | `Chưa phát hiện dấu hiệu AI theo mô hình này` | `Chưa đủ cơ sở kết luận` | `Có dấu hiệu ảnh AI` | `Coverage [95% CI]` & Chỉ số phụ trợ |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`UFD`** `[0.005306, 0.131646]` | **Ảnh thật (`0`)** (`3000`, `600` gốc) | `2111` (70.37% `[66.98%, 73.52%]`) | `768` (25.60% `[22.69%, 28.49%]`) | **`121` — FPR 4.03% `[2.76%, 5.56%]`** | Coverage: **67.70% `[65.42%, 69.98%]`**<br>ROC-AUC: `0.6570` \| AP: `0.6428` |
| **`UFD`** `[0.005306, 0.131646]` | **Ảnh AI (`1`)** (`3000`, `600` gốc) | **`1453` — FN 48.43% `[44.58%, 52.09%]`** | `1170` (39.00% `[35.70%, 42.41%]`) | **`377` — Recall toàn lớp 12.57% `[10.26%, 15.05%]`** | Decided Recall: `20.60%`<br>Balanced Acc (toàn lớp / decided): `41.47%` / `57.59%` |
| **`NPR`** `[0.000001, 0.140000]` | **Ảnh thật (`0`)** (`3000`, `600` gốc) | `2660` (88.67% `[86.93%, 90.33%]`) | `239` (7.97% `[6.60%, 9.40%]`) | **`101` — FPR 3.37% `[2.48%, 4.31%]`** | Coverage: **93.10% `[92.22%, 93.98%]`**<br>ROC-AUC: `0.4915` \| AP: `0.4991` |
| **`NPR`** `[0.000001, 0.140000]` | **Ảnh AI (`1`)** (`3000`, `600` gốc) | **`2712` — FN 90.40% `[88.79%, 92.00%]`** | `175` (5.83% `[4.81%, 6.95%]`) | **`113` — Recall toàn lớp 3.77% `[2.88%, 4.77%]`** | Decided Recall: `4.00%`<br>Balanced Acc (toàn lớp / decided): `46.22%` / `50.17%` |

### 3.3. Tách riêng theo từng điều kiện `degradation` (`1.200` cụm ảnh gốc / điều kiện)

*Lưu ý: Mốc `FPR <= 5%` là mục tiêu chọn ngưỡng trên `val original`, **không phải bảo đảm** trên `test`.*

| Điều kiện | `UFD` ROC-AUC | `UFD` Recall AI toàn lớp `[95% CI]` | `UFD` FN% (AI) | `UFD` FPR Real `[95% CI]` | `UFD` Coverage | `NPR` ROC-AUC | `NPR` Recall AI toàn lớp `[95% CI]` | `NPR` FN% (AI) | `NPR` FPR Real `[95% CI]` | `NPR` Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | `0.6695` | 12.83% `[10.34%, 15.50%]` | `50.33%` | 4.00% `[2.57%, 5.70%]` | `70.42%` | `0.4772` | 3.33% `[2.06%, 4.78%]` | `90.83%` | 3.50% `[2.04%, 4.99%]` | `92.00%` |
| `jpeg_90` | `0.6496` | 12.17% `[9.61%, 14.72%]` | `48.67%` | 4.17% `[2.67%, 5.96%]` | `67.17%` | `0.4637` | 6.00% `[4.22%, 7.96%]` | `86.67%` | 7.33% `[5.29%, 9.48%]` *(>5%)* | `89.42%` |
| `jpeg_75` | `0.6436` | 12.00% `[9.33%, 14.51%]` | `47.83%` | 3.83% `[2.39%, 5.65%]` | `65.67%` | `0.5060` | 2.83% `[1.66%, 4.34%]` | `91.00%` | 1.50% `[0.64%, 2.66%]` | `93.92%` |
| `jpeg_50` | `0.6496` | 14.33% `[11.65%, 16.99%]` | `44.50%` | 5.50% `[3.76%, 7.40%]` *(>5%)* | `65.42%` | `0.5052` | 1.17% `[0.34%, 2.07%]` | `95.83%` | 0.67% `[0.16%, 1.40%]` | `97.25%` |
| `resize_50pct` | `0.6730` | 11.50% `[9.15%, 14.01%]` | `50.83%` | 2.67% `[1.50%, 4.07%]` | `69.83%` | `0.5054` | 5.50% `[3.68%, 7.39%]` | `87.67%` | 3.83% `[2.38%, 5.48%]` | `92.92%` |

### 3.4. Tách riêng theo từng `generator` trên `test` (`Prevalence AI = 33.33%`, dùng chung `600` cụm `real`)

| Generator & Phạm vi | Cụm gốc (`Real+AI`) | `UFD` ROC-AUC | `UFD` AP | `UFD` Recall AI toàn lớp `[95% CI]` | `UFD` FN% (AI) | `UFD` Bal. Acc (toàn lớp) | `NPR` ROC-AUC | `NPR` Recall AI toàn lớp `[95% CI]` | `NPR` FN% (AI) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `midjourney__original` | `600+300` | `0.5472` | `0.3836` | 6.00% `[3.62%, 9.00%]` | `66.67%` | `39.83%` | `0.4532` | 1.33% `[0.33%, 2.71%]` | `95.33%` |
| `midjourney__all_degradations` | `600+300` | `0.5378` | `0.3672` | 5.67% `[3.41%, 7.95%]` | `65.53%` | `38.02%` | `0.4707` | 1.93% `[1.05%, 3.00%]` | `94.27%` |
| `wukong__original` | `600+300` | `0.7918` | `0.6199` | 19.67% `[15.91%, 24.58%]` | `34.00%` | `46.67%` | `0.5011` | 5.33% `[3.14%, 8.19%]` | `86.33%` |
| `wukong__all_degradations` | `600+300` | `0.7763` | `0.5887` | 19.47% `[15.56%, 24.10%]` | `31.33%` | `44.92%` | `0.5123` | 5.60% `[4.14%, 7.27%]` | `86.53%` |
<!-- END_AUTO_GENERATED_METRICS -->

> **Nhận xét trọng tâm cho Poster / Video (theo góp ý của Thầy Bách):**
> - Luôn giữ **`Recall AI toàn lớp` (`12.57%` ở `UFD`, `3.77%` ở `NPR`)** và **tỷ lệ `Chưa đủ cơ sở kết luận` (`39.00%` trên ảnh AI ở `UFD`)** ở vị trí chính. `FPR` thấp không chứng minh hệ thống nhận biết ảnh AI tốt; nhánh *`Chưa phát hiện dấu hiệu AI theo mô hình này`* tuyệt đối không được diễn giải thành ảnh thật.
> - **Giả thuyết làm việc & Phép đối chứng còn thiếu cho `NPR`:** Phép kiểm sơ bộ (`sanity check`) trên tập `val` cho thấy điểm `NPR` không hằng số hay đảo dấu đồng loạt, nhưng **chưa đủ để chứng minh cách nạp checkpoint/tiền xử lý khớp hoàn toàn bài báo gốc hay tách biệt tác động của bước `512×512 JPEG95` khỏi `domain shift` (`ProGAN → Diffusion`)**. Hiệu năng thấp của `NPR` trên `test` (`ROC-AUC = 0.4915`) hiện được ghi nhận là **giả thuyết làm việc**; để kết luận chắc chắn cần bổ sung 3 phép đối chứng nêu trong `evaluation/diagnose_npr_val.py` (chạy repo NPR gốc trên tập chuẩn ProGAN của tác giả; đối chứng `2×2` giữa ảnh thô PNG gốc và ảnh `512×512 JPEG95` trên cùng `group_id` của `val`; và đối chứng chế độ cắt/co giãn trên ảnh gốc chưa ép vuông).

### 3.5. Đối chiếu Latency: Tách bạch CPU vs GPU & Throughput Batch vs UI 1 Ảnh

- **Giải thích chênh lệch trong báo cáo cũ (`819.23 ms` vs `50.08 ms`):** File `preds_ufd_v2.csv` được chạy với cờ `--reuse-preds-csv preds_ufd_v1.csv`, kết hợp `2.399` ảnh `original` chạy trên **CPU (`batch=32`, mean `3.913,01 ms`)** với `9.596` ảnh biến thể chạy trên **NVIDIA T4 GPU (`batch=64`, mean `50,08 ms`)**. Trên `6.000` dòng `test` (`1.200` CPU + `4.800` GPU), phép gộp tạo ra trung bình lai `(1200 × 3895.04 + 4800 × 50.28) / 6000 = 819.23 ms` (`p95 = 3.902,44 ms`). Hiện `run_inference.py`, `metrics.py` và `benchmark_latency.py` đã tách hẳn theo cột `device` và `batch_size`.
- **Bảng tốc độ sau khi tách đúng phần cứng & chế độ đo (Colab Linux VM — NVIDIA Tesla T4 15GB VRAM / Intel Xeon 2 vCPU):**

| Mô hình & Phần cứng | Loại phép đo & Quy ước (`np.percentile` tuyến tính, sau warm-up) | Cỡ mẫu (`n`) | `mean` | `p50` | `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`UFD` — NVIDIA T4 GPU** | **Throughput quy đổi batch** (`batch=64`, `total_batch_ms / 64`) | `9.596` (`4.800` test) | `50.08 ms/ảnh` (`50.28` test) | `50.19 ms` | `50.57 ms` |
| **`UFD` — CPU (2 vCPU)** | **Throughput quy đổi batch** (`batch=32`, `total_batch_ms / 32`) | `2.399` (`1.200` test) | `3.913,01 ms/ảnh` (`3.895,04` test) | `3.900,78 ms` | `4.025,71 ms` |
| **`NPR` — NVIDIA T4 GPU** | **Throughput quy đổi batch** (`batch=64`, `total_batch_ms / 64`) | `11.995` (`6.000` test) | `2.34 ms/ảnh` (`2.33` test) | `2.31 ms` | `2.47 ms` |
| **`UFD` — NVIDIA T4 GPU** | **Quan sát đơn lẻ trên UI** (`batch=1`, chưa đo hệ thống) | `n = 1` | `148.83 ms` (1 lần bấm) | — | — |
| **`NPR` — NVIDIA T4 GPU** | **Quan sát đơn lẻ trên UI** (`batch=1`, chưa đo hệ thống) | `n = 1` | `13.31 ms` (1 lần bấm) | — | — |
| **`UFD` — CPU (2 vCPU)** | **Quan sát đơn lẻ trên UI** (`batch=1`, không bật GPU) | `n = 1` | `4688.65 ms` (1 lần bấm) | — | — |

> **Chưa xác nhận latency 1 ảnh trên UI.** Ba dòng trên chỉ là các lần bấm đơn lẻ ghi từ ảnh chụp màn hình, không có warm-up, phân vị hay cỡ mẫu. Cần chạy `evaluation/benchmark_latency.py --live-benchmark` (đo cả đọc file, tiền xử lý, suy luận) trên T4 trước khi dùng con số UI trong poster hoặc video. Không quảng bá "kết quả tức thì" dựa trên throughput batch.

---

## 4. Hướng Dẫn Chạy & Tái Lập Thực Nghiệm

### 4.1. Chạy giao diện Web Gradio trên Google Colab GPU
1. Mở `data_pipeline/colab_stage2_experiments.ipynb` trên [Google Colab](https://colab.research.google.com/) và chọn **Runtime → Change runtime type → `T4 GPU`**.
2. Chạy **Bước 1** (Mount Drive), **Bước 2** (Clone repo `main`), **Bước 3** (`pip install -r requirements_colab.txt`), sau đó chạy **Bước 9**:
   ```bash
   python app.py --share
   ```
3. Các chế độ chạy `app.py`:
   ```bash
   python app.py --share                # Mặc định: đối chiếu song song UFD + NPR
   python app.py --model ufd --share    # Chỉ chạy UFD
   python app.py --model npr --share    # Chỉ chạy NPR
   python app.py --model mock           # Chạy thử luồng giao diện không cần GPU
   ```

### 4.2. Một lệnh đơn duy nhất tái lập tất định 100% bảng `metrics` `2×3`, `95% CI`, `latency` & `NPR` (`val`)
```bash
# Khóa phiên bản thư viện bằng requirements_eval_lock.txt (Python 3.12, numpy==2.2.6, scikit-learn==1.6.1)
uv run --python 3.12 --with-requirements requirements_eval_lock.txt \
    python evaluation/reproduce_all_reports.py \
    --manifest-csv ../manifests/dataset_manifest_v2_degraded.csv \
    --ufd-preds ../logs/per_image_eval_log_ufd_v2.csv \
    --npr-preds ../logs/per_image_eval_log_npr_v2.csv \
    --thresholds-path configs/thresholds.json \
    --n-bootstrap 1000 \
    --bootstrap-seed 42 \
    --output-dir ../reports \
    --sync-readme README.md
```

---

## 5. Cấu Trúc Mã Nguồn
- `app.py`: Giao diện Gradio 3 Tab với 3 nhãn quyết định thận trọng và cảnh báo giới hạn sử dụng.
- `contracts.py` & `configs/thresholds.json`: Hợp đồng `BaseDetector`, hằng số nhãn chuẩn và cặp ngưỡng khóa từ `val`.
- `detectors/`: `ufd_detector.py`, `npr_detector.py`, `mock_detector.py`, `run_inference.py` (ghi đủ `device` và `batch_size`).
- `data_pipeline/`: `download_genimage_subset.py`, `prepare_genimage.py`, `degradation.py`, `manifest_utils.py`, `sample_manifest.csv`, và 2 notebook Colab.
- `evaluation/`: `threshold_tuning.py` (chỉ trên `val`), `metrics.py` (ma trận `2×3` + `95% CI` theo `group_id`), `compare_models.py`, `benchmark_latency.py`, `diagnose_npr_val.py`.
