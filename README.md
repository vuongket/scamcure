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

### 3.2. Ma trận quyết định `2×3` trên toàn bộ tập `test` (`1.200` cụm ảnh gốc / `6.000` bản ghi)

| Mô hình & Ngưỡng khóa | Lớp nhãn thật (`N`, `n_groups`) | `Chưa phát hiện dấu hiệu AI theo mô hình này` | `Chưa đủ cơ sở kết luận` | `Có dấu hiệu ảnh AI` | `Coverage [95% CI]` & Chỉ số phụ trợ |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`UFD`** `[0.005306, 0.131646]` | **Ảnh thật (`0`)** (`3.000`, `600` gốc) | `2.111` (`70.37%`) | `768` (`25.60%`) | **`121` — FPR `4.03%` `[2.74%, 5.53%]`** | Coverage: **`67.70%`** `[65.30%, 69.98%]`<br>ROC-AUC: `0.6570` \| AP: `0.6428` |
| **`UFD`** `[0.005306, 0.131646]` | **Ảnh AI (`1`)** (`3.000`, `600` gốc) | **`1.453` — FN `48.43%` `[44.93%, 52.08%]`** | `1.170` (`39.00%`) | **`377` — Recall toàn lớp `12.57%` `[10.18%, 14.88%]`** | Decided Recall: `20.60%` *(chỉ trên phần đã kết luận)*<br>Balanced Acc (toàn lớp / decided): `41.47%` / `57.59%` |
| **`NPR`** `[0.000001, 0.140000]` | **Ảnh thật (`0`)** (`3.000`, `600` gốc) | `2.660` (`88.67%`) | `239` (`7.97%`) | **`101` — FPR `3.37%` `[2.47%, 4.33%]`** | Coverage: **`93.10%`** `[92.25%, 93.98%]`<br>ROC-AUC: `0.4915` \| AP: `0.4991` |
| **`NPR`** `[0.000001, 0.140000]` | **Ảnh AI (`1`)** (`3.000`, `600` gốc) | **`2.712` — FN `90.40%` `[88.75%, 92.03%]`** | `175` (`5.83%`) | **`113` — Recall toàn lớp `3.77%` `[2.86%, 4.73%]`** | Decided Recall: `4.00%`<br>Balanced Acc (toàn lớp / decided): `46.22%` / `50.17%` |

> **Nhận xét trọng tâm:** `FPR` thấp (`4.03%` ở `UFD`, `3.37%` ở `NPR`) **không đồng nghĩa hệ thống nhận biết ảnh AI tốt**, vì cả hai mô hình (vốn chỉ huấn luyện trên ProGAN) bỏ sót tỷ lệ lớn ảnh Diffusion sang nhánh chưa phát hiện (`48.43%` ở `UFD`, `90.40%` ở `NPR`).

### 3.3. Tách riêng theo từng điều kiện `degradation` (`1.200` ảnh gốc / điều kiện)

*Lưu ý: Mục tiêu `FPR <= 5%` khi chọn ngưỡng trên `val` **không phải bảo đảm** trên mọi điều kiện `test` — cụ thể `UFD` ở `jpeg_50` có `FPR = 5.50%` và `NPR` ở `jpeg_90` có `FPR = 7.33%`.*

| Điều kiện (`n_groups = 1.200`) | `UFD` ROC-AUC | `UFD` Recall AI toàn lớp | `UFD` AI về nhánh chưa phát hiện (`FN%`) | `UFD` FPR Real toàn lớp | `UFD` Coverage | `NPR` ROC-AUC | `NPR` Recall AI toàn lớp | `NPR` AI về nhánh chưa phát hiện (`FN%`) | `NPR` FPR Real toàn lớp | `NPR` Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`original`** (`512×512`, JPEG 95) | `0.6695` | **`12.83%`** | `50.33%` | `4.00%` | `70.42%` | `0.4772` | **`3.33%`** | `90.83%` | `3.50%` | `92.00%` |
| `jpeg_90` | `0.6496` | `12.17%` | `48.67%` | `4.17%` | `67.17%` | `0.4637` | `6.00%` | `86.67%` | **`7.33%`** *(>5%)* | `89.42%` |
| `jpeg_75` | `0.6436` | `12.00%` | `47.83%` | `3.83%` | `65.67%` | `0.5060` | `2.83%` | `91.00%` | `1.50%` | `93.92%` |
| `jpeg_50` | `0.6496` | `14.33%` | `44.50%` | **`5.50%`** *(>5%)* | `65.42%` | `0.5052` | `1.17%` | `95.83%` | `0.67%` | `97.25%` |
| `resize_50pct` (`256×256`) | `0.6730` | `11.50%` | `50.83%` | `2.67%` | `69.83%` | `0.5054` | `5.50%` | `87.67%` | `3.83%` | `92.92%` |

### 3.4. Tách riêng theo từng `generator` trên `test` (`Prevalence AI = 33.33%`, dùng chung `600` cụm `real`)

*Lưu ý: Mỗi lát cắt ghép `600` cụm `real` với `300` cụm AI (`Prevalence AI = 33.33%`), nên không dùng `Accuracy` thô làm chỉ số chính và không cộng hai dòng như hai tập độc lập.*

| Lát cắt Generator (`n_groups`) | Phạm vi | `UFD` ROC-AUC | `UFD` AP | `UFD` Recall AI toàn lớp | `UFD` FN% (AI) | `UFD` Bal. Acc (toàn lớp) | `NPR` ROC-AUC | `NPR` AP | `NPR` Recall AI toàn lớp | `NPR` FN% (AI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`midjourney` vs `real`** (`600+300`) | `original` (`n=900`) | `0.5472` | `0.3836` | **`6.00%`** | `67.33%` | `39.75%` | `0.4532` | `0.3228` | **`1.33%`** | `94.00%` |
| **`midjourney` vs `real`** (`600+300`) | `5 điều kiện` (`n=4500`) | `0.5378` | `0.3672` | **`5.67%`** | `65.53%` | `38.02%` | `0.4707` | `0.3261` | **`1.93%`** | `94.27%` |
| **`wukong` vs `real`** (`600+300`) | `original` (`n=900`) | `0.7918` | `0.6199` | **`19.67%`** | `33.33%` | `46.58%` | `0.5011` | `0.3383` | **`5.33%`** | `87.67%` |
| **`wukong` vs `real`** (`600+300`) | `5 điều kiện` (`n=4500`) | `0.7763` | `0.5887` | **`19.47%`** | `31.33%` | `44.92%` | `0.5123` | `0.3443` | **`5.60%`** | `86.53%` |

*(Chẩn đoán bổ sung trên riêng tập `val` bằng `evaluation/diagnose_npr_val.py`: trên cùng ảnh `curated_v1` `512×512 JPEG95`, `NPR` vẫn đạt **`ROC-AUC = 0.7317`** ở `biggan vs real` nhưng chỉ đạt `0.3783` ở `stable_diffusion_v1_4 vs real` — xác nhận cực tính nhãn/checkpoint nạp đúng, và sự suy giảm của `NPR` trên `test` đến từ tổ hợp lệch miền ProGAN → Diffusion cùng tiền xử lý chứ không thể quy kết đơn lẻ cho nén JPEG.)*

### 3.5. Đối chiếu Latency: Tách bạch CPU vs GPU & Throughput Batch vs UI 1 Ảnh

- **Giải thích chênh lệch trong báo cáo cũ (`819.23 ms` vs `50.08 ms`):** File `preds_ufd_v2.csv` được chạy với cờ `--reuse-preds-csv preds_ufd_v1.csv`, kết hợp `2.399` ảnh `original` chạy trên **CPU (`batch=32`, mean `3.913,01 ms`)** với `9.596` ảnh biến thể chạy trên **NVIDIA T4 GPU (`batch=64`, mean `50,08 ms`)**. Trên `6.000` dòng `test` (`1.200` CPU + `4.800` GPU), phép gộp tạo ra trung bình lai `(1200 × 3895.04 + 4800 × 50.28) / 6000 = 819.23 ms` (`p95 = 3.902,44 ms`). Hiện `run_inference.py`, `metrics.py` và `benchmark_latency.py` đã tách hẳn theo cột `device` và `batch_size`.
- **Bảng tốc độ sau khi tách đúng phần cứng & chế độ đo (Colab Linux VM — NVIDIA Tesla T4 15GB VRAM / Intel Xeon 2 vCPU):**

| Mô hình & Phần cứng | Loại phép đo & Quy ước (`np.percentile` tuyến tính, sau warm-up) | Cỡ mẫu (`n`) | `mean` | `p50` | `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`UFD` — NVIDIA T4 GPU** | **Throughput quy đổi batch** (`batch=64`, `total_batch_ms / 64`) | `9.596` (`4.800` test) | `50.08 ms/ảnh` (`50.28` test) | `50.19 ms` | `50.57 ms` |
| **`UFD` — CPU (2 vCPU)** | **Throughput quy đổi batch** (`batch=32`, `total_batch_ms / 32`) | `2.399` (`1.200` test) | `3.913,01 ms/ảnh` (`3.895,04` test) | `3.900,78 ms` | `4.025,71 ms` |
| **`NPR` — NVIDIA T4 GPU** | **Throughput quy đổi batch** (`batch=64`, `total_batch_ms / 64`) | `11.995` (`6.000` test) | `2.34 ms/ảnh` (`2.33` test) | `2.31 ms` | `2.47 ms` |
| **`UFD` — NVIDIA T4 GPU** | **Latency 1 yêu cầu đơn lẻ trên UI** (`batch=1`, bấm lẻ trên Tab 1) | Thực đo UI | `~80 – 150 ms/yêu cầu` | — | — |
| **`NPR` — NVIDIA T4 GPU** | **Latency 1 yêu cầu đơn lẻ trên UI** (`batch=1`, bấm lẻ trên Tab 1) | Thực đo UI | `~10 – 15 ms/yêu cầu` | — | — |
| **`UFD` — CPU (2 vCPU)** | **Latency 1 yêu cầu đơn lẻ trên UI** (`batch=1`, không bật GPU) | Thực đo UI | `~4.600 – 4.700 ms/yêu cầu` | — | — |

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

### 4.2. Lệnh tái lập toàn bộ bảng `metrics` `2×3`, kiểm toán `latency` & chẩn đoán `NPR` (`val`)
```bash
# 1. Xuất ma trận 2x3, Recall toàn lớp, Balanced Accuracy & 95% CI cluster bootstrap theo group_id
python evaluation/metrics.py \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/dataset_manifest_v2_degraded.csv" \
    --preds-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_ufd_v2.csv" \
                "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_npr_v2.csv" \
    --thresholds-path configs/thresholds.json \
    --split test \
    --check-calibration-on-val \
    --output-dir outputs/reports

# 2. Xuất báo cáo đối chiếu song song UFD vs NPR & 20 mẫu lỗi tiêu biểu
python evaluation/compare_models.py \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/dataset_manifest_v2_degraded.csv" \
    --ufd-preds "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_ufd_v2.csv" \
    --npr-preds "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_npr_v2.csv" \
    --thresholds-path configs/thresholds.json \
    --split test \
    --output-dir outputs/reports

# 3. Kiểm toán tách latency CPU vs GPU và (tùy chọn --live-benchmark) đo Batch Throughput vs UI 1 ảnh
python evaluation/benchmark_latency.py \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/dataset_manifest_v2_degraded.csv" \
    --preds-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_ufd_v2.csv" \
                "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_npr_v2.csv" \
    --output-dir outputs/reports

# 4. Chẩn đoán có kiểm soát NPR (SHA-256 checkpoint, cực tính nhãn, tiền xử lý) CHỈ TRÊN tập val
python evaluation/diagnose_npr_val.py \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/dataset_manifest_v2_degraded.csv" \
    --npr-preds-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_npr_v2.csv" \
    --ufd-weights "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/weights/fc_weights.pth" \
    --npr-weights "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/weights/NPR.pth" \
    --output-dir outputs/reports
```

---

## 5. Cấu Trúc Mã Nguồn
- `app.py`: Giao diện Gradio 3 Tab với 3 nhãn quyết định thận trọng và cảnh báo giới hạn sử dụng.
- `contracts.py` & `configs/thresholds.json`: Hợp đồng `BaseDetector`, hằng số nhãn chuẩn và cặp ngưỡng khóa từ `val`.
- `detectors/`: `ufd_detector.py`, `npr_detector.py`, `mock_detector.py`, `run_inference.py` (ghi đủ `device` và `batch_size`).
- `data_pipeline/`: `download_genimage_subset.py`, `prepare_genimage.py`, `degradation.py`, `manifest_utils.py`, `sample_manifest.csv`, và 2 notebook Colab.
- `evaluation/`: `threshold_tuning.py` (chỉ trên `val`), `metrics.py` (ma trận `2×3` + `95% CI` theo `group_id`), `compare_models.py`, `benchmark_latency.py`, `diagnose_npr_val.py`.
