# ScamCure — Phát Hiện Ảnh Tĩnh Do AI Tạo & Deepfake (`UFD` vs `NPR`)

Ứng dụng web và pipeline đánh giá khoa học phát hiện **ảnh tĩnh** có dấu hiệu do AI tạo / chỉnh sửa deepfake, đối chiếu giữa mô hình nền **`UFD` ([UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) — CVPR 2023, `CLIP:ViT-L/14` đóng băng + `fc_weights.pth`)** và mô hình đối chiếu **`NPR` ([Neighboring Pixel Relationships](https://github.com/chuangchuangtan/NPR-DeepfakeDetection) — CVPR 2024, `NPR.pth`)**.

> **⚠️ Giới hạn sử dụng quan trọng:**
> Kết quả của hệ thống chỉ cung cấp **Điểm nghi ngờ** (`score`, không phải xác suất đã hiệu chỉnh) trên từng bức ảnh tĩnh. **Một bức ảnh bị detector nghi ngờ KHÔNG đủ cơ sở để kết luận một người dùng, tài khoản hay giao dịch là lừa đảo** (và điểm nghi ngờ thấp cũng không bảo chứng giao dịch an toàn). Người dùng bắt buộc kiểm chứng độc lập nguồn gốc ảnh, ngữ cảnh và thông tin giao dịch.

---

## 1. Danh Sách Chức Năng Tối Thiểu (Bản Đầu 20/12) & Phân Công Nhóm

Nhóm chốt phạm vi **ảnh tĩnh** ổn định trước khi mở rộng bất kỳ tính năng mới nào:

| # | Hạng mục / Chức năng tối thiểu (MVP 20/12) | Người phụ trách | Trạng thái |
| :-: | :--- | :--- | :---: |
| 1 | Tải ảnh tĩnh (1 ảnh & nhiều ảnh), chạy detector nền (`UFD`) + đối chiếu (`NPR`), hiển thị **Điểm nghi ngờ**, kết luận 3 mức (có vùng *Chưa đủ cơ sở kết luận*), `latency_ms` và cảnh báo giới hạn kết luận lừa đảo (`app.py`) | **Kiệt** | **Hoàn thành** |
| 2 | Mô phỏng thử nén JPEG (`90 / 75 / 50`) & `Resize 50%` trực tiếp trên giao diện + xuất báo cáo `.csv` | **Kiệt** | **Hoàn thành** |
| 3 | Chuẩn bị tập dữ liệu GenImage có nhãn & nguồn rõ ràng, bảo toàn `group_id`/`split` cho mọi biến thể, khóa ngưỡng trên `val` (không chỉnh ngưỡng trên `test`), xuất ma trận nhầm lẫn, tỷ lệ cảnh báo nhầm (`FPR`) & log thời gian | **Kiệt** | **Hoàn thành** |
| 4 | Hướng dẫn cài đặt, chạy demo tái lập trên Google Colab GPU và đóng gói bộ 10 ảnh mẫu kiểm thử (Đúng / Sai / Chưa kết luận rõ) | **Kiệt** | **Hoàn thành** |
| 5 | Quay video demo & làm slide thuyết trình dựa trực tiếp trên chức năng demo thật và bộ ảnh mẫu thực tế | **Khánh Linh, Vĩ Khang** | **Đang thực hiện (dùng bản demo này)** |
| 6 | Viết tài liệu 1 trang mô tả người dùng mục tiêu, tình huống sử dụng, dữ liệu đánh giá và giới hạn hệ thống | **Bảo Khang** | **Đang thực hiện (khớp số liệu thực nghiệm)** |

---

## 2. Lưu Trữ Dữ Liệu Có Nhãn/Nguồn, Trọng Số & Báo Cáo (Google Drive Chung)

Toàn bộ ảnh, manifest, trọng số `.pth` và báo cáo đánh giá được lưu trữ tập trung tại:
- **Thư mục dự án nhóm (`OPC | Team ScamCure`):** [https://drive.google.com/drive/folders/1QzXnvAk2DAXrBsrUel97S1bzYSKPOhSa](https://drive.google.com/drive/folders/1QzXnvAk2DAXrBsrUel97S1bzYSKPOhSa)
- **Thư mục sản phẩm & dữ liệu (`OPC | Team ScamCure / ScamCure Product`):** [https://drive.google.com/drive/folders/1y1ARQ9EbJvJLC5mebjoYu7NKjiL291MA](https://drive.google.com/drive/folders/1y1ARQ9EbJvJLC5mebjoYu7NKjiL291MA)
  - `demo_examples_20_12/`: **Bộ 10 ảnh ví dụ kiểm thử nhanh kèm nhãn, nguồn và kết quả thực tế (`demo_examples_manifest.csv`)** — gồm đủ các ca **Đúng**, **Sai (cảnh báo nhầm FP & bỏ lọt FN)** và **Chưa đủ cơ sở kết luận**.
  - `datasets/curated_v1/` (`2.399` ảnh gốc chuẩn hóa `512×512 JPEG q95`) & `datasets/degraded_v2/` (`9.596` ảnh biến thể nén/resize).
  - `manifests/`: `dataset_manifest_v1.csv`, `dataset_manifest_v2_degraded.csv` (10 cột chuẩn, giữ nguyên `group_id` và `split` cho mọi biến thể cùng ảnh), `audit_raw_v1.json`, `audit_curated_v1.json`.
  - `weights/`: `fc_weights.pth` (`UFD`) & `NPR.pth` (`NPR`).
  - `outputs/reports/`: `metrics_ufd_test.md`, `metrics_npr_test.md`, `compare_ufd_vs_npr_test.md`, `threshold_tuning_val.json`, `calibration_*_val.png`, `representative_errors_top20_test.csv`, `milestone3_report_and_error_analysis.md`.

---

## 3. Kết Quả Đánh Giá, Ma Trận Nhầm Lẫn, Thử Nén/Resize & Log Thời Gian

### 3.1. Nguồn dữ liệu & Kỷ luật `val` / `test`
- **Nguồn dữ liệu:** Tập con từ benchmark công khai [GenImage](https://github.com/GenImage-Dataset/GenImage) (ảnh thật từ ImageNet; ảnh AI từ 4 generator), đã đồng nhất cả hai lớp về **`512×512 px`, `JPEG quality=95`** để khử sai lệch định dạng gốc (ảnh thật `100% JPG` vs ảnh AI `100% PNG`).
- **Phân tách không rò rỉ:**
  - `split == "val"` (`1.199` ảnh gốc: `real` + `stable_diffusion_v1_4` + `biggan`): dùng duy nhất để khóa ngưỡng `[low, high]` với mục tiêu khống chế tỷ lệ cảnh báo nhầm ảnh thật `FPR <= 5%` và kiểm tra calibration (`ECE(UFD) = 0.2652`, `ECE(NPR) = 0.4880` → giữ nhãn **"Điểm nghi ngờ"**).
  - `split == "test"` (`1.200` ảnh gốc × 5 mức `original / jpeg_90 / jpeg_75 / jpeg_50 / resize_50pct` = **`6.000` mẫu**: `real` + 2 generator chưa thấy **`midjourney`**, **`wukong`**): giữ mọi biến thể của cùng `group_id` trong cùng `split`, **chỉ đánh giá 1 lần duy nhất**, tuyệt đối không chỉnh ngưỡng trên `test`.

### 3.2. Ma trận nhầm lẫn & Tỷ lệ cảnh báo nhầm trên tập `test` (`6.000` mẫu: `3.000` Thật, `3.000` AI)

| Mô hình | Ngưỡng khóa `[low, high]` | `TN` (Thật → Thật) | `FP` (Cảnh báo nhầm ảnh thật) | `FN` (Bỏ lọt ảnh AI) | `TP` (AI → AI) | Chưa đủ cơ sở (Thật / AI) | **Tỷ lệ cảnh báo nhầm `FPR` (toàn tập / trên phần kết luận)** | ROC-AUC (Tổng / Wukong gốc) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`UFD`** *(Nền)* | `[0.005306, 0.131646]` | `2.111` | `121` | `1.453` | `377` | `768` / `1.170` (`32.30%`) | **`4.03%` / `5.42%`** | **`0.6570` / `0.7918`** |
| **`NPR`** *(Đối chiếu)* | `[0.000001, 0.140000]` | `2.660` | `101` | `2.712` | `113` | `239` / `175` (`6.90%`) | **`3.37%` / `3.66%`** | `0.4915` / `0.5011` |

### 3.3. Kết quả thử độ bền Nén JPEG & Resize trên tập `test` (`1.200` mẫu / mức)

| Mức biến đổi | `UFD` ROC-AUC | `UFD` Decided Acc | `UFD` FPR ảnh thật | `NPR` ROC-AUC | `NPR` Decided Acc | `NPR` FPR ảnh thật |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` (`512×512`, JPEG 95) | `0.6695` | `61.42%` | `4.00%` | `0.4772` | `48.73%` | `3.50%` |
| `jpeg_90` | `0.6496` | `60.67%` | `4.17%` | `0.4637` | `47.44%` | `7.33%` |
| `jpeg_75` | `0.6436` | `60.66%` | `3.83%` | `0.5060` | `50.75%` | `1.50%` |
| `jpeg_50` | `0.6496` | `61.78%` | `5.50%` | `0.5052` | `50.39%` | `0.67%` |
| `resize_50pct` (`256×256`) | **`0.6730`** | **`61.69%`** | **`2.67%`** | `0.5054` | `50.76%` | `3.83%` |

### 3.4. Cấu hình máy thực nghiệm & Log thời gian xử lý (`latency_ms`)

- **Môi trường đo:** Google Colab Linux VM — **GPU NVIDIA Tesla T4 (`15 GB VRAM`, CUDA)**, CPU Intel Xeon (2 vCPU, `12.7 GB RAM`).
- **Quy ước đo:** Bao gồm toàn trình (tiền xử lý ảnh + suy luận mô hình), bỏ qua lượt warm-up đầu và gọi `torch.cuda.synchronize()` trước/sau khi bấm giờ trên GPU:

| Mô hình & Thiết bị | Chế độ đo & Cỡ mẫu (`n`) | `mean` (`ms/ảnh`) | `p50` (`ms/ảnh`) | `p95` (`ms/ảnh`) | Ghi chú thực tế trên UI đơn ảnh |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`UFD` — NVIDIA T4 GPU** | Batch `64` (`n = 9.596` ảnh) | **`50.08 ms`** | **`50.19 ms`** | **`50.57 ms`** | `~80 – 150 ms/ảnh` khi bấm lẻ trên Gradio |
| **`NPR` — NVIDIA T4 GPU** | Batch `64` (`n = 11.995` ảnh) | **`2.34 ms`** | **`2.31 ms`** | **`2.47 ms`** | `~10 – 15 ms/ảnh` khi bấm lẻ trên Gradio |
| **`UFD` — CPU (2 vCPU)** | Batch `32` (`n = 2.399` ảnh) | `3.913,01 ms` | `3.900,78 ms` | `4.025,71 ms` | `~4.600 ms/ảnh` nếu không bật GPU |

---

## 4. Hướng Dẫn Chạy Demo Nhanh (Dành Cho Giảng Viên & Thành Viên Nhóm)

### Cách 1 — Chạy trên Google Colab GPU (Khuyên dùng, tạo link web public trong ~1 phút)
1. Mở notebook `data_pipeline/colab_stage2_experiments.ipynb` trên [Google Colab](https://colab.research.google.com/).
2. Chọn menu **Thời gian chạy (Runtime) → Đổi loại thời gian chạy → `T4 GPU`**.
3. Chạy **Bước 1** (Mount Drive), **Bước 2** (Clone repo nhánh `main`), **Bước 3** (`pip install -r requirements_colab.txt`), sau đó kéo xuống chạy **Bước 9**:
   ```bash
   python app.py --share
   ```
4. Bấm vào link `https://xxxx.gradio.live` và kéo thả các ảnh trong thư mục `demo_examples_20_12/` để kiểm thử trực tiếp các ca **Đúng / Sai / Chưa đủ cơ sở kết luận** và **Mô phỏng nén JPEG / Resize**.

### Cách 2 — Các tùy chọn dòng lệnh của `app.py`
```bash
python app.py --share                # Mặc định: chạy song song UFD (nền) + NPR (đối chiếu)
python app.py --model ufd --share    # Chỉ chạy detector nền UFD
python app.py --model npr --share    # Chỉ chạy detector đối chiếu NPR
python app.py --model mock           # Kiểm thử nhanh giao diện không cần GPU
```

---

## 5. Cấu Trúc Mã Nguồn
- `app.py`: Giao diện web Gradio 3 Tab (Kiểm tra 1 ảnh + phổ FFT tham khảo; Kiểm tra hàng loạt + xuất `.csv`; Mô phỏng Nén JPEG & Resize).
- `contracts.py` & `configs/thresholds.json`: Hợp đồng `BaseDetector`, `MANIFEST_COLUMNS` và ngưỡng khóa từ `val`.
- `detectors/`: `ufd_detector.py`, `npr_detector.py`, `mock_detector.py`, `run_inference.py`.
- `data_pipeline/`: `download_genimage_subset.py`, `prepare_genimage.py`, `degradation.py`, `manifest_utils.py`, `sample_manifest.csv`, và 2 notebook Colab.
- `evaluation/`: `threshold_tuning.py` (chỉ trên `val`), `metrics.py` (`test` + calibration `val`), `compare_models.py` (bảng 4 nhóm & trích mẫu lỗi).
