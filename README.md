# ScamCure — Phát Hiện Ảnh Do AI Tạo & Deepfake (`UFD` vs `NPR`)

Ứng dụng web và pipeline đánh giá khoa học phát hiện ảnh tĩnh do AI tạo / deepfake, đối chiếu trực tiếp giữa hai hướng tiếp cận:
- **`UFD` ([UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) — CVPR 2023):** Khai thác đặc trưng ngữ nghĩa mức cao từ backbone `CLIP:ViT-L/14` đóng băng hoàn toàn kết hợp đầu phân loại tuyến tính `fc_weights.pth` (không fine-tune).
- **`NPR` ([Neighboring Pixel Relationships](https://github.com/chuangchuangtan/NPR-DeepfakeDetection) — CVPR 2024):** Khai thác tương quan cục bộ giữa các pixel lân cận `2×2` sinh ra từ tầng up-sampling (`NPR.pth`).

---

## 1. Cấu Trúc Thư Mục

- `app.py`: Ứng dụng web **Gradio 3 Tab** chạy song song `UFD` vs `NPR` (kiểm tra 1 ảnh + phổ FFT 2D tham khảo + trạng thái Đồng thuận/Bất đồng; kiểm tra hàng loạt & xuất `.csv`; mô phỏng nén JPEG 90/75/50 & Resize 50%).
- `contracts.py`: Hợp đồng dữ liệu & giao diện chung (`BaseDetector`, `PredictionResult`, `MANIFEST_COLUMNS` 10 cột, `load_thresholds`, `classify_with_uncertainty`).
- `configs/thresholds.json`: Cặp ngưỡng `(low, high)` riêng cho `UFD` và `NPR` đã tinh chỉnh trên tập `val` và khóa cố định trước khi đánh giá tập `test`.
- `detectors/`:
  - `ufd_detector.py`: `UFDDetector` (`CLIP:ViT-L/14` đóng băng + `fc_weights.pth`).
  - `npr_detector.py`: `NPRDetector` (`NPRResNet50` + `NPR.pth`, tiền xử lý riêng `native_crop` chuẩn ImageNet).
  - `mock_detector.py`: `MockDetector` phục vụ kiểm thử nhanh giao diện không cần GPU.
  - `run_inference.py`: CLI suy luận hàng loạt trên manifest CSV (hỗ trợ `--reuse-preds-csv`).
- `data_pipeline/`:
  - `download_genimage_subset.py`: Tải gọn tập con [GenImage](https://github.com/GenImage-Dataset/GenImage) theo shard từ Hugging Face (`nebula/GenImage-arrow`).
  - `prepare_genimage.py`: Chia `val`/`test` theo `generator`, cân bằng định dạng/kích thước (`512×512 JPEG q95`), lọc trùng SHA-1 và xuất `dataset_manifest_v1.csv`.
  - `degradation.py`: Sinh biến thể kiểm thử độ bền (`jpeg_90`, `jpeg_75`, `jpeg_50`, `resize_50pct`) bằng Pillow, bảo toàn `group_id` và `split`.
  - `manifest_utils.py`: Đọc/ghi manifest, kiểm chứng tự động chống data leakage và kiểm tra sai lệch định dạng/kích thước.
  - `sample_manifest.csv`: File mẫu minh họa đúng 10 cột hợp đồng.
  - `colab_milestone1.ipynb` & `colab_stage2_experiments.ipynb`: Sổ tay Google Colab GPU tái lập toàn bộ dữ liệu, suy luận, chọn ngưỡng và đánh giá.
- `evaluation/`:
  - `threshold_tuning.py`: Chọn cặp ngưỡng `(low, high)` **chỉ trên `split == "val"`** (lưới phân vị thích ứng, khống chế `FPR trên ảnh thật <= 5%`).
  - `metrics.py`: Đánh giá trên `split == "test"` bằng `scikit-learn` (ROC-AUC, AP, vùng lưỡng lự & độ phủ, Accuracy/Precision/Recall/F1, FPR ảnh thật, Latency, tách theo `generator` & `degradation`, kiểm tra calibration `ECE`/`Brier` trên `val`).
  - `compare_models.py`: Đối chiếu `UFD` vs `NPR` theo **bảng 4 nhóm** và trích xuất 20 mẫu lỗi tiêu biểu.

---

## 2. Lưu Trữ Dữ Liệu, Trọng Số & Báo Cáo (Google Drive Chung)

File `.gitignore` chặn toàn bộ ảnh (`datasets/`), trọng số (`weights/`, `*.pth`, `*.pt`) và các file `.csv` thực nghiệm (ngoài `data_pipeline/sample_manifest.csv`). Toàn bộ nguồn sự thật về dữ liệu và kết quả được lưu trữ tại:

- **Thư mục Google Drive dự án (`ScamCure`):** [https://drive.google.com/drive/folders/1y1ARQ9EbJvJLC5mebjoYu7NKjiL291MA](https://drive.google.com/drive/folders/1y1ARQ9EbJvJLC5mebjoYu7NKjiL291MA)
  - `datasets/curated_v1/` & `datasets/degraded_v2/`
  - `manifests/dataset_manifest_v1.csv`, `dataset_manifest_v2_degraded.csv`, `audit_raw_v1.json`, `audit_curated_v1.json`
  - `weights/fc_weights.pth` (`UFD`) & `weights/NPR.pth` (`NPR`)
  - `outputs/preds/preds_ufd_v2.csv`, `preds_npr_v2.csv`
  - `outputs/reports/` (`metrics_ufd_test.md`, `metrics_npr_test.md`, `compare_ufd_vs_npr_test.md`, `calibration_*_val.png`, `representative_errors_top20_test.csv`)

---

## 3. Kỷ Luật Kỹ Thuật & Kết Quả Thực Nghiệm Tóm Tắt

### Quy tắc khoa học đã áp dụng
1. **Khử sai lệch định dạng & kích thước:** Tập GenImage gốc có ảnh thật `100% JPG` (trung vị `500×375`) nhưng ảnh AI `100% PNG` (`128×128` đến `1024×1024`). Bộ `curated_v1` đã chuẩn hóa đồng nhất cả hai lớp về **`512×512`, `JPEG quality=95 (subsampling=0)`** (`max_format_skew = 0.0`).
2. **Chia tập hoàn toàn theo `generator` (chống rò rỉ):**
   - `val` (dùng chọn ngưỡng): `stable_diffusion_v1_4` + `biggan` + `real` (`1.199` ảnh gốc sạch).
   - `test` (generator chưa từng thấy, đánh giá **1 lần duy nhất**): `midjourney` + `wukong` + `real` (`1.200` ảnh gốc × 5 mức = **`6.000` mẫu kiểm thử**).
3. **Nhãn hiển thị `"Điểm nghi ngờ"` (`score`):** Kiểm tra calibration trên `val` cho thấy `ECE(UFD) = 0.2652` và `ECE(NPR) = 0.4880` (chưa hiệu chỉnh xác suất), nên giao diện bắt buộc hiển thị **"Điểm nghi ngờ"** kèm vùng **"Chưa đủ cơ sở kết luận"** giữa `[low, high]`.

### Tóm tắt kết quả trên tập `test` (`6.000` mẫu — ngưỡng khóa từ `val`)

| Mô hình | Ngưỡng khóa `[low, high]` | ROC-AUC (Tổng / Wukong gốc) | Coverage (1 - Abstention) | Decided Acc (Tổng / Wukong gốc) | FPR trên ảnh thật (toàn tập) | Latency GPU p50 (`ms/ảnh`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`UFD`** | `[0.005306, 0.131646]` | **`0.6570` / `0.7918`** | `67.70%` | **`61.25%` / `79.90%`** | **`4.03%`** (≤ mục tiêu 5%) | `50.25 ms` |
| **`NPR`** | `[0.000001, 0.140000]` | `0.4915` / `0.5011` | `93.10%` | `49.64%` / `65.60%` | **`3.37%`** (≤ mục tiêu 5%) | **`2.31 ms`** |

- **Đối chiếu 4 nhóm trên `test` (`6.000` mẫu):** Cùng đúng = **`31.97%`** (`1.918`) | Cùng sai = **`44.28%`** (`2.657`) | `UFD` đúng / `NPR` sai = **`9.50%`** (`570`) | `NPR` đúng / `UFD` sai = **`14.25%`** (`855`); tỷ lệ đồng thuận kết luận = **`57.12%`**.

---

## 4. Hướng Dẫn Cài Đặt & Chạy Demo Web Gradio

### Trên Google Colab (khuyên dùng với `T4 GPU`)
Colab đã có sẵn `torch` và `torchvision` tương thích GPU — không cài đè `torch`:

```bash
pip install -r requirements_colab.txt
python app.py --share
```

*(Lưu ý bảo mật: Khi clone repo private trên Colab, lưu GitHub Personal Access Token vào **Colab Secrets** với tên `GITHUB_TOKEN`, tuyệt đối không dán trực tiếp token vào notebook.)*

### Các chế độ khởi chạy `app.py`
```bash
python app.py --share                # Mặc định: chạy song song cả UFD và NPR
python app.py --model ufd --share    # Chỉ chạy UFDDetector
python app.py --model npr --share    # Chỉ chạy NPRDetector
python app.py --model mock           # Chạy thử nhanh giao diện bằng MockDetector (không cần GPU)
```
