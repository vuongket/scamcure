# Quy Trình Lập Bộ Kiểm Thử Nguồn Mới (`ChatGPT` / `Gemini` / Ảnh Thật) — Tuần `21–27/12`

Tài liệu này hướng dẫn 4 thành viên nhóm **ScamCure** (**Kiệt, Bảo Khang, Khánh Linh, Vĩ Khang**) thu thập và đánh giá bộ kiểm thử nguồn sinh ảnh mới theo đúng kỷ luật nghiên cứu trong phản hồi ngày `21/12` của **Thầy Bách**.

---

## 1. Năm Nguyên Tắc Bắt Buộc (Tránh Lỗi Phương Pháp Luận)

1. **Không kết luận từ vài ảnh lẻ & Không phóng đại thị phần:** Tuyệt đối không viết trong báo cáo/slide rằng *"ChatGPT/Gemini là nguồn của đa số deepfake hiện nay"*. Chỉ trình bày đây là **bộ kiểm thử bổ sung trên các công cụ sinh ảnh phổ biến hiện hành chưa có trong tập GenImage (2023)**.
2. **Ghi rõ phiên bản mô hình sinh (`model_version`), ngày tạo & prompt:** Tên sản phẩm (`ChatGPT`, `Gemini`) không tự xác định kiến trúc mô hình bên dưới. Khi tự sinh ảnh để lập bộ kiểm thử, thành viên bắt buộc ghi rõ giao diện + mô hình tại thời điểm tạo (ví dụ: `OpenAI ChatGPT web - GPT-4o / GPT-Image-1`, `Google Gemini web - Imagen 3`), ngày tạo (`YYYY-MM-DD`) và câu `prompt` đầy đủ.
3. **Ảnh thật đối chứng (`true_label = 0`) phải rõ nguồn & không qua làm đẹp AI:** Dùng ảnh chụp gốc từ điện thoại/máy ảnh của thành viên (tắt chế độ AI retouch/filter, có sự đồng ý nếu có mặt người) hoặc ảnh nhiếp ảnh có giấy phép mở `CC BY / CC0` xác minh được nguồn trước năm 2022, trùng chủ đề với ảnh AI (chân dung đời thường, bàn làm việc, quán cà phê, đồ vật, đường phố) để tránh lệch nội dung ngữ nghĩa.
4. **Chia `dev / val / test` theo ảnh gốc (`group_id`) — Không hạ threshold theo `test`:**
   - Pipeline `data_pipeline/prepare_modern_sources.py` tự gán mỗi ảnh gốc một `group_id` và đưa **toàn bộ 6 biến thể** (`original`, `jpeg_75`, `jpeg_50`, `resize_50pct`, `crop_center_70pct`, `screen_dpr125_crop`) vào cùng một `split`.
   - Tuyệt đối không nhìn điểm trên `test` để hạ ngưỡng `configs/thresholds.json`.
5. **Tách riêng đánh giá biến thể `Crop / Screenshot`:** Hai biến thể `crop_center_70pct` và `screen_dpr125_crop` dùng để đo riêng sự suy giảm tín hiệu khi đi qua luồng chụp vùng màn hình của Chrome Extension.

---

## 2. Phân Công Thu Thập Nhanh Trong Nhóm (Mục Tiêu Tối Thiểu: `120 – 160` Ảnh Gốc)

Với `150` ảnh gốc × `6` điều kiện biến đổi, nhóm sẽ có **`900` mẫu kiểm thử truy vết 100% nguồn gốc** chỉ trong 1–2 buổi:

| Thành viên | Phần ảnh AI tự sinh & lưu file gốc tải về (không chụp màn hình bước này) | Phần ảnh thật đối chứng (`true_label = 0`, cùng chủ đề) | File điền thông tin |
| :--- | :--- | :--- | :--- |
| **Kiệt** | `20` ảnh từ `ChatGPT (GPT-4o / GPT-Image-1)` | `20` ảnh thật chụp gốc (đồ vật, góc học tập, ngoại cảnh) | Điền chung vào `modern_sources_metadata.csv` theo mẫu `data_pipeline/modern_sources_template.csv` |
| **Bảo Khang** | `20` ảnh từ `ChatGPT (GPT-4o / GPT-Image-1)` | `20` ảnh thật xác minh nguồn (`CC BY` / máy ảnh cá nhân) | Như trên |
| **Khánh Linh** | `20` ảnh từ `Gemini (Imagen 3)` | `20` ảnh thật chụp gốc cùng chủ đề | Như trên |
| **Vĩ Khang** | `20` ảnh từ `Gemini (Imagen 3)` | `20` ảnh thật chụp gốc cùng chủ đề | Như trên |

### Cấu trúc thư mục tải lên Google Drive (`OPC | Team ScamCure / ScamCure Product`):
```text
ScamCure Product/
└── datasets/
    └── modern_raw_v1/
        ├── modern_sources_metadata.csv
        ├── real/
        ├── chatgpt/
        └── gemini/
```

---

## 3. Ba Lệnh Chạy Tự Động Trên Google Colab GPU (Dành Cho Kiệt)

Sau khi cả nhóm bỏ ảnh vào `modern_raw_v1/` và điền xong `modern_sources_metadata.csv`:

### Bước A — Kiểm chứng metadata, chia `dev / val / test` theo `group_id` & sinh 6 mức biến đổi (có `crop/screenshot`)
```bash
# Chế độ 1: Chia phân tầng cả ChatGPT & Gemini vào dev (40%) / val (30%) / test (30%)
python data_pipeline/prepare_modern_sources.py \
    --metadata-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/datasets/modern_raw_v1/modern_sources_metadata.csv" \
    --raw-root "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/datasets/modern_raw_v1" \
    --output-root /content/local_modern_curated_v1 \
    --manifest-out "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/modern_manifest_v1.csv" \
    --provenance-out "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/modern_provenance_full_v1.csv" \
    --audit-json "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/modern_audit_v1.json"

# (Tùy chọn Chế độ 2 - Đo tổng quát hóa sang nguồn mới hoàn toàn):
# Thêm cờ `--holdout-test-generators gemini_imagen_3` để chỉ cho Linear Probe học trên ChatGPT ở dev,
# rồi kiểm tra khả năng tổng quát hóa sang Gemini chưa từng thấy ở test!
```

### Bước B — Đo trực tiếp `UFD` và `NPR` hiện tại (với ngưỡng đã khóa từ GenImage `val`, KHÔNG chỉnh ngưỡng)
```bash
python detectors/run_inference.py \
    --model ufd \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/modern_manifest_v1.csv" \
    --dataset-root /content/local_modern_curated_v1 \
    --output-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_modern_ufd_locked.csv" \
    --batch-size 64

python detectors/run_inference.py \
    --model npr \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/modern_manifest_v1.csv" \
    --dataset-root /content/local_modern_curated_v1 \
    --output-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_modern_npr_locked.csv" \
    --batch-size 64

python evaluation/metrics.py \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/modern_manifest_v1.csv" \
    --preds-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_modern_ufd_locked.csv" \
                "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/preds/preds_modern_npr_locked.csv" \
    --thresholds-path configs/thresholds.json \
    --split test \
    --output-dir "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/reports_modern"
```

### Bước C — Chạy thí nghiệm đối chứng `UFD` Gốc vs `CLIP:ViT-L/14 + Linear Probe` (`dev → val → test`)
```bash
python evaluation/linear_probe_experiment.py \
    --manifest-csv "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/manifests/modern_manifest_v1.csv" \
    --dataset-root /content/local_modern_curated_v1 \
    --thresholds-path configs/thresholds.json \
    --output-dir "/content/drive/MyDrive/OPC | Team ScamCure/ScamCure Product/outputs/reports_modern_linear_probe"
```
