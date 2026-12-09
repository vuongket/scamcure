scamcure

Ứng dụng web phát hiện ảnh do AI tạo và deepfake (ảnh tĩnh), đối chiếu giữa hai mô hình UniversalFakeDetect (UFD) và NPR (NPR) trên tập con GenImage.

**Cấu trúc thư mục**
- contracts.py: Hợp đồng dùng chung (BaseDetector, PredictionResult, MANIFEST_COLUMNS, load_thresholds, classify_with_uncertainty).
- configs/thresholds.json: Ngưỡng (low, high) riêng cho từng mô hình (UFD, NPR).
- detectors/: Các bộ phát hiện ảnh giả (mock_detector.py, và các detector thật trên nhánh feat/models).
- data_pipeline/: Mẫu manifest (sample_manifest.csv) và các tiện ích xử lý dữ liệu.
- evaluation/: Chọn ngưỡng trên tập val và đánh giá trên tập test.

**Quy ước kỹ thuật**
- Nhãn điểm đầu ra: PredictionResult dùng trường score (Điểm nghi ngờ), không ghi là xác suất nếu chưa kiểm tra calibration trên tập validation.
- Giao diện Detector: Mọi detector kế thừa/tuân theo BaseDetector trong contracts.py, nạp trọng số một lần ở __init__, hỗ trợ cả predict_single(image) và predict_batch(images).
- Ngưỡng phân loại: classify_with_uncertainty đọc ngưỡng riêng theo tên mô hình (UFD, NPR) từ configs/thresholds.json. Ngưỡng chỉ được tinh chỉnh trên split == "val", giữ split == "test" cho đánh giá cuối.

**Quy ước dữ liệu & Manifest**
- File .gitignore chặn mọi *.csv (ngoại trừ data_pipeline/sample_manifest.csv).
- Nguồn sự thật duy nhất: dataset_manifest.csv và các file kết quả đánh giá được lưu trên Google Drive chung của nhóm (do Thành viên B sinh và cập nhật, đặt tên kèm phiên bản/ngày, ví dụ dataset_manifest_v1.csv).
- Đường dẫn Drive chung: (điền link thư mục Google Drive của nhóm tại đây)
- Các dòng có cùng group_id (ảnh gốc và biến thể nén/resize) phải nằm cùng một split (val hoặc test), và split phải được chia theo generator.

**Cài đặt môi trường**
Trên Google Colab (khuyên dùng)

Colab đã cài sẵn torch và torchvision tương thích GPU, chỉ cần cài các gói bổ sung:

bash
pip install -r requirements_colab.txt

Lưu ý bảo mật: Đây là repo private. Khi clone trên Colab cần dùng Personal Access Token (PAT), không dán trực tiếp token vào notebook được chia sẻ.

Trên máy cá nhân (local)
bash
pip install -r requirements.txt
