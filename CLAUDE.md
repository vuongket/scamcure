# CLAUDE.md — ScamCure (đọc file này đầu tiên)

Hướng dẫn cho Claude Code khi làm việc trong repo này. Chi tiết trạng thái và việc cần làm tiếp nằm ở `docs/HANDOFF_CLAUDE_CODE.md`.

## Dự án là gì
ScamCure là công cụ **hỗ trợ kiểm tra dấu hiệu ảnh tĩnh do AI tạo**, nhắm tới người lớn tuổi dễ bị lừa bằng ảnh deepfake. Gồm: web UI tĩnh (`web_ui/`), Chrome Extension MV3 khoanh vùng ảnh (`chrome_extension/`), API không lưu ảnh (`extension_api.py`), demo Gradio dự phòng (`app.py`), và pipeline đánh giá khoa học (`evaluation/`, `data_pipeline/`).
Mentor chấm bài: **Thầy Bách**. Dev duy nhất hiện tại: **Kiệt** (làm toàn bộ phần kỹ thuật). Giao tiếp với Kiệt bằng **tiếng Việt**, ngắn gọn.

## Lệnh thường dùng (Windows, PowerShell)
- `python` trần là stub Windows Store (vô dụng). Dùng `uv`: `C:\Users\DELL\.local\bin\uv.exe`.
- Chạy nhanh kiểm thử route/UI bằng mock (không cần GPU):
  `uv run --python 3.12 --with starlette --with httpx --with pillow --with numpy python -c "..."` với `MockDetector` + `register_extension_api_routes` + `register_web_ui_routes` + `starlette.testclient.TestClient`.
- Tái lập toàn bộ báo cáo: `uv run --python 3.12 --with-requirements requirements_eval_lock.txt python evaluation/reproduce_all_reports.py ...` (xem `REPRODUCIBILITY.md`).
- Chạy server thật chỉ làm được trên Colab GPU (T4/L4): `python app.py --share` (mặc định `--model product`). Web UI ở `/ui/`, Gradio ở `/`, API ở `/api/ext/health` và `/api/ext/analyze`.
- Shell là PowerShell 5.1: không dùng `&&`/`||`; chain bằng `;`.

## Quy tắc khoa học BẮT BUỘC (Thầy Bách đã yêu cầu — không được vi phạm)
1. Chỉ dùng đúng 3 nhãn: `Chưa phát hiện dấu hiệu AI theo mô hình này`, `Chưa đủ cơ sở kết luận`, `Có dấu hiệu ảnh AI` (hằng số trong `contracts.py`). **Không bao giờ** hiện "Ảnh thật" / "AI / Deepfake" / "An toàn".
2. `score` luôn gọi là **"Điểm nghi ngờ"**, không phải xác suất; không vẽ đồng hồ `%`.
3. Luôn nêu giới hạn hai chiều: nhãn "chưa phát hiện" không xác nhận ảnh thật hay giao dịch an toàn; nhãn "có dấu hiệu AI" không tự kết luận lừa đảo. Ảnh screenshot/crop và ảnh từ generator mới có thể bị bỏ sót.
4. **Không chỉnh ngưỡng theo ảnh test.** Ngưỡng chỉ chọn trên `val` (khóa trong `configs/thresholds.json`; ngưỡng `CLIP_LP` nằm trong file `.pth`). Mục tiêu FPR 5% là mục tiêu chọn ngưỡng trên val, không phải bảo đảm trên test.
5. Tách `dev/val/test` theo ảnh gốc (`group_id`); mọi biến thể của cùng một ảnh nằm cùng split. Khoảng tin cậy bootstrap theo cụm `group_id` (B=1000, seed=42).
6. Không bịa số hotline/quy trình xử lý sau lừa đảo. Số đang dùng trên UI: `0692.345.860` (đường dây nóng tố giác tội phạm lừa đảo, Cục Cảnh sát Hình sự, Bộ Công an), đối chiếu 26/12/2026 — nếu đổi phải có nguồn chính thức + ngày.
7. Độ trễ: tách CPU/GPU, tách throughput batch với latency 1 ảnh trên UI; số đo UI từ 1 lần bấm chỉ là quan sát đơn lẻ (n=1), không dùng làm benchmark.
8. Không khẳng định mô hình nhận diện được mọi generator (ChatGPT/Gemini/Flux...). Số liệu MVP hiện thấp: xem mục "Số liệu" trong handoff.

## Quy ước code
- Comment/chuỗi UI bằng tiếng Việt; giữ phong cách hiện có.
- `extension_api.py` đăng ký route bằng `starlette.routing.Route` chèn đầu `router.routes` (đừng dùng `from __future__ import annotations` hay tham số `Request` kiểu FastAPI ở đó — từng gây lỗi HTTP 422).
- API chỉ xử lý ảnh trên RAM, `MAX_IMAGE_BYTES = 4 MB`, không ghi ảnh ra đĩa/log. Giữ `stores_uploaded_images = False`.
- Web UI là HTML/CSS/JS thuần (không build step). Mỗi asset mới phải được thêm vào `allowed_assets` trong `register_web_ui_routes` (`extension_api.py`) nếu không server trả 404.
- Chế độ dev ẩn: bấm logo 5 lần (hoặc `/ui/?dev=1`) để hiện ô URL máy chủ/Gradio. Người dùng cuối không được thấy phần này.
- Sau khi sửa `chrome_extension/`, đóng gói lại `..\scamcure_chrome_extension_v0.2.0.zip` (xem handoff).

## Không được commit
`scamcure/Notebook/`, ảnh dataset, `*.pth`, `*.csv` thật (đã có trong `.gitignore`, trừ `sample_manifest.csv` và `modern_sources_template.csv`). Không đưa token GitHub PAT vào repo.
