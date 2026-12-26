# Handoff sang Claude Code — ScamCure (cập nhật 26/12/2026 17:40)

Repo: `https://github.com/vuongket/scamcure.git`, nhánh `main`, commit mới nhất lúc viết: `c29df59`. Local: `C:\Users\DELL\Documents\Scamcure\scamcure`.
Quy tắc khoa học và quy ước code nằm ở `CLAUDE.md` (đọc trước).

## 1. Bối cảnh và mốc thời gian
- Đội: Kiệt (một mình làm toàn bộ kỹ thuật), Bảo Khang (trang mô tả/claim trong báo cáo), Khánh Linh + Vĩ Khang (poster/slide/video). Mentor: Thầy Bách.
- **Video nộp ngày 30/12/2026.** UI phải khóa trong 26–27/12 để quay 27–29/12.
- Triển lãm 06–07/01; sơ khảo 16/01; training top 10 ngày 19/01; chung kết 23/01.
- Người dùng mục tiêu: người lớn tuổi (chữ to, ít thao tác, giọng bình tĩnh) + ban giám khảo/mentor (cần xem chi tiết kỹ thuật, nhưng giấu trong mục đóng).

## 2. Đã làm xong (đã push)
**Mô hình và đánh giá**
- `UFD` (CLIP ViT-L/14 + `fc_weights.pth`), `NPR` (NPRResNet50), `CLIP_LP` (CLIP ViT-L/14 đóng băng + Linear Probe đa nguồn, dùng chung embedding với UFD).
- Ngưỡng 3 mức khóa trong `configs/thresholds.json` (UFD `[0.005306, 0.131646]`, NPR `[0.000001, 0.14]`); `CLIP_LP` mang ngưỡng trong `clip_lp_weights.pth` (`val_thresholds`).
- Báo cáo tái lập một lệnh: `evaluation/reproduce_all_reports.py`, khóa thư viện ở `requirements_eval_lock.txt`. Đã khớp số liệu Thầy Bách kiểm lại đến từng chữ số (xem `REPRODUCIBILITY.md`, `CORRECTION_NOTICE_22_12.md`).
- Gói tái lập: `C:\Users\DELL\Documents\Scamcure\scamcure_reproducibility_package_revised.zip` (dựng ở commit `48b67eb`, **chưa cập nhật** theo các commit UI/CLIP_LP sau đó).

**Chế độ sản phẩm (commit `bae1c8e`)**
- `app.py --model product` (mặc định) chỉ nạp `UFD` + `CLIP_LP`; **`NPR` bị tắt** vì yếu (AUC test 0.4915). `--model both` bật lại NPR cho nghiên cứu.
- `extension_api.py` trả thêm `primary_model`, `primary_verdict`; mô hình chính là `CLIP_LP` (nếu có), nếu không thì `UFD`. UI chỉ hiển thị **một kết quả** theo mô hình chính; số liệu từng mô hình nằm trong mục đóng "Chi tiết kỹ thuật & Giới hạn mô hình".
- `evaluation/linear_probe_experiment.py`: tự tìm `GenImage val` trên Drive và gộp (70% vào dev, 30% vào val để chọn ngưỡng); thêm augmentation card có viền chữ trắng. Chưa chạm GenImage test.

**Giao diện**
- `web_ui/` (index.html, styles.css, app.js): 2 tab (Kiểm tra ảnh / Sau khi bị lừa), thẻ kết quả đơn nổi bật (xanh lá / vàng / đỏ), dark mode, nút chữ lớn `A+`, lịch sử phiên trong RAM, kiểm thử nén JPEG50 trong mục chi tiết, 3 mục xử lý sau lừa đảo (Mất tiền / Mất tài khoản / Lộ thông tin) mỗi mục có nút gọi `tel:0692345860`, logo sáng/tối tự đổi theo theme, favicon.
- Header 3 cột (logo trái, tab giữa, nút phải); logo ngang với chữ `ScamCure` lớn.
- Phần cài đặt máy chủ/ô trạng thái/nút Gradio **ẩn** với người dùng, bật bằng bấm logo 5 lần hoặc `?dev=1`.
- `chrome_extension/` (MV3): popup tối giản, khoanh vùng trên trang, xem trước crop, gửi tới API, thẻ kết quả một dòng + mục chi tiết. Icon 16/48/128 từ logo. Nút Kiểm tra lại/Khoanh lại/Hủy nằm dưới kết quả. Dev mode ẩn cài đặt URL (bấm logo 5 lần).

## 3. Cách chạy bản thật (Colab, GPU T4/L4)
Notebook: `data_pipeline/colab_modern_sources_and_demo.ipynb`.
1. Runtime → T4 GPU. Chạy Bước 1 (mount Drive), Bước 2 (git pull `main` + cài thư viện).
2. Bước 4: quét `datasets/modern_raw_v1/{real,chatgpt,gemini}` (hiện 200 real, 101 chatgpt, 86 gemini), train `CLIP_LP`, ghi `weights/clip_lp_weights.pth` lên Drive. File ảnh hỏng được tự bỏ qua.
3. Bước 5: `!python app.py --share` → mở `https://<link>.gradio.live/ui/`.
4. Lần sau chỉ cần Bước 1, 2, 5 (trọng số CLIP_LP đã nằm trên Drive).
5. Extension: dán link gốc (không có `/ui/`) vào popup sau khi bật dev mode (bấm logo 5 lần), bấm Lưu.
- Thư mục Drive: `OPC | Team ScamCure/ScamCure Product` (thư viện `datasets/`, `manifests/`, `weights/`, `outputs/`).
- Repo hiện public nên clone không cần token. Nếu private, Colab hỏi GitHub PAT.
- Sau mỗi lần sửa `web_ui/` hoặc `chrome_extension/`: push → Colab chạy lại Bước 2 + Bước 5; Chrome bấm Tải lại (↻) ở `chrome://extensions`.

## 4. Đóng gói Extension
```powershell
Set-Location "C:\Users\DELL\Documents\Scamcure\scamcure"
$zip = "C:\Users\DELL\Documents\Scamcure\scamcure_chrome_extension_v0.2.0.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path "chrome_extension\*" -DestinationPath $zip
```

## 5. Số liệu MVP hiện có (test, 1.200 group_id × 5 điều kiện, B=1000, seed=42)
Đây là số của UFD/NPR gốc trên GenImage test. Số của `CLIP_LP` mới (gộp GenImage val + ảnh ChatGPT/Gemini) **chưa được đánh giá chính thức trên test**.
- UFD: recall AI toàn lớp 12,57% [10,26; 15,05] (377/3000); AI bị đưa về "chưa phát hiện" 48,43%; AI "chưa đủ cơ sở" 39,00%; FPR 4,03% [2,76; 5,56]; coverage 67,70%; ROC-AUC 0,6570. Điều kiện `jpeg_50` có FPR 5,50% (>5%).
- NPR: recall toàn lớp 3,77% [2,88; 4,77] (113/3000); AI→"chưa phát hiện" 90,40%; FPR 3,37%; ROC-AUC 0,4915; `jpeg_90` FPR 7,33%.
- Độ trễ: tách thiết bị. T4 batch=64 ~50,28 ms/ảnh (n=4800); CPU batch=32 ~3895 ms/ảnh (n=1200). Số trên UI (148,83 / 13,31 / 4688,65 ms) chỉ là quan sát đơn lẻ n=1.
- Chẩn đoán NPR: AUC val BigGAN 0,5210, SD1.4 0,5297 (đã sửa số sai trước đó). Chỉ là giả thuyết, còn thiếu 3 phép đối chứng (ProGAN gốc, 2×2 PNG vs JPEG95, native_crop vs native_full vs resize_256).

## 6. Việc cần làm tiếp (ưu tiên từ cao xuống)
1. **Xác nhận bản chạy thật sau thay đổi gần nhất**: Colab chạy lại Bước 2 → 4 → 5 trên GPU; thả thử ảnh `ai_face_2.jpg` (thispersonnotexist, trước đó UFD/NPR bỏ sót còn CLIP_LP bắt được) và vài ảnh thật; kiểm tra màn hình kết quả, tab "Sau khi bị lừa", Extension, dark mode, logo sáng/tối.
2. **Đánh giá CLIP_LP chính thức (không chạm test GenImage để chọn ngưỡng):** lấy báo cáo ở `outputs/reports_modern/linear_probe_multisource/` (`linear_probe_vs_ufd_test.md`). Ghi rõ nguồn dev/val, báo recall toàn lớp + coverage + FPR theo từng generator/điều kiện. Nếu CLIP_LP vẫn thấp trên ảnh mới, nói thẳng giới hạn, đừng hạ ngưỡng theo ảnh test.
3. **Khóa UI cho quay video (hạn 27/12):** chỉ sửa lỗi hiển thị, không thêm tính năng. Chuẩn bị 3 kịch bản: đúng / chưa đủ cơ sở / sai; thêm tab "Sau khi bị lừa" và Extension khoanh vùng trên web.
4. **Dựng lại gói tái lập** (zip + `COMMIT_INFO.txt`, `REPRODUCIBILITY.md`, manifest/split, thresholds, log từng ảnh) ở commit mới nhất và gửi Thầy Bách cùng bảng đối chiếu thay đổi. Chưa làm sau commit `48b67eb`.
5. Cập nhật `README.md` cho khớp chế độ `product`, logo và dev mode; hiện README mô tả theo giai đoạn trước.
6. Nếu còn thời gian: ba phép đối chứng NPR còn thiếu; thêm ảnh nguồn mới (Flux, Midjourney...) vào `modern_raw_v1` và đánh giá lại; thử đo latency một ảnh trên UI nhiều lần để có phân phối thay vì n=1.
7. Chưa kiểm chứng: Extension trên Firefox/Edge; Web UI khi tải ảnh >4 MB trên điện thoại; giọng/độ rõ chữ với người cao tuổi thật (chưa test với người dùng thật).

## 7. Bẫy đã gặp (đừng lặp lại)
- HTTP 422 ở `/api/ext/analyze`: do `from __future__ import annotations` + `Request` kiểu FastAPI. Giữ cách đăng ký `starlette.routing.Route`.
- CSP của Google Images chặn `<img src="data:...">` trong content script: giải mã/cắt ảnh ở service worker bằng `OffscreenCanvas`, vẽ preview bằng `putImageData` lên `<canvas>`.
- Asset mới của web UI phải thêm vào `allowed_assets` mới được phục vụ.
- `*.csv` bị `.gitignore`; đừng commit CSV thật. `Notebook/` luôn để untracked.
- Colab giữ code cũ trong RAM sau `git pull`: phải Restart session rồi chạy lại Bước 1→2.
- Giao diện cũ có animation giật vì quy tắc `prefers-reduced-motion` của Windows và thiếu `min-height:0`; hiện dùng engine chiều cao pixel bằng JS (`animateExpandablePanel`).
- CPU Colab rất chậm (~1h30 chưa xong Bước 4); luôn chọn GPU trước.
- Google Drive CLI (`gdrive` plugin) từng lỗi `rateLimitExceeded`; file lớn tạo ở `C:\Users\DELL\Documents\Scamcure\` rồi Kiệt tự upload.

## 8. Bản đồ file
| Đường dẫn | Vai trò |
|---|---|
| `contracts.py` | Nhãn 3 mức, `classify_with_uncertainty`, đọc ngưỡng |
| `app.py` | Gradio demo dự phòng, `build_detectors` (chế độ `product/both/...`), gắn route `/ui/` và `/api/ext/*` |
| `extension_api.py` | API không lưu ảnh + phục vụ `web_ui/` (`allowed_assets`) |
| `detectors/` | `ufd_detector.py`, `npr_detector.py`, `clip_lp_detector.py`, `mock_detector.py`, `run_inference.py` |
| `evaluation/` | `metrics.py`, `compare_models.py`, `reproduce_all_reports.py`, `linear_probe_experiment.py`, `threshold_tuning.py`, `diagnose_npr_val.py` |
| `data_pipeline/` | tạo manifest/biến thể, `prepare_modern_sources.py`, `auto_register_modern_folder.py`, notebook Colab |
| `web_ui/` | UI tĩnh, logo `logo-light.png`/`logo-dark.png`, `favicon.png` |
| `chrome_extension/` | MV3: popup, content_cropper, service_worker, icon |
| `docs/PROTOCOL_NGUON_MOI_21_27_12.md` | Quy trình thu thập nguồn ảnh mới |
| `REPRODUCIBILITY.md`, `CHANGELOG_DOI_CHIEU_THAY_BACH.md`, `CORRECTION_NOTICE_22_12.md` | Tái lập và đối chiếu với Thầy Bách |

## 9. Chưa biết / cần Kiệt xác nhận
- Kết quả thực tế của CLIP_LP sau khi gộp GenImage val (chưa chạy trên Colab sau commit `bae1c8e`).
- Link Colab hiện tại thay đổi mỗi lần chạy `--share`; chưa có hosting cố định cho demo triển lãm.
- Hạn upload cụ thể của BTC chưa được xác nhận.
