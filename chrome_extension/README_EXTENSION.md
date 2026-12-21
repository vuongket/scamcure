# Hướng Dẫn Cài Đặt & Sử Dụng Prototype Chrome Extension `ScamCure`

Prototype Chrome Extension cho phép người dùng **chủ động khoanh chọn một vùng ảnh trên trang web đang mở → xem trước vùng ảnh đã cắt (`Preview`) → chủ động bấm gửi tới ScamCure Server (`UFD` + `NPR`) → nhận 3 mức kết luận thận trọng, thời gian phản hồi thực tế và cảnh báo giới hạn**, trong khi vẫn giữ nguyên **Web Gradio (`app.py`)** làm giao diện đầy đủ & demo dự phòng trên cùng 1 đường link.

---

## 1. Kiến Trúc Quyền Riêng Tư & Các Điểm Tuân Thủ Góp Ý Của Thầy Bách

1. **Quyền tối thiểu (`Minimal Permissions`):** Chỉ xin `activeTab`, `scripting`, `storage` (không dùng `<all_urls>` theo dõi ngầm mọi trang web).
2. **Ánh xạ chính xác tọa độ `devicePixelRatio` & `Zoom`:** Tự tính tỷ lệ thực `capturedImage.naturalWidth / window.innerWidth` sau khi ẩn lớp phủ chọn vùng 2 khung hình (`requestAnimationFrame`), đảm bảo cắt đúng từng pixel dù màn hình Windows để scale `125% / 150%` hay trình duyệt đang zoom `110%`.
3. **Bắt buộc Xem trước (`Preview`) trước khi gửi:** Ảnh chụp toàn trang bị hủy ngay trên RAM sau khi cắt vùng chọn. Người dùng nhìn thấy đúng bức ảnh crop + kích thước `px` + dung lượng `KB`, và chỉ khi bấm **"Gửi vùng ảnh này tới ScamCure API"** thì đúng vùng ảnh đó mới được gửi đi (giới hạn `<= 4 MB`).
4. **Server không lưu ảnh (`Zero Disk Persistence`):** Endpoint `POST /api/ext/analyze` trong `extension_api.py` giải mã ảnh hoàn toàn trên RAM (`io.BytesIO`), chấm điểm xong giải phóng ngay, không ghi file tạm ra ổ đĩa.
5. **Đo độ trễ thực tế (`Client E2E ms` + `Server ms`):** Hiển thị trực tiếp tổng thời gian từ lúc bấm gửi tới lúc nhận kết quả trên trình duyệt (bao gồm cả đường truyền mạng + giải mã + suy luận `batch=1`), tuyệt đối không lấy số throughput batch để quảng bá "kết quả tức thì".

---

## 2. Ba Bước Cài Đặt & Chạy Thử Trên Máy Của Kiệt (Mất ~1 Phút)

### Bước 1 — Bật Server trên Google Colab T4 GPU
1. Mở notebook `data_pipeline/colab_modern_sources_and_demo.ipynb` (hoặc `colab_stage2_experiments.ipynb`) trên Google Colab (`T4 GPU`).
2. Chạy tới ô cuối:
   ```bash
   !python app.py --share
   ```
3. Copy đường link public hiện ra, ví dụ: `https://abcd1234efgh.gradio.live`.
   *(Link này phục vụ đồng thời cả Web Gradio tại `/` lẫn Extension API tại `/api/ext/health` và `/api/ext/analyze`!).*

### Bước 2 — Nạp Extension vào Google Chrome / Microsoft Edge trên máy tính
1. Mở trình duyệt Chrome (hoặc Edge), gõ vào thanh địa chỉ: `chrome://extensions/`
2. Bật công tắc **Chế độ dành cho nhà phát triển (`Developer mode`)** ở góc trên bên phải.
3. Bấm nút **Tải tiện ích đã giải nén (`Load unpacked`)** ở góc trên bên trái.
4. Chọn thư mục:
   `C:\Users\DELL\Documents\Scamcure\scamcure\chrome_extension`
5. Ghim (Pin) biểu tượng **ScamCure** lên thanh công cụ của trình duyệt.

### Bước 3 — Kết nối & Khoanh vùng kiểm tra ảnh
1. Mở một trang web `http/https` bất kỳ có hình ảnh cần kiểm thử (không dùng trên trang hệ thống `chrome://`).
2. Bấm vào icon **ScamCure** trên thanh công cụ → dán link `https://xxxx.gradio.live` vào ô **Địa chỉ ScamCure Server** → bấm **Lưu & Kiểm tra** (sẽ hiện chữ màu xanh: *`Đã kết nối (... ms) — Mô hình: UFD (cuda), NPR (cuda) | Không lưu ảnh`*).
3. Bấm nút **`✂️ Khoanh vùng ảnh trên tab hiện tại`** → kéo chuột bao quanh bức ảnh cần kiểm tra.
4. Hộp **Xem trước vùng ảnh đã chọn** hiện ra ở góc phải trang web → kiểm tra ảnh crop rồi bấm **`Gửi vùng ảnh này tới ScamCure API`** để xem đối chiếu `UFD` vs `NPR`, độ trễ E2E thực tế và cảnh báo giới hạn.

---

## 3. Lưu Ý Khoa Học Bắt Buộc Khi Báo Cáo & Quay Demo Extension

- **Tách riêng tập kiểm thử cho đường đi Extension (`crop / screenshot`):** Khi người dùng chụp vùng hiển thị trên trình duyệt, bức ảnh đã trải qua phép co giãn hiển thị CSS/DPR của trình duyệt và tái mã hóa sang `PNG` mất metadata gốc. Trong pipeline `data_pipeline/prepare_modern_sources.py`, nhóm đã tách riêng 2 lát cắt **`crop_center_70pct`** và **`screen_dpr125_crop`** để báo cáo chỉ số độc lập với dòng `original`.
- **Luôn giữ Web Gradio làm bản Demo dự phòng:** Ở cuối cả Popup lẫn hộp kết quả của Extension đều có nút **`Mở giao diện Web Gradio đầy đủ (Demo dự phòng)`** để chuyển ngay sang tải file ảnh gốc hoặc chạy kiểm tra hàng loạt / mô phỏng nén JPEG khi cần.
