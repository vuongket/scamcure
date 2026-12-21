/**
 * ScamCure Chrome Extension — In-Page Crop Selector & Preview Modal (Shadow DOM isolated).
 *
 * Luồng chuẩn theo góp ý của Thầy Bách:
 * 1. Kéo chuột chọn vùng trên tab hiện tại (hỗ trợ phím Esc để hủy).
 * 2. Ẩn lớp phủ -> chụp vùng hiển thị -> ánh xạ tọa độ chính xác theo tỷ lệ thực
 *    `capturedNaturalWidth / window.innerWidth` (tự động khớp cả devicePixelRatio lẫn mức Zoom trình duyệt).
 * 3. Cắt ĐÚNG vùng đã chọn trên <canvas> (giới hạn cạnh dài <= 1400px, dung lượng <= 4MB) và hủy ngay ảnh toàn trang.
 * 4. Hiển thị HỘP XEM TRƯỚC ẢNH CROP (Preview) để người dùng kiểm tra vùng ảnh sẽ gửi.
 * 5. Chỉ khi người dùng chủ động bấm "Gửi vùng ảnh này tới ScamCure API" mới gửi đi và hiển thị:
 *    - 3 mức kết luận thận trọng (Có dấu hiệu ảnh AI / Chưa đủ cơ sở kết luận / Chưa phát hiện dấu hiệu AI theo mô hình này)
 *    - Điểm nghi ngờ (không phải xác suất)
 *    - Thời gian toàn trình thực tế (Extension E2E ms + Server ms + Model ms)
 *    - Đầy đủ cảnh báo giới hạn (screenshot/crop khác ảnh gốc, nguồn mới ChatGPT/Gemini, không xác nhận ảnh thật hay kết luận lừa đảo).
 */

(() => {
  const HOST_ID = "__scamcure_ext_host__";
  const MAX_CROP_SIDE_PX = 1400;
  const MAX_PAYLOAD_BYTES = 4 * 1024 * 1024;

  const existing = document.getElementById(HOST_ID);
  if (existing) {
    existing.remove();
  }

  const host = document.createElement("div");
  host.id = HOST_ID;
  host.style.all = "initial";
  host.style.position = "fixed";
  host.style.inset = "0";
  host.style.zIndex = "2147483647";
  host.style.pointerEvents = "auto";
  document.documentElement.appendChild(host);

  const shadow = host.attachShadow({ mode: "open" });

  const style = document.createElement("style");
  style.textContent = `
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    .overlay {
      position: fixed; inset: 0; cursor: crosshair; user-select: none;
      background: rgba(15, 23, 42, 0.32);
    }
    .hint-bar {
      position: fixed; top: 16px; left: 50%; transform: translateX(-50%);
      background: #0f172a; color: #f8fafc; padding: 10px 16px; border-radius: 999px;
      font-size: 13px; font-weight: 500; box-shadow: 0 8px 24px rgba(0,0,0,0.3);
      display: flex; align-items: center; gap: 12px; z-index: 2;
    }
    .hint-btn {
      background: #334155; color: #fff; border: none; border-radius: 999px;
      padding: 4px 10px; font-size: 12px; cursor: pointer;
    }
    .hint-btn:hover { background: #475569; }
    .sel-box {
      position: fixed; border: 2px solid #38bdf8;
      background: rgba(56, 189, 248, 0.12);
      box-shadow: 0 0 0 9999px rgba(15, 23, 42, 0.42);
      display: none; pointer-events: none;
    }
    .sel-size {
      position: absolute; bottom: -26px; left: 0;
      background: #0284c7; color: #fff; font-size: 11px; font-weight: 600;
      padding: 2px 7px; border-radius: 4px; white-space: nowrap;
    }
    .panel-wrap {
      position: fixed; top: 16px; right: 16px; width: 410px; max-width: calc(100vw - 32px);
      max-height: calc(100vh - 32px); overflow-y: auto;
      background: #ffffff; color: #0f172a; border-radius: 14px;
      box-shadow: 0 18px 48px rgba(15, 23, 42, 0.32); border: 1px solid #cbd5e1;
      padding: 16px; z-index: 3;
    }
    .panel-header {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid #e2e8f0;
    }
    .panel-title { font-size: 14px; font-weight: 700; color: #0f172a; }
    .close-btn {
      background: transparent; border: none; font-size: 18px; line-height: 1;
      color: #64748b; cursor: pointer; padding: 2px 6px; border-radius: 6px;
    }
    .close-btn:hover { background: #f1f5f9; color: #0f172a; }
    .preview-box {
      background: #f8fafc; border: 1px dashed #94a3b8; border-radius: 10px;
      padding: 8px; text-align: center; margin-bottom: 10px;
    }
    .preview-box img {
      max-width: 100%; max-height: 190px; border-radius: 6px; object-fit: contain;
      display: inline-block;
    }
    .meta-line { font-size: 11.5px; color: #475569; margin-top: 6px; }
    .privacy-note {
      background: #f0f9ff; border: 1px solid #bae6fd; color: #0369a1;
      font-size: 11.5px; line-height: 1.45; padding: 8px 10px; border-radius: 8px;
      margin-bottom: 10px;
    }
    .btn-row { display: flex; gap: 8px; margin-bottom: 8px; }
    .btn {
      flex: 1; padding: 9px 12px; border-radius: 8px; border: 1px solid transparent;
      font-size: 12.5px; font-weight: 600; cursor: pointer; text-align: center;
    }
    .btn-primary { background: #0284c7; color: #fff; }
    .btn-primary:hover { background: #0369a1; }
    .btn-primary:disabled { background: #94a3b8; cursor: wait; }
    .btn-secondary { background: #f1f5f9; color: #334155; border-color: #cbd5e1; }
    .btn-secondary:hover { background: #e2e8f0; }
    .verdict-banner {
      padding: 10px 12px; border-radius: 10px; font-size: 12.5px; font-weight: 700;
      margin: 10px 0; line-height: 1.4;
    }
    .tone-ai { background: #fffbeb; border: 1px solid #f59e0b; color: #92400e; }
    .tone-uncertain { background: #f1f5f9; border: 1px solid #64748b; color: #1e293b; }
    .tone-nosignal { background: #f0fdfa; border: 1px solid #5eead4; color: #115e59; }
    .model-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }
    .model-card {
      background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px;
      font-size: 11.5px; line-height: 1.45;
    }
    .model-name { font-weight: 700; color: #0f172a; margin-bottom: 3px; }
    .latency-bar {
      font-size: 11.5px; color: #334155; background: #f8fafc;
      border: 1px solid #e2e8f0; border-radius: 8px; padding: 7px 10px; margin-bottom: 10px;
    }
    .warn-box {
      background: #fff7ed; border: 1px solid #fed7aa; color: #7c2d12;
      font-size: 11.2px; line-height: 1.45; padding: 9px 10px; border-radius: 8px;
    }
    .warn-box ul { margin: 4px 0 0 16px; padding: 0; }
    .warn-box li { margin-bottom: 3px; }
    .err-box {
      background: #fef2f2; border: 1px solid #fecaca; color: #991b1b;
      font-size: 12px; line-height: 1.45; padding: 9px 10px; border-radius: 8px; margin-top: 8px;
    }
    .backup-link {
      display: block; text-align: center; font-size: 11.5px; color: #0284c7;
      text-decoration: none; margin-top: 8px; font-weight: 500;
    }
    .backup-link:hover { text-decoration: underline; }
  `;
  shadow.appendChild(style);

  const root = document.createElement("div");
  shadow.appendChild(root);

  function destroyAll() {
    window.removeEventListener("keydown", onKeyDown, true);
    host.remove();
  }

  function onKeyDown(e) {
    if (e.key === "Escape") {
      e.preventDefault();
      destroyAll();
    }
  }
  window.addEventListener("keydown", onKeyDown, true);

  function waitTwoFrames() {
    return new Promise((resolve) => {
      requestAnimationFrame(() => requestAnimationFrame(resolve));
    });
  }

  function verdictToneClass(text) {
    const s = String(text || "");
    if (s.includes("Có dấu hiệu ảnh AI") && !s.includes("Bất đồng")) {
      return "tone-ai";
    }
    if (s.includes("Bất đồng") || s.includes("Chưa đủ cơ sở kết luận")) {
      return "tone-uncertain";
    }
    return "tone-nosignal";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function startSelectionMode() {
    host.style.inset = "0";
    host.style.width = "100vw";
    host.style.height = "100vh";
    host.style.pointerEvents = "auto";
    root.innerHTML = "";

    const overlay = document.createElement("div");
    overlay.className = "overlay";

    const hint = document.createElement("div");
    hint.className = "hint-bar";
    hint.innerHTML = `
      <span>Kéo chuột khoanh vùng bức ảnh cần kiểm tra (chỉ gửi vùng đã chọn)</span>
      <button class="hint-btn" type="button">Hủy (Esc)</button>
    `;
    hint.querySelector("button").addEventListener("click", destroyAll);

    const selBox = document.createElement("div");
    selBox.className = "sel-box";
    const selSize = document.createElement("div");
    selSize.className = "sel-size";
    selBox.appendChild(selSize);

    overlay.appendChild(hint);
    overlay.appendChild(selBox);
    root.appendChild(overlay);

    let dragging = false;
    let startX = 0;
    let startY = 0;
    let rect = null;

    overlay.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || e.target.tagName === "BUTTON") return;
      dragging = true;
      startX = e.clientX;
      startY = e.clientY;
      rect = { x: startX, y: startY, width: 0, height: 0 };
      selBox.style.display = "block";
    });

    overlay.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      const x = Math.min(startX, e.clientX);
      const y = Math.min(startY, e.clientY);
      const w = Math.abs(e.clientX - startX);
      const h = Math.abs(e.clientY - startY);
      rect = { x, y, width: w, height: h };
      selBox.style.left = `${x}px`;
      selBox.style.top = `${y}px`;
      selBox.style.width = `${w}px`;
      selBox.style.height = `${h}px`;
      selSize.textContent = `${Math.round(w)} × ${Math.round(h)} px`;
    });

    overlay.addEventListener("mouseup", async () => {
      if (!dragging) return;
      dragging = false;
      if (!rect || rect.width < 24 || rect.height < 24) {
        selBox.style.display = "none";
        return;
      }

      const viewportW = window.innerWidth;
      const viewportH = window.innerHeight;
      const dpr = window.devicePixelRatio || 1;

      // Ẩn hoàn toàn lớp phủ trước khi chụp để viền xanh & nền mờ không lọt vào ảnh crop!
      overlay.style.display = "none";
      await waitTwoFrames();

      chrome.runtime.sendMessage({ type: "SCAMCURE_CAPTURE_VISIBLE_TAB" }, (resp) => {
        if (!resp || !resp.ok || !resp.dataUrl) {
          renderErrorPanel(
            (resp && resp.error) || "Không chụp được vùng hiển thị của tab hiện tại."
          );
          return;
        }
        cropViewportDataUrl(resp.dataUrl, rect, viewportW, viewportH, dpr);
      });
    });
  }

  function cropViewportDataUrl(fullDataUrl, cssRect, viewportW, viewportH, dpr) {
    const fullImg = new Image();
    fullImg.onload = () => {
      // Tỷ lệ thực giữa ảnh chụp từ captureVisibleTab và CSS viewport (xử lý đồng thời cả OS DPR lẫn Chrome Zoom)
      const scaleX = fullImg.naturalWidth / Math.max(1, viewportW);
      const scaleY = fullImg.naturalHeight / Math.max(1, viewportH);

      const sx = Math.max(0, Math.round(cssRect.x * scaleX));
      const sy = Math.max(0, Math.round(cssRect.y * scaleY));
      const sw = Math.min(fullImg.naturalWidth - sx, Math.max(16, Math.round(cssRect.width * scaleX)));
      const sh = Math.min(fullImg.naturalHeight - sy, Math.max(16, Math.round(cssRect.height * scaleY)));

      let outW = sw;
      let outH = sh;
      if (Math.max(outW, outH) > MAX_CROP_SIDE_PX) {
        const ratio = MAX_CROP_SIDE_PX / Math.max(outW, outH);
        outW = Math.max(16, Math.round(outW * ratio));
        outH = Math.max(16, Math.round(outH * ratio));
      }
      // Giữ kích thước chẵn pixel cho toán tử 2x2 của NPR
      if (outW % 2 === 1) outW -= 1;
      if (outH % 2 === 1) outH -= 1;

      const canvas = document.createElement("canvas");
      canvas.width = outW;
      canvas.height = outH;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(fullImg, sx, sy, sw, sh, 0, 0, outW, outH);

      const cropDataUrl = canvas.toDataURL("image/png");
      // Xóa tham chiếu ảnh toàn trang ngay lập tức
      fullImg.src = "";

      const approxBytes = Math.round(((cropDataUrl.length - cropDataUrl.indexOf(",") - 1) * 3) / 4);
      if (approxBytes > MAX_PAYLOAD_BYTES) {
        renderErrorPanel(
          `Vùng ảnh đã chọn quá lớn (${(approxBytes / (1024 * 1024)).toFixed(2)} MB > 4.0 MB). Vui lòng khoanh gọn vào đúng bức ảnh cần kiểm tra.`
        );
        return;
      }

      renderPreviewAndAnalyzePanel(cropDataUrl, {
        crop_width_px: outW,
        crop_height_px: outH,
        approx_bytes: approxBytes,
        device_pixel_ratio: dpr,
        effective_capture_scale_x: Number(scaleX.toFixed(3)),
        effective_capture_scale_y: Number(scaleY.toFixed(3)),
        input_mode: "chrome_captureVisibleTab_png_crop",
      });
    };
    fullImg.onerror = () => {
      renderErrorPanel("Không đọc được dữ liệu ảnh vùng chụp màn hình.");
    };
    fullImg.src = fullDataUrl;
  }

  function switchHostToCornerCard() {
    // Thu gọn host về góc phải để người dùng vẫn cuộn/đọc trang web bình thường khi xem kết quả
    host.style.inset = "auto";
    host.style.top = "0";
    host.style.right = "0";
    host.style.width = "0";
    host.style.height = "0";
  }

  function renderErrorPanel(errMsg) {
    switchHostToCornerCard();
    root.innerHTML = `
      <div class="panel-wrap">
        <div class="panel-header">
          <div class="panel-title">ScamCure — Kiểm tra vùng ảnh (Prototype)</div>
          <button class="close-btn" type="button" title="Đóng">×</button>
        </div>
        <div class="err-box">${escapeHtml(errMsg)}</div>
        <div class="btn-row" style="margin-top: 10px;">
          <button class="btn btn-secondary" id="sc-retry" type="button">Khoanh lại</button>
          <button class="btn btn-secondary" id="sc-close" type="button">Đóng</button>
        </div>
      </div>
    `;
    root.querySelector(".close-btn").addEventListener("click", destroyAll);
    root.querySelector("#sc-close").addEventListener("click", destroyAll);
    root.querySelector("#sc-retry").addEventListener("click", startSelectionMode);
  }

  function renderPreviewAndAnalyzePanel(cropDataUrl, cropMeta) {
    switchHostToCornerCard();
    const kb = (cropMeta.approx_bytes / 1024).toFixed(1);

    root.innerHTML = `
      <div class="panel-wrap">
        <div class="panel-header">
          <div class="panel-title">ScamCure — Xem trước vùng ảnh đã chọn</div>
          <button class="close-btn" type="button" title="Đóng & xóa ảnh tạm">×</button>
        </div>
        <div class="preview-box">
          <img alt="Xem trước vùng ảnh crop" src="${cropDataUrl}" />
          <div class="meta-line">
            Kích thước vùng cắt: <strong>${cropMeta.crop_width_px} × ${cropMeta.crop_height_px} px</strong>
            (~${kb} KB PNG | tỉ lệ DPR/Zoom: ${cropMeta.effective_capture_scale_x}x)
          </div>
        </div>
        <div class="privacy-note">
          <strong>Quyền riêng tư:</strong> Chỉ đúng vùng ảnh xem trước ở trên được gửi tới ScamCure API khi bạn bấm nút gửi bên dưới
          (không gửi toàn trang web; server xử lý trên RAM và <strong>không lưu ảnh</strong>).
        </div>
        <div class="btn-row">
          <button class="btn btn-primary" id="sc-send-btn" type="button">Gửi vùng ảnh này tới ScamCure API</button>
        </div>
        <div class="btn-row">
          <button class="btn btn-secondary" id="sc-reselect-btn" type="button">Khoanh lại vùng khác</button>
          <button class="btn btn-secondary" id="sc-cancel-btn" type="button">Hủy & Xóa ảnh tạm</button>
        </div>
        <div id="sc-result-slot"></div>
      </div>
    `;

    root.querySelector(".close-btn").addEventListener("click", destroyAll);
    root.querySelector("#sc-cancel-btn").addEventListener("click", destroyAll);
    root.querySelector("#sc-reselect-btn").addEventListener("click", startSelectionMode);

    const sendBtn = root.querySelector("#sc-send-btn");
    const resultSlot = root.querySelector("#sc-result-slot");

    sendBtn.addEventListener("click", () => {
      sendBtn.disabled = true;
      sendBtn.textContent = "Đang gửi & phân tích (UFD + NPR)...";
      resultSlot.innerHTML = "";
      const tClientStart = performance.now();

      chrome.runtime.sendMessage(
        {
          type: "SCAMCURE_ANALYZE_CROP",
          imageBase64: cropDataUrl,
          cropMeta,
        },
        (resp) => {
          const clientE2eMs = Math.round(performance.now() - tClientStart);
          sendBtn.disabled = false;
          sendBtn.textContent = "Gửi kiểm tra lại vùng ảnh này";

          if (!resp || !resp.ok || !resp.result) {
            resultSlot.innerHTML = `<div class="err-box">${escapeHtml(
              (resp && resp.error) || "Không nhận được phản hồi hợp lệ từ ScamCure API."
            )}</div>`;
            return;
          }

          const r = resp.result;
          const ufd = r.models && r.models.UFD;
          const npr = r.models && r.models.NPR;
          const tone = verdictToneClass(r.consensus);

          const modelCardHtml = (m, title) => {
            if (!m) {
              return `<div class="model-card"><div class="model-name">${escapeHtml(title)}</div><div>Không bật</div></div>`;
            }
            return `
              <div class="model-card">
                <div class="model-name">${escapeHtml(title)} (${escapeHtml(m.device)})</div>
                <div><strong>Kết luận:</strong> ${escapeHtml(m.verdict)}</div>
                <div><strong>Điểm nghi ngờ:</strong> <code>${Number(m.score).toFixed(6)}</code></div>
                <div style="color:#64748b;font-size:10.5px;">Ngưỡng: [${Number(m.thresholds.low).toFixed(4)}, ${Number(m.thresholds.high).toFixed(4)}]</div>
                <div style="color:#475569;font-size:10.5px;">Model time: ${Number(m.model_latency_ms).toFixed(1)} ms</div>
              </div>
            `;
          };

          resultSlot.innerHTML = `
            <div class="verdict-banner ${tone}">
              ${escapeHtml(r.consensus)}
            </div>
            <div class="model-grid">
              ${modelCardHtml(ufd, "UFD (CLIP)")}
              ${modelCardHtml(npr, "NPR (Pixel 2x2)")}
            </div>
            <div class="latency-bar">
              <strong>Độ trễ thực tế yêu cầu này:</strong> Toàn trình Extension = <strong>${clientE2eMs} ms</strong>
              (Server xử lý: <strong>${Number(r.server_total_ms).toFixed(1)} ms</strong> | Lưu ảnh trên server: <code>Không</code>)
            </div>
            <div class="warn-box">
              <strong>⚠️ Giới hạn bắt buộc khi đọc kết quả:</strong>
              <ul>
                <li><strong>Điểm nghi ngờ</strong> không phải xác suất đã hiệu chỉnh.</li>
                <li><em>"Chưa phát hiện dấu hiệu AI theo mô hình này"</em> <strong>không xác nhận ảnh thật hay giao dịch an toàn</strong> (ảnh vẫn có thể do AI tạo/chỉnh sửa).</li>
                <li><em>"Có dấu hiệu ảnh AI"</em> <strong>không tự đồng nghĩa cá nhân hay giao dịch là lừa đảo</strong>.</li>
                <li>Ảnh chụp vùng màn hình (<code>screenshot/crop</code>) đã biến đổi tín hiệu so với file gốc, và mô hình chưa kiểm chứng đầy đủ trên nguồn sinh mới (ChatGPT, Gemini...).</li>
              </ul>
            </div>
            <a class="backup-link" href="${escapeHtml(r.api_url)}" target="_blank" rel="noopener noreferrer">
              Mở giao diện Web Gradio đầy đủ (Demo dự phòng & tải file gốc) ↗
            </a>
          `;
        }
      );
    });
  }

  startSelectionMode();
})();
