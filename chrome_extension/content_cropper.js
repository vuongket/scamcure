/**
 * ScamCure Chrome Extension — Minimalist In-Page Crop Selector & Result Modal (Shadow DOM + Canvas).
 *
 * - Giải mã & cắt ảnh trên RAM trong Background Service Worker (`OffscreenCanvas`), miễn nhiễm CSP `img-src`.
 * - Giao diện tối giản đồng bộ Web UI: hiển thị kết luận trực quan 3 mức cho người dùng phổ thông;
 *   toàn bộ thông số mô hình riêng lẻ (`UFD`, `NPR`, `CLIP_LP`) được gói gọn trong mục "Chi tiết kỹ thuật".
 */

(() => {
  const HOST_ID = "__scamcure_ext_host__";
  const LABEL_AI_SIGNAL = "Có dấu hiệu ảnh AI";
  const LABEL_UNCERTAIN = "Chưa đủ cơ sở kết luận";
  const LABEL_NO_AI_SIGNAL = "Chưa phát hiện dấu hiệu AI theo mô hình này";

  const existing = document.getElementById(HOST_ID);
  if (existing) existing.remove();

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
    * { box-sizing: border-box; font-family: "Be Vietnam Pro", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
    .overlay {
      position: fixed; inset: 0; cursor: crosshair; user-select: none;
      background: rgba(15, 23, 42, 0.34);
    }
    .hint-bar {
      position: fixed; top: 18px; left: 50%; transform: translateX(-50%);
      background: rgba(15, 23, 42, 0.92); backdrop-filter: blur(10px);
      color: #f8fafc; padding: 9px 14px 9px 18px; border-radius: 999px;
      font-size: 13px; font-weight: 500;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
      border: 1px solid rgba(255, 255, 255, 0.1);
      display: flex; align-items: center; gap: 12px; z-index: 2;
    }
    .hint-btn {
      background: rgba(255, 255, 255, 0.14); color: #fff; border: none; border-radius: 999px;
      padding: 4px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    .hint-btn:hover { background: rgba(255, 255, 255, 0.24); }
    .sel-box {
      position: fixed; border: 2px solid #38bdf8; border-radius: 4px;
      background: rgba(56, 189, 248, 0.1);
      box-shadow: 0 0 0 9999px rgba(15, 23, 42, 0.44);
      display: none; pointer-events: none;
    }
    .sel-size {
      position: absolute; bottom: -26px; left: 0;
      background: #0f62a5; color: #fff; font-size: 11px; font-weight: 600;
      padding: 2px 8px; border-radius: 6px; white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }
    @keyframes popIn {
      from { opacity: 0; transform: translate3d(0, -8px, 0) scale(0.985); }
      to { opacity: 1; transform: translate3d(0, 0, 0) scale(1); }
    }
    @keyframes scanSweep {
      0% { transform: translateY(-100%); }
      50% { transform: translateY(100%); }
      100% { transform: translateY(-100%); }
    }
    .panel-wrap {
      position: fixed; top: 16px; right: 16px; width: 380px; max-width: calc(100vw - 32px);
      max-height: calc(100vh - 32px); overflow-y: auto;
      background: #111724; color: #f1f5f9; border-radius: 18px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.45), 0 24px 56px -12px rgba(0, 0, 0, 0.72), inset 0 1px 0 rgba(255, 255, 255, 0.08);
      border: 1px solid rgba(255, 255, 255, 0.1);
      padding: 14px; z-index: 3;
      animation: popIn 0.24s cubic-bezier(0.16, 1, 0.3, 1) both;
    }
    .panel-header {
      display: flex; align-items: center; justify-content: space-between;
      margin-bottom: 12px;
    }
    .brand-row { display: flex; align-items: center; gap: 8px; }
    .brand-badge {
      width: 28px; height: 28px; border-radius: 8px;
      background: #182338; border: 1px solid rgba(249, 115, 22, 0.4);
      color: #f97316; display: inline-flex; align-items: center; justify-content: center;
      box-shadow: 0 2px 8px rgba(249, 115, 22, 0.25);
    }
    .panel-title { font-size: 14px; font-weight: 700; letter-spacing: -0.02em; color: #f8fafc; }
    .close-btn {
      width: 28px; height: 28px; border-radius: 8px; border: 1px solid transparent;
      background: transparent; color: #94a3b8; cursor: pointer;
      display: inline-flex; align-items: center; justify-content: center;
    }
    .close-btn:hover { background: rgba(255, 255, 255, 0.08); color: #f8fafc; }
    .preview-stage {
      position: relative; background: #0b0f17; border-radius: 12px; overflow: hidden;
      padding: 8px; text-align: center; border: 1px solid rgba(255, 255, 255, 0.07);
    }
    .preview-stage canvas {
      max-width: 100%; max-height: 210px; width: auto; height: auto;
      border-radius: 8px; display: inline-block; vertical-align: middle;
    }
    .scan-beam {
      position: absolute; inset: 0; opacity: 0; pointer-events: none;
      background: linear-gradient(180deg, transparent 0%, rgba(56, 189, 248, 0.1) 42%, rgba(56, 189, 248, 0.42) 50%, rgba(56, 189, 248, 0.1) 58%, transparent 100%);
      transform: translateY(-100%);
    }
    .preview-stage.is-scanning .scan-beam {
      opacity: 1; animation: scanSweep 1.5s ease-in-out infinite;
    }
    .meta-strip {
      display: flex; align-items: center; justify-content: space-between; gap: 6px;
      font-size: 11px; color: #94a3b8; margin: 8px 2px 10px;
      font-variant-numeric: tabular-nums;
    }
    .privacy-chip {
      background: rgba(56, 189, 248, 0.13); color: #7dd3fc; font-weight: 600;
      padding: 2px 8px; border-radius: 999px; font-size: 10.5px;
      border: 1px solid rgba(56, 189, 248, 0.25);
    }
    .btn-row { display: flex; gap: 6px; margin-bottom: 6px; }
    .btn {
      flex: 1; padding: 9px 12px; border-radius: 10px; border: 1px solid transparent;
      font-size: 12.5px; font-weight: 600; cursor: pointer; text-align: center;
      transition: background-color 0.15s ease, transform 0.1s ease;
    }
    .btn:active:not(:disabled) { transform: scale(0.985); }
    .btn-primary {
      background: linear-gradient(180deg, #1676b8 0%, #0e5a94 100%);
      color: #fff; border-color: #0c5287;
      box-shadow: 0 2px 10px -2px rgba(15, 98, 165, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.2);
    }
    .btn-primary:hover:not(:disabled) { background: linear-gradient(180deg, #1a83cb 0%, #0f62a5 100%); }
    .btn-primary:disabled { opacity: 0.65; cursor: wait; }
    .btn-secondary {
      background: #1a2234; color: #e2e8f0; border-color: rgba(255, 255, 255, 0.12);
      padding: 7px 10px; font-size: 12px;
    }
    .btn-secondary:hover { background: #232d44; }

    /* High-Impact Highlighted Single-Result Spotlight Card */
    .verdict-card {
      margin-top: 10px; padding: 15px 15px 14px 17px; border-radius: 15px;
      border: 1.5px solid transparent; position: relative; overflow: hidden;
      animation: popIn 0.25s cubic-bezier(0.16, 1, 0.3, 1) both;
    }
    .verdict-card::before {
      content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px;
    }
    .tone-neutral {
      background: linear-gradient(135deg, rgba(16, 185, 129, 0.28) 0%, rgba(5, 150, 105, 0.12) 100%);
      border-color: rgba(52, 211, 153, 0.65);
      box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.2), 0 12px 32px -8px rgba(16, 185, 129, 0.42);
    }
    .tone-neutral::before { background: #10b981; }
    .tone-uncertain {
      background: linear-gradient(135deg, rgba(245, 158, 11, 0.3) 0%, rgba(180, 83, 9, 0.14) 100%);
      border-color: rgba(251, 191, 36, 0.7);
      box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.22), 0 12px 32px -8px rgba(245, 158, 11, 0.42);
    }
    .tone-uncertain::before { background: #f59e0b; }
    .tone-alert {
      background: linear-gradient(135deg, rgba(239, 68, 68, 0.32) 0%, rgba(153, 27, 27, 0.15) 100%);
      border-color: rgba(248, 113, 113, 0.72);
      box-shadow: 0 0 0 1px rgba(239, 68, 68, 0.24), 0 12px 34px -8px rgba(239, 68, 68, 0.48);
    }
    .tone-alert::before { background: #ef4444; }

    .verdict-row {
      display: flex; align-items: flex-start; gap: 12px;
    }
    .verdict-icon {
      width: 42px; height: 42px; border-radius: 12px; flex-shrink: 0;
      display: inline-flex; align-items: center; justify-content: center;
      color: #ffffff;
    }
    .tone-neutral .verdict-icon {
      background: linear-gradient(180deg, #10b981 0%, #059669 100%);
      box-shadow: 0 4px 14px rgba(16, 185, 129, 0.48);
    }
    .tone-uncertain .verdict-icon {
      background: linear-gradient(180deg, #f59e0b 0%, #d97706 100%);
      box-shadow: 0 4px 14px rgba(245, 158, 11, 0.48);
    }
    .tone-alert .verdict-icon {
      background: linear-gradient(180deg, #ef4444 0%, #dc2626 100%);
      box-shadow: 0 4px 14px rgba(239, 68, 68, 0.5);
    }

    .verdict-body { min-width: 0; flex: 1; }
    .verdict-title {
      font-size: 16.5px; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 5px; line-height: 1.26;
      color: #ffffff;
    }
    .tone-neutral .verdict-title { color: #ecfdf5; }
    .tone-uncertain .verdict-title { color: #fffbeb; }
    .tone-alert .verdict-title { color: #fef2f2; }

    .verdict-sub {
      font-size: 11.8px; line-height: 1.45; color: #e2e8f0; margin: 0;
    }

    /* Collapsible Technical Details (Dark) */
    .tech-details {
      margin-top: 8px; border: 1px solid rgba(255, 255, 255, 0.09);
      border-radius: 12px; background: #0e1420; overflow: hidden;
    }
    .tech-details summary {
      list-style: none; cursor: pointer; padding: 9px 11px;
      font-size: 11.5px; font-weight: 600; color: #cbd5e1;
      display: flex; align-items: center; justify-content: space-between;
    }
    .tech-details summary::-webkit-details-marker { display: none; }
    .tech-details summary::after { content: "▾"; font-size: 12px; color: #94a3b8; }
    .tech-details[open] summary::after { transform: rotate(180deg); color: #38bdf8; }
    .tech-body { padding: 0 10px 10px; border-top: 1px solid rgba(255, 255, 255, 0.07); }
    .tech-note { font-size: 10.5px; color: #94a3b8; margin: 7px 0; }
    .model-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 7px; }
    .model-card {
      background: #141c2c; border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px;
      padding: 7px 8px; font-size: 10.8px; line-height: 1.4; color: #cbd5e1;
    }
    .model-card.exp { grid-column: 1 / -1; border-style: dashed; border-color: rgba(56, 189, 248, 0.35); background: rgba(56, 189, 248, 0.07); }
    .model-name { font-weight: 700; color: #f8fafc; margin-bottom: 2px; }
    .latency-bar {
      font-size: 10.5px; color: #94a3b8; background: #1a2234;
      border-radius: 7px; padding: 5px 8px; font-variant-numeric: tabular-nums;
    }
    .err-box {
      background: rgba(185, 28, 28, 0.18); border: 1px solid rgba(248, 113, 113, 0.35); color: #fca5a5;
      font-size: 12px; line-height: 1.45; padding: 9px 10px; border-radius: 10px; margin-top: 8px;
    }
    .backup-link {
      display: block; text-align: center; font-size: 11px; color: #38bdf8;
      text-decoration: none; margin-top: 9px; font-weight: 600;
    }
    .backup-link:hover { text-decoration: underline; }
  `;
  shadow.appendChild(style);

  const root = document.createElement("div");
  shadow.appendChild(root);

  function discardPendingAndDestroy() {
    try {
      chrome.runtime.sendMessage({ type: "SCAMCURE_DISCARD_PENDING_CROP" });
    } catch (_err) {
      // ignore
    }
    window.removeEventListener("keydown", onKeyDown, true);
    host.remove();
  }

  function onKeyDown(e) {
    if (e.key === "Escape") {
      e.preventDefault();
      discardPendingAndDestroy();
    }
  }
  window.addEventListener("keydown", onKeyDown, true);

  function waitCleanPaint() {
    return new Promise((resolve) => {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => setTimeout(resolve, 25));
      });
    });
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function paintRgbaBase64ToCanvas(canvas, width, height, rgbaB64) {
    canvas.width = width;
    canvas.height = height;
    const binStr = atob(rgbaB64);
    const arr = new Uint8ClampedArray(binStr.length);
    for (let i = 0; i < binStr.length; i++) {
      arr[i] = binStr.charCodeAt(i);
    }
    const imgData = new ImageData(arr, width, height);
    canvas.getContext("2d").putImageData(imgData, 0, 0);
  }

  function buildSimpleVerdict(resObj) {
    const modelsObj = (resObj && resObj.models) || {};
    const v =
      (resObj && resObj.primary_verdict) ||
      (modelsObj.CLIP_LP && modelsObj.CLIP_LP.verdict) ||
      (modelsObj.UFD && modelsObj.UFD.verdict) ||
      LABEL_UNCERTAIN;

    if (v === LABEL_AI_SIGNAL) {
      return {
        tone: "alert",
        title: LABEL_AI_SIGNAL,
        sub: "Hãy xác minh lại trước khi tin (không tự kết luận người gửi lừa đảo).",
      };
    }
    if (v === LABEL_UNCERTAIN) {
      return {
        tone: "uncertain",
        title: LABEL_UNCERTAIN,
        sub: "Tín hiệu chưa rõ — không nên vội tin chỉ dựa vào vùng ảnh này.",
      };
    }
    return {
      tone: "neutral",
      title: LABEL_NO_AI_SIGNAL,
      sub: "Chưa xác nhận ảnh thật hay giao dịch an toàn — vẫn nên kiểm chứng nếu bất thường.",
    };
  }

  const SHIELD_SVG = `<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="15.5" cy="5.5" r="2.5"/><path d="M15.5 8v7a5.5 5.5 0 0 1-11 0v-2.5l3 2.5"/><line x1="13" y1="6.8" x2="9.5" y2="9.2"/><circle cx="10" cy="14.5" r="1.5" fill="currentColor" stroke="none"/></svg>`;
  const CLOSE_SVG = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6L6 18M6 6l12 12"/></svg>`;

  function startSelectionMode() {
    try {
      chrome.runtime.sendMessage({ type: "SCAMCURE_DISCARD_PENDING_CROP" });
    } catch (_err) {
      // ignore
    }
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
      <span>Kéo chuột khoanh đúng vùng ảnh cần kiểm tra</span>
      <button class="hint-btn" type="button">Hủy (Esc)</button>
    `;
    hint.querySelector("button").addEventListener("click", discardPendingAndDestroy);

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

      overlay.style.display = "none";
      await waitCleanPaint();

      chrome.runtime.sendMessage(
        { type: "SCAMCURE_CAPTURE_AND_CROP", cssRect: rect, viewportW, viewportH, dpr },
        (resp) => {
          if (!resp || !resp.ok) {
            renderErrorPanel((resp && resp.error) || "Không thể chụp vùng hiển thị trên trang này.");
            return;
          }
          renderPreviewAndAnalyzePanel(resp.cropMeta, resp.thumbWidth, resp.thumbHeight, resp.thumbRgbaB64);
        }
      );
    });
  }

  function switchHostToCornerCard() {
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
          <div class="brand-row">
            <span class="brand-badge">${SHIELD_SVG}</span>
            <span class="panel-title">ScamCure</span>
          </div>
          <button class="close-btn" type="button" title="Đóng">${CLOSE_SVG}</button>
        </div>
        <div class="err-box">${escapeHtml(errMsg)}</div>
        <div class="btn-row" style="margin-top: 10px;">
          <button class="btn btn-secondary" id="sc-retry" type="button">Khoanh lại</button>
          <button class="btn btn-secondary" id="sc-close" type="button">Đóng</button>
        </div>
      </div>
    `;
    root.querySelector(".close-btn").addEventListener("click", discardPendingAndDestroy);
    root.querySelector("#sc-close").addEventListener("click", discardPendingAndDestroy);
    root.querySelector("#sc-retry").addEventListener("click", startSelectionMode);
  }

  function renderPreviewAndAnalyzePanel(cropMeta, thumbWidth, thumbHeight, thumbRgbaB64) {
    switchHostToCornerCard();
    const kb = Math.max(1, Math.round(cropMeta.approx_bytes / 1024));

    root.innerHTML = `
      <div class="panel-wrap">
        <div class="panel-header">
          <div class="brand-row">
            <span class="brand-badge">${SHIELD_SVG}</span>
            <span class="panel-title">ScamCure</span>
          </div>
          <button class="close-btn" type="button" title="Đóng & xóa ảnh tạm">${CLOSE_SVG}</button>
        </div>

        <div id="sc-preview-stage" class="preview-stage">
          <canvas id="sc-preview-canvas"></canvas>
          <div class="scan-beam"></div>
        </div>

        <div class="meta-strip">
          <span>${cropMeta.crop_width_px} × ${cropMeta.crop_height_px} px · ${kb} KB</span>
          <span class="privacy-chip">Chỉ gửi vùng cắt · Không lưu ảnh</span>
        </div>

        <div id="sc-result-slot"></div>
        <div class="btn-row" style="margin-top: 10px;">
          <button class="btn btn-primary" id="sc-send-btn" type="button">Kiểm tra vùng ảnh này</button>
        </div>
        <div class="btn-row">
          <button class="btn btn-secondary" id="sc-reselect-btn" type="button">Khoanh lại</button>
          <button class="btn btn-secondary" id="sc-cancel-btn" type="button">Hủy</button>
        </div>
      </div>
    `;

    paintRgbaBase64ToCanvas(root.querySelector("#sc-preview-canvas"), thumbWidth, thumbHeight, thumbRgbaB64);

    root.querySelector(".close-btn").addEventListener("click", discardPendingAndDestroy);
    root.querySelector("#sc-cancel-btn").addEventListener("click", discardPendingAndDestroy);
    root.querySelector("#sc-reselect-btn").addEventListener("click", startSelectionMode);

    const previewStage = root.querySelector("#sc-preview-stage");
    const sendBtn = root.querySelector("#sc-send-btn");
    const resultSlot = root.querySelector("#sc-result-slot");

    sendBtn.addEventListener("click", () => {
      sendBtn.disabled = true;
      sendBtn.textContent = "Đang kiểm tra...";
      previewStage.classList.add("is-scanning");
      resultSlot.innerHTML = "";
      const tClientStart = performance.now();

      chrome.runtime.sendMessage({ type: "SCAMCURE_ANALYZE_CROP" }, (resp) => {
        const clientE2eMs = Math.round(performance.now() - tClientStart);
        previewStage.classList.remove("is-scanning");
        sendBtn.disabled = false;
        sendBtn.textContent = "Kiểm tra lại";

        if (!resp || !resp.ok || !resp.result) {
          resultSlot.innerHTML = `<div class="err-box">${escapeHtml(
            (resp && resp.error) || "Không nhận được phản hồi từ máy chủ ScamCure."
          )}</div>`;
          return;
        }

        const r = resp.result;
        const models = r.models || {};
        const vm = buildSimpleVerdict(r);

        const modelCardHtml = (m, title, isExp = false) => {
          if (!m) return "";
          return `
            <div class="model-card${isExp ? " exp" : ""}">
              <div class="model-name">${escapeHtml(title)} (${escapeHtml(m.device)})</div>
              <div>${escapeHtml(m.verdict)}</div>
              <div>Điểm nghi ngờ: <strong>${Number(m.score).toFixed(6)}</strong></div>
              <div style="color:#64748b;font-size:10px;">Ngưỡng: [${Number(m.thresholds.low).toFixed(4)}, ${Number(m.thresholds.high).toFixed(4)}] · ${Number(m.model_latency_ms).toFixed(1)} ms</div>
            </div>
          `;
        };

        const cleanBase = String(r.api_url || "").replace(/\/+$/, "");

        const iconSvg =
          vm.tone === "alert"
            ? `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`
            : vm.tone === "uncertain"
            ? `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`
            : `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.5L4.5 5.8V11.6C4.5 16.4 7.7 20.6 12 21.8C16.3 20.6 19.5 16.4 19.5 11.6V5.8L12 2.5Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="16.5" x2="12.01" y2="16.5"/></svg>`;

        resultSlot.innerHTML = `
          <div class="verdict-card tone-${vm.tone}">
            <div class="verdict-row">
              <div class="verdict-icon" aria-hidden="true">${iconSvg}</div>
              <div class="verdict-body">
                <div class="verdict-title">${escapeHtml(vm.title)}</div>
                <p class="verdict-sub">${escapeHtml(vm.sub)}</p>
              </div>
            </div>
          </div>

          <details class="tech-details">
            <summary>Chi tiết &amp; Giới hạn mô hình</summary>
            <div class="tech-body">
              <div class="tech-note">
                Con số bên dưới là <strong>Điểm nghi ngờ</strong> (không phải xác suất %). Kết quả không khẳng định ảnh thật/an toàn và không tự kết luận lừa đảo; ảnh chụp màn hình hoặc từ công cụ AI mới có thể giảm độ chính xác.
              </div>
              <div class="model-grid">
                ${modelCardHtml(models.CLIP_LP, "CLIP_LP (Mô hình chính đa nguồn)", true)}
                ${modelCardHtml(models.UFD, "UFD (Mô hình nền đối chiếu)")}
                ${modelCardHtml(models.NPR, "NPR (Đối chiếu nghiên cứu)")}
              </div>
              <div class="latency-bar">
                Toàn trình: <strong>${clientE2eMs} ms</strong> · Server: <strong>${Number(r.server_total_ms).toFixed(1)} ms</strong> · Lưu ảnh: Không
              </div>
            </div>
          </details>

          <a class="backup-link" href="${escapeHtml(cleanBase)}/ui/" target="_blank" rel="noopener noreferrer">
            Mở giao diện Web ScamCure đầy đủ ↗
          </a>
        `;
      });
    });
  }

  startSelectionMode();
})();
