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
      background: linear-gradient(180deg, #1676b8 0%, #0e5a94 100%);
      color: #fff; display: inline-flex; align-items: center; justify-content: center;
      box-shadow: 0 2px 8px rgba(15, 98, 165, 0.45);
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

    /* Minimalist Dark 3-Level Verdict Card */
    .verdict-card {
      margin-top: 10px; padding: 12px; border-radius: 14px;
      border: 1px solid transparent; position: relative; overflow: hidden;
      animation: popIn 0.25s cubic-bezier(0.16, 1, 0.3, 1) both;
    }
    .verdict-card::before {
      content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3.5px;
    }
    .tone-neutral { background: rgba(14, 116, 144, 0.16); border-color: rgba(56, 189, 248, 0.3); }
    .tone-neutral::before { background: #38bdf8; }
    .tone-uncertain { background: rgba(180, 83, 9, 0.18); border-color: rgba(251, 191, 36, 0.32); }
    .tone-uncertain::before { background: #fbbf24; }
    .tone-alert { background: rgba(185, 28, 28, 0.18); border-color: rgba(248, 113, 113, 0.34); }
    .tone-alert::before { background: #f87171; }

    .verdict-eyebrow {
      font-size: 10px; font-weight: 700; letter-spacing: 0.06em; color: #94a3b8;
    }
    .verdict-title {
      font-size: 14px; font-weight: 700; color: #f8fafc; margin: 2px 0 8px; line-height: 1.3;
    }

    .level-meter {
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 8px;
    }
    .m-step { display: flex; flex-direction: column; gap: 3px; opacity: 0.34; }
    .m-step.active { opacity: 1; }
    .m-bar { height: 6px; border-radius: 999px; background: rgba(255, 255, 255, 0.18); }
    .m-step.active[data-t="neutral"] .m-bar { background: #38bdf8; }
    .m-step.active[data-t="uncertain"] .m-bar { background: #fbbf24; }
    .m-step.active[data-t="alert"] .m-bar { background: #f87171; }
    .m-lbl { font-size: 10px; font-weight: 600; color: #94a3b8; line-height: 1.2; }
    .m-step.active[data-t="neutral"] .m-lbl { color: #7dd3fc; font-weight: 700; }
    .m-step.active[data-t="uncertain"] .m-lbl { color: #fcd34d; font-weight: 700; }
    .m-step.active[data-t="alert"] .m-lbl { color: #fca5a5; font-weight: 700; }

    .verdict-explain {
      font-size: 12px; line-height: 1.48; color: #e2e8f0; margin: 0 0 8px;
    }
    .guardrail-mini {
      font-size: 10.8px; line-height: 1.42; color: #cbd5e1;
      background: rgba(11, 15, 23, 0.55); padding: 6px 8px; border-radius: 8px;
      border: 1px solid rgba(255, 255, 255, 0.08);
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

  function buildSimpleVerdict(modelsObj) {
    const keys = Object.keys(modelsObj || {});
    const verdicts = keys.map((k) => modelsObj[k].verdict);
    const uniq = [...new Set(verdicts)];

    if (uniq.length === 1) {
      const v = uniq[0];
      if (v === LABEL_AI_SIGNAL) {
        return {
          tone: "alert",
          title: LABEL_AI_SIGNAL,
          explain: "Vùng ảnh này có dấu hiệu giống ảnh tạo bằng AI. Hãy bình tĩnh xác minh lại qua người thân trước khi tin tưởng.",
        };
      }
      if (v === LABEL_UNCERTAIN) {
        return {
          tone: "uncertain",
          title: LABEL_UNCERTAIN,
          explain: "Vùng ảnh chưa đủ rõ để kết luận (ảnh chụp màn hình thường bị nén). Không nên vội tin chỉ dựa vào kết quả này.",
        };
      }
      return {
        tone: "neutral",
        title: LABEL_NO_AI_SIGNAL,
        explain: "Máy chưa thấy dấu hiệu ảnh AI trên vùng cắt này — nhưng vẫn cần cảnh giác vì ảnh AI mới hoặc ảnh chụp màn hình có thể bị bỏ sót.",
      };
    }

    return {
      tone: "uncertain",
      title: LABEL_UNCERTAIN,
      explain: "Các bộ kiểm tra chưa cho cùng một nhận định trên vùng ảnh này. Hãy thận trọng xác minh thêm qua kênh tin cậy.",
    };
  }

  const SHIELD_SVG = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"><path d="M12 2.5L4.5 5.8V11.6C4.5 16.4 7.7 20.6 12 21.8C16.3 20.6 19.5 16.4 19.5 11.6V5.8L12 2.5Z"/><path d="M9.2 12.2L11.1 14.1L15.2 9.9" stroke-linecap="round"/></svg>`;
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

        <div class="btn-row">
          <button class="btn btn-primary" id="sc-send-btn" type="button">Kiểm tra vùng ảnh này</button>
        </div>
        <div class="btn-row">
          <button class="btn btn-secondary" id="sc-reselect-btn" type="button">Khoanh lại</button>
          <button class="btn btn-secondary" id="sc-cancel-btn" type="button">Hủy</button>
        </div>
        <div id="sc-result-slot"></div>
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
        const vm = buildSimpleVerdict(models);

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

        resultSlot.innerHTML = `
          <div class="verdict-card tone-${vm.tone}">
            <div class="verdict-eyebrow">KẾT QUẢ KIỂM TRA</div>
            <div class="verdict-title">${escapeHtml(vm.title)}</div>

            <div class="level-meter">
              <div class="m-step${vm.tone === "neutral" ? " active" : ""}" data-t="neutral">
                <span class="m-bar"></span>
                <span class="m-lbl">Chưa thấy AI</span>
              </div>
              <div class="m-step${vm.tone === "uncertain" ? " active" : ""}" data-t="uncertain">
                <span class="m-bar"></span>
                <span class="m-lbl">Chưa đủ cơ sở</span>
              </div>
              <div class="m-step${vm.tone === "alert" ? " active" : ""}" data-t="alert">
                <span class="m-bar"></span>
                <span class="m-lbl">Có dấu hiệu AI</span>
              </div>
            </div>

            <p class="verdict-explain">${escapeHtml(vm.explain)}</p>
            <div class="guardrail-mini">
              Chỉ để tham khảo — <strong>không khẳng định ảnh thật/an toàn</strong> và <strong>không tự kết luận lừa đảo</strong>. Ảnh chụp màn hình có thể làm giảm độ chính xác.
            </div>
          </div>

          <details class="tech-details">
            <summary>Chi tiết kỹ thuật (Dành cho chuyên môn)</summary>
            <div class="tech-body">
              <div class="tech-note">Con số đầu ra là <strong>Điểm nghi ngờ</strong>, không phải xác suất (%).</div>
              <div class="model-grid">
                ${modelCardHtml(models.CLIP_LP, "CLIP_LP (Thử nghiệm đa nguồn)", true)}
                ${modelCardHtml(models.UFD, "UFD (Mô hình nền)")}
                ${modelCardHtml(models.NPR, "NPR (Mô hình nền)")}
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
