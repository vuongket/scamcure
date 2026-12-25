/* ScamCure Static Web UI — Connects to /api/ext/health and /api/ext/analyze (Zero Disk Persistence) */
(() => {
  "use strict";

  const LABEL_AI_SIGNAL = "Có dấu hiệu ảnh AI";
  const LABEL_UNCERTAIN = "Chưa đủ cơ sở kết luận";
  const LABEL_NO_AI_SIGNAL = "Chưa phát hiện dấu hiệu AI theo mô hình này";

  const MAX_PAYLOAD_BYTES = 3.8 * 1024 * 1024; // Safety margin under server's 4 MB cap
  const MAX_SIDE_PX = 1920;
  const STORAGE_API_KEY = "scamcure_web_api_base";
  const STORAGE_FONT_KEY = "scamcure_web_large_text";

  const MODEL_DESCRIPTIONS = {
    UFD: "UFD (CLIP:ViT-L/14)",
    NPR: "NPR (Pixel 2×2)",
    CLIP_LP: "CLIP_LP (Thử nghiệm)",
  };

  // DOM References
  const els = {
    btnApiStatus: document.getElementById("btn-api-status"),
    apiStatusText: document.getElementById("api-status-text"),
    apiPanel: document.getElementById("api-settings-panel"),
    btnCloseApiPanel: document.getElementById("btn-close-api-panel"),
    inputApiBase: document.getElementById("input-api-base"),
    btnSaveApi: document.getElementById("btn-save-api"),
    apiHealthDetail: document.getElementById("api-health-detail"),
    btnFontToggle: document.getElementById("btn-font-toggle"),
    linkGradioBackup: document.getElementById("link-gradio-backup"),

    heroSection: document.getElementById("hero-section"),
    uploadSection: document.getElementById("upload-section"),
    workspaceSection: document.getElementById("workspace-section"),

    dropZone: document.getElementById("drop-zone"),
    fileInput: document.getElementById("file-input"),
    btnPickFile: document.getElementById("btn-pick-file"),
    btnChangeImage: document.getElementById("btn-change-image"),
    btnReanalyze: document.getElementById("btn-reanalyze"),

    previewImg: document.getElementById("preview-img"),
    previewFilename: document.getElementById("preview-filename"),
    previewDimensions: document.getElementById("preview-dimensions"),
    previewResizeNote: document.getElementById("preview-resize-note"),

    stateLoading: document.getElementById("state-loading"),
    stateError: document.getElementById("state-error"),
    stateResult: document.getElementById("state-result"),
    errorMessage: document.getElementById("error-message"),
    btnRetryAnalyze: document.getElementById("btn-retry-analyze"),
    btnOpenSettingsFromError: document.getElementById("btn-open-settings-from-error"),

    verdictCard: document.getElementById("verdict-card"),
    verdictIcon: document.getElementById("verdict-icon"),
    verdictTitle: document.getElementById("verdict-title"),
    verdictConsensusSub: document.getElementById("verdict-consensus-sub"),
    verdictPlainExplanation: document.getElementById("verdict-plain-explanation"),
    btnCopySummary: document.getElementById("btn-copy-summary"),
    copyFeedback: document.getElementById("copy-feedback"),

    guidanceList: document.getElementById("guidance-list"),
    modelsGrid: document.getElementById("models-grid"),
    latencyBar: document.getElementById("latency-bar"),
  };

  let currentImagePayload = null; // { dataUrl, filename, origW, origH, sentW, sentH, approxBytes, wasResized }
  let lastResultSummaryText = "";
  let isAnalyzing = false;

  // --- API Base URL Handling ---
  function normalizeBaseUrl(raw) {
    const trimmed = String(raw || "").trim().replace(/\/+$/, "");
    if (!trimmed) return "";
    // Strip accidental /ui or /api/ext/... suffix
    return trimmed
      .replace(/\/api\/ext\/(health|analyze)$/i, "")
      .replace(/\/ui(\/index\.html)?$/i, "");
  }

  function getApiBaseUrl() {
    const saved = normalizeBaseUrl(localStorage.getItem(STORAGE_API_KEY));
    if (saved) return saved;
    if (window.location.protocol === "http:" || window.location.protocol === "https:") {
      return window.location.origin.replace(/\/+$/, "");
    }
    return "http://127.0.0.1:7860";
  }

  function updateGradioLink() {
    const base = getApiBaseUrl();
    if (els.linkGradioBackup) {
      els.linkGradioBackup.href = base ? `${base}/` : "/";
    }
  }

  function setStatusPill(state, text) {
    els.btnApiStatus.classList.remove("status-checking", "status-online", "status-offline");
    els.btnApiStatus.classList.add(`status-${state}`);
    els.apiStatusText.textContent = text;
  }

  async function checkApiHealth() {
    const base = getApiBaseUrl();
    setStatusPill("checking", "Đang kiểm tra máy chủ...");
    els.apiHealthDetail.textContent = `Đang gọi ${base}/api/ext/health ...`;
    updateGradioLink();

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 7000);
    try {
      const resp = await fetch(`${base}/api/ext/health`, {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: controller.signal,
      });
      clearTimeout(timer);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const data = await resp.json();
      if (!data || !data.ok) {
        throw new Error("Phản hồi không hợp lệ từ máy chủ.");
      }
      const modelKeys = Object.keys(data.active_models || {});
      const label = modelKeys.length ? `Sẵn sàng (${modelKeys.join(" + ")})` : "Máy chủ sẵn sàng";
      setStatusPill("online", label);

      const details = modelKeys
        .map((k) => {
          const info = data.active_models[k];
          return `${k} [${info.device}]`;
        })
        .join(" · ");
      els.apiHealthDetail.textContent = `Đã kết nối: ${base} | Mô hình: ${details} | Lưu ảnh: Không.`;
      return true;
    } catch (err) {
      clearTimeout(timer);
      setStatusPill("offline", "Chưa kết nối máy chủ");
      els.apiHealthDetail.textContent =
        `Không kết nối được tới ${base}/api/ext/health (${err.name === "AbortError" ? "hết thời gian chờ" : err.message}). ` +
        "Hãy bật Colab/server ScamCure và dán đúng link ở ô trên.";
      return false;
    }
  }

  // --- Accessibility: Large Font Toggle ---
  function applyLargeText(enabled) {
    document.documentElement.classList.toggle("large-text", enabled);
    els.btnFontToggle.setAttribute("aria-pressed", String(enabled));
    localStorage.setItem(STORAGE_FONT_KEY, enabled ? "1" : "0");
  }

  // --- Image Preparation (Client-side resize only when needed to stay under 4 MB) ---
  function readFileAsImage(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(new Error("Không đọc được tệp ảnh đã chọn."));
      reader.onload = () => {
        const img = new Image();
        img.onerror = () => reject(new Error("Tệp này không phải định dạng ảnh hợp lệ."));
        img.onload = () => resolve({ img, rawDataUrl: reader.result });
        img.src = reader.result;
      };
      reader.readAsDataURL(file);
    });
  }

  function estimateBase64Bytes(dataUrl) {
    const idx = dataUrl.indexOf(",");
    const b64 = idx >= 0 ? dataUrl.slice(idx + 1) : dataUrl;
    return Math.floor((b64.length * 3) / 4);
  }

  async function prepareImageFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      throw new Error("Vui lòng chọn một tệp hình ảnh (JPG, PNG hoặc WEBP).");
    }

    const { img, rawDataUrl } = await readFileAsImage(file);
    const origW = img.naturalWidth;
    const origH = img.naturalHeight;
    let sentW = origW;
    let sentH = origH;
    let dataUrl = rawDataUrl;
    let approxBytes = estimateBase64Bytes(dataUrl);
    let wasResized = false;

    if (approxBytes > MAX_PAYLOAD_BYTES || Math.max(origW, origH) > MAX_SIDE_PX) {
      const scale = Math.min(1, MAX_SIDE_PX / Math.max(origW, origH));
      sentW = Math.max(16, Math.round(origW * scale));
      sentH = Math.max(16, Math.round(origH * scale));
      const canvas = document.createElement("canvas");
      canvas.width = sentW;
      canvas.height = sentH;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, sentW, sentH);

      // Encode as high-quality JPEG to keep under 4 MB API cap
      let quality = 0.92;
      dataUrl = canvas.toDataURL("image/jpeg", quality);
      approxBytes = estimateBase64Bytes(dataUrl);
      while (approxBytes > MAX_PAYLOAD_BYTES && quality > 0.65) {
        quality -= 0.08;
        dataUrl = canvas.toDataURL("image/jpeg", quality);
        approxBytes = estimateBase64Bytes(dataUrl);
      }
      wasResized = true;
    }

    return {
      dataUrl,
      filename: file.name || "anh-dan-tu-bo-nho-tam.png",
      origW,
      origH,
      sentW,
      sentH,
      approxBytes,
      wasResized,
    };
  }

  // --- Tone & Plain-Language Mapping ---
  function verdictToTone(verdict) {
    if (verdict === LABEL_AI_SIGNAL) return "alert";
    if (verdict === LABEL_UNCERTAIN) return "uncertain";
    return "neutral";
  }

  function formatKb(bytes) {
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }

  function computeMarkerPercent(score, low, high) {
    // Map score onto a calm 3-zone bar: [0..low] -> 0..33%, [low..high] -> 33..67%, [high..1] -> 67..100%
    const s = Math.max(0, Math.min(1, Number(score) || 0));
    const lo = Math.max(0, Math.min(1, Number(low) || 0));
    const hi = Math.max(lo + 1e-6, Math.min(1, Number(high) || 1));

    if (s <= lo) {
      return lo <= 0 ? 5 : Math.max(4, (s / lo) * 33);
    }
    if (s >= hi) {
      return hi >= 1 ? 95 : Math.min(96, 67 + ((s - hi) / (1 - hi)) * 33);
    }
    return 33 + ((s - lo) / (hi - lo)) * 34;
  }

  function buildPrimaryViewModel(data) {
    const models = data.models || {};
    const keys = Object.keys(models);
    const verdicts = keys.map((k) => models[k].verdict);
    const uniqueVerdicts = [...new Set(verdicts)];

    // Case 1: All active models agree
    if (uniqueVerdicts.length === 1) {
      const v = uniqueVerdicts[0];
      if (v === LABEL_AI_SIGNAL) {
        return {
          tone: "alert",
          icon: "!",
          title: LABEL_AI_SIGNAL,
          sub: data.consensus || "",
          explanation:
            "Các mô hình đang kích hoạt đều ghi nhận tín hiệu nghi ngờ giống ảnh tạo bằng AI. " +
            "Tuy nhiên, đây chỉ là tín hiệu kỹ thuật sơ bộ — bạn hãy bình tĩnh kiểm chứng thêm trước khi đưa ra quyết định.",
          guidance: [
            "Khoan chuyển tiền, không chia sẻ mã OTP, mật khẩu hay ảnh giấy tờ tùy thân.",
            "Nếu ảnh liên quan tới người quen hoặc cơ quan, hãy gọi lại bằng số điện thoại cũ bạn đã lưu (không gọi theo số mới trong tin nhắn).",
            "Gửi bức ảnh cùng kết quả này cho con cháu hoặc người thân tin cậy để cùng xem xét.",
          ],
        };
      }
      if (v === LABEL_UNCERTAIN) {
        return {
          tone: "uncertain",
          icon: "?",
          title: LABEL_UNCERTAIN,
          sub: data.consensus || "",
          explanation:
            "Tín hiệu của bức ảnh nằm trong vùng trung gian (chưa đủ rõ để xếp vào nhóm có dấu hiệu AI hay chưa phát hiện). " +
            "Điều này thường xảy ra khi ảnh bị nén nhiều lần hoặc gửi qua mạng xã hội.",
          guidance: [
            "Không vội tin tưởng hay bác bỏ hoàn toàn chỉ dựa vào kết quả này.",
            "Nếu có thể, hãy xin tệp ảnh gốc (chưa chụp lại màn hình) và kiểm tra lại nguồn gốc người gửi.",
            "Hỏi thêm người thân và xác minh trực tiếp qua cuộc gọi video hoặc gặp mặt nếu liên quan tới tiền bạc.",
          ],
        };
      }
      return {
        tone: "neutral",
        icon: "i",
        title: LABEL_NO_AI_SIGNAL,
        sub: data.consensus || "",
        explanation:
          "Mô hình hiện tại chưa ghi nhận dấu hiệu ảnh AI trên bức ảnh này. " +
          "Xin lưu ý: điều này KHÔNG có nghĩa là ảnh chắc chắn thật hoặc giao dịch an toàn — ảnh vẫn có thể do công cụ AI đời mới tạo ra hoặc đã chỉnh sửa.",
        guidance: [
          "Vẫn giữ cảnh giác nếu nội dung đi kèm yêu cầu chuyển tiền gấp, vay mượn bất thường hoặc hù dọa.",
          "Xác minh trực tiếp bằng số điện thoại quen thuộc trước khi thực hiện bất kỳ giao dịch nào.",
          "Khi còn phân vân, hãy bấm nút bên trên để sao chép tóm tắt gửi người thân cùng kiểm tra.",
        ],
      };
    }

    // Case 2: Models disagree — present calmly and transparently
    const hasAiSignal = verdicts.includes(LABEL_AI_SIGNAL);
    return {
      tone: hasAiSignal ? "uncertain" : "uncertain",
      icon: "⇄",
      title: "Hai mô hình cho tín hiệu khác nhau — Cần kiểm chứng thêm",
      sub: data.consensus || "",
      explanation:
        "Các mô hình nhìn vào những đặc trưng khác nhau của bức ảnh (ngữ nghĩa tổng thể và chi tiết điểm ảnh), " +
        "nên khi ảnh bị nén hoặc đến từ nguồn mới, kết quả có thể chưa đồng nhất. Hãy xem chi tiết từng mô hình bên dưới và xác minh thêm.",
      guidance: [
        "Coi đây là tín hiệu cần thận trọng: chưa vội tin bức ảnh là thật và cũng chưa kết luận ngay là lừa đảo.",
        "Không chuyển tiền hay cung cấp thông tin cá nhân khi chưa xác minh trực tiếp qua kênh liên lạc quen thuộc.",
        "Mở mục 'Xem chi tiết kỹ thuật' bên dưới nếu bạn cần đối chiếu điểm nghi ngờ của từng mô hình.",
      ],
    };
  }

  function showWorkspaceState(stateName) {
    els.stateLoading.classList.toggle("hidden", stateName !== "loading");
    els.stateError.classList.toggle("hidden", stateName !== "error");
    els.stateResult.classList.toggle("hidden", stateName !== "result");
  }

  function renderResult(data, e2eMs) {
    const vm = buildPrimaryViewModel(data);

    els.verdictCard.classList.remove("tone-neutral", "tone-uncertain", "tone-alert");
    els.verdictCard.classList.add(`tone-${vm.tone}`);

    els.verdictIcon.classList.remove("tone-neutral", "tone-uncertain", "tone-alert");
    els.verdictIcon.classList.add(`tone-${vm.tone}`);
    els.verdictIcon.textContent = vm.icon;

    els.verdictTitle.textContent = vm.title;
    els.verdictConsensusSub.textContent = vm.sub;
    els.verdictPlainExplanation.textContent = vm.explanation;

    // Guidance bullets
    els.guidanceList.innerHTML = "";
    for (const item of vm.guidance) {
      const li = document.createElement("li");
      li.textContent = item;
      els.guidanceList.appendChild(li);
    }

    // Technical per-model breakdown
    els.modelsGrid.innerHTML = "";
    const models = data.models || {};
    const summaryLines = [
      `[ScamCure — Tóm tắt kiểm tra ảnh]`,
      `Kết luận sơ bộ: ${vm.title}`,
    ];

    for (const key of Object.keys(models)) {
      const m = models[key];
      const tone = verdictToTone(m.verdict);
      const low = m.thresholds ? Number(m.thresholds.low) : 0.4;
      const high = m.thresholds ? Number(m.thresholds.high) : 0.6;
      const markerPct = computeMarkerPercent(m.score, low, high);

      summaryLines.push(
        `- ${MODEL_DESCRIPTIONS[key] || key}: ${m.verdict} (Điểm nghi ngờ: ${Number(m.score).toFixed(6)})`
      );

      const box = document.createElement("div");
      box.className = "model-box";
      box.innerHTML = `
        <div class="model-box-head">
          <span class="model-name">${MODEL_DESCRIPTIONS[key] || key}</span>
          <span class="device-tag">${m.device || "cpu"}</span>
        </div>
        <div class="model-verdict-badge tone-${tone}">${m.verdict}</div>
        <div class="score-row">
          <span>Điểm nghi ngờ</span>
          <span class="score-val">${Number(m.score).toFixed(6)}</span>
        </div>
        <div class="threshold-track" aria-hidden="true">
          <span class="threshold-marker" style="left: ${markerPct.toFixed(1)}%"></span>
        </div>
        <div class="threshold-meta">
          Ngưỡng khóa [low, high]: [${low.toFixed(6)}, ${high.toFixed(6)}]<br />
          Thời gian mô hình: ${Number(m.model_latency_ms || 0).toFixed(1)} ms
        </div>
      `;
      els.modelsGrid.appendChild(box);
    }

    summaryLines.push(
      `Lưu ý: Kết quả chỉ mang tính tham khảo kỹ thuật; không xác nhận ảnh thật/giao dịch an toàn và không tự kết luận lừa đảo.`
    );
    lastResultSummaryText = summaryLines.join("\n");
    els.copyFeedback.textContent = "";

    // Latency & Privacy Bar
    const serverMs = Number(data.server_total_ms || 0).toFixed(1);
    const imgW = data.image_size ? data.image_size.width : "—";
    const imgH = data.image_size ? data.image_size.height : "—";
    els.latencyBar.innerHTML = `
      <span><strong>Độ trễ toàn trình (E2E):</strong> ${Math.round(e2eMs)} ms</span>
      <span><strong>Server xử lý:</strong> ${serverMs} ms</span>
      <span><strong>Kích thước gửi:</strong> ${imgW} × ${imgH} px</span>
      <span><strong>Lưu ảnh trên máy chủ:</strong> ${data.stores_uploaded_images ? "Có" : "Không (chỉ RAM)"}</span>
    `;

    showWorkspaceState("result");
  }

  // --- Core Analyze Flow ---
  async function analyzeCurrentImage() {
    if (!currentImagePayload || isAnalyzing) return;
    isAnalyzing = true;
    els.btnReanalyze.disabled = true;
    showWorkspaceState("loading");

    const base = getApiBaseUrl();
    const t0 = performance.now();
    try {
      const resp = await fetch(`${base}/api/ext/analyze`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify({
          image_base64: currentImagePayload.dataUrl,
          crop_meta: {
            source: "scamcure-web-ui",
            was_resized_client: currentImagePayload.wasResized,
            original_width: currentImagePayload.origW,
            original_height: currentImagePayload.origH,
          },
        }),
      });

      const e2eMs = performance.now() - t0;
      const data = await resp.json().catch(() => null);

      if (!resp.ok || !data || !data.ok) {
        const msg =
          (data && data.error) ||
          `Máy chủ trả về lỗi HTTP ${resp.status}. Hãy kiểm tra lại kết nối Colab/Server.`;
        throw new Error(msg);
      }

      setStatusPill("online", `Sẵn sàng (${Object.keys(data.models || {}).join(" + ")})`);
      renderResult(data, e2eMs);
    } catch (err) {
      els.errorMessage.textContent =
        err.message ||
        "Không thể gửi ảnh tới máy chủ ScamCure. Hãy kiểm tra lại đường dẫn máy chủ hoặc kết nối mạng.";
      showWorkspaceState("error");
    } finally {
      isAnalyzing = false;
      els.btnReanalyze.disabled = false;
    }
  }

  async function handleIncomingFile(file) {
    try {
      const prepared = await prepareImageFile(file);
      currentImagePayload = prepared;

      // Transition from Empty State -> Split Workspace
      els.heroSection.classList.add("hero-compact");
      els.uploadSection.classList.add("hidden");
      els.workspaceSection.classList.remove("hidden");

      els.previewImg.src = prepared.dataUrl;
      els.previewFilename.textContent = prepared.filename;
      els.previewDimensions.textContent = `${prepared.origW} × ${prepared.origH} px · ${formatKb(
        prepared.approxBytes
      )}`;

      if (prepared.wasResized) {
        els.previewResizeNote.textContent =
          `Ảnh gốc có dung lượng/kích thước lớn nên đã được thu gọn nhẹ về ${prepared.sentW} × ${prepared.sentH} px trước khi gửi (dưới mức trần 4 MB).`;
        els.previewResizeNote.classList.remove("hidden");
      } else {
        els.previewResizeNote.classList.add("hidden");
      }

      await analyzeCurrentImage();
    } catch (err) {
      alert(err.message || "Không thể mở tệp ảnh này.");
    }
  }

  // --- Event Listeners ---
  function bindEvents() {
    // Font size toggle
    applyLargeText(localStorage.getItem(STORAGE_FONT_KEY) === "1");
    els.btnFontToggle.addEventListener("click", () => {
      const next = !document.documentElement.classList.contains("large-text");
      applyLargeText(next);
    });

    // API settings drawer
    const toggleApiPanel = (forceOpen) => {
      const isHidden = els.apiPanel.classList.contains("hidden");
      const shouldOpen = typeof forceOpen === "boolean" ? forceOpen : isHidden;
      els.apiPanel.classList.toggle("hidden", !shouldOpen);
      els.btnApiStatus.setAttribute("aria-expanded", String(shouldOpen));
      if (shouldOpen) {
        els.inputApiBase.value = normalizeBaseUrl(localStorage.getItem(STORAGE_API_KEY));
        els.inputApiBase.focus();
      }
    };

    els.btnApiStatus.addEventListener("click", () => toggleApiPanel());
    els.btnCloseApiPanel.addEventListener("click", () => toggleApiPanel(false));
    els.btnOpenSettingsFromError.addEventListener("click", () => toggleApiPanel(true));

    els.btnSaveApi.addEventListener("click", async () => {
      const cleaned = normalizeBaseUrl(els.inputApiBase.value);
      if (cleaned) {
        localStorage.setItem(STORAGE_API_KEY, cleaned);
      } else {
        localStorage.removeItem(STORAGE_API_KEY);
      }
      await checkApiHealth();
    });

    // File picker triggers
    els.btnPickFile.addEventListener("click", (e) => {
      e.stopPropagation();
      els.fileInput.click();
    });

    els.dropZone.addEventListener("click", () => els.fileInput.click());
    els.dropZone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.fileInput.click();
      }
    });

    els.btnChangeImage.addEventListener("click", () => els.fileInput.click());
    els.btnReanalyze.addEventListener("click", () => analyzeCurrentImage());
    els.btnRetryAnalyze.addEventListener("click", () => analyzeCurrentImage());

    els.fileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) {
        handleIncomingFile(file);
        els.fileInput.value = "";
      }
    });

    // Drag & Drop anywhere on window
    const onDragOver = (e) => {
      e.preventDefault();
      els.dropZone.classList.add("drag-over");
    };
    const onDragLeave = () => {
      els.dropZone.classList.remove("drag-over");
    };
    const onDrop = (e) => {
      e.preventDefault();
      els.dropZone.classList.remove("drag-over");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleIncomingFile(file);
    };

    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);

    // Clipboard Paste (Ctrl+V) anywhere
    window.addEventListener("paste", (e) => {
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            handleIncomingFile(file);
            return;
          }
        }
      }
    });

    // Copy summary for asking family
    els.btnCopySummary.addEventListener("click", async () => {
      if (!lastResultSummaryText) return;
      try {
        await navigator.clipboard.writeText(lastResultSummaryText);
        els.copyFeedback.textContent = "Đã sao chép — bạn có thể dán vào Zalo/Tin nhắn để hỏi người thân.";
      } catch {
        els.copyFeedback.textContent = "Trình duyệt chưa cấp quyền sao chép tự động.";
      }
    });
  }

  // --- Boot ---
  bindEvents();
  checkApiHealth();
})();
