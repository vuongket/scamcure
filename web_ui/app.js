/* ScamCure Static Web UI — Connects to /api/ext/health and /api/ext/analyze (Zero Disk Persistence) */
(() => {
  "use strict";

  const LABEL_AI_SIGNAL = "Có dấu hiệu ảnh AI";
  const LABEL_UNCERTAIN = "Chưa đủ cơ sở kết luận";
  const LABEL_NO_AI_SIGNAL = "Chưa phát hiện dấu hiệu AI theo mô hình này";

  const MAX_PAYLOAD_BYTES = 3.8 * 1024 * 1024; // Safety margin under server's 4 MB cap
  const MAX_SIDE_PX = 1920;
  const MAX_HISTORY_ITEMS = 6;
  const STORAGE_API_KEY = "scamcure_web_api_base";
  const STORAGE_FONT_KEY = "scamcure_web_large_text";

  const MODEL_META = {
    UFD: { title: "UFD (CLIP:ViT-L/14)", role: "Mô hình nền (GenImage)", experimental: false },
    NPR: { title: "NPR (Pixel 2×2)", role: "Mô hình nền (GenImage)", experimental: false },
    CLIP_LP: { title: "CLIP_LP", role: "Thử nghiệm đa nguồn", experimental: true },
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
    btnTestJpeg50: document.getElementById("btn-test-jpeg50"),
    btnRestoreOriginal: document.getElementById("btn-restore-original"),

    previewImg: document.getElementById("preview-img"),
    previewFilename: document.getElementById("preview-filename"),
    previewDimensions: document.getElementById("preview-dimensions"),
    previewVariantBadge: document.getElementById("preview-variant-badge"),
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
    verdictModelPills: document.getElementById("verdict-model-pills"),
    verdictPlainExplanation: document.getElementById("verdict-plain-explanation"),
    btnSpeakResult: document.getElementById("btn-speak-result"),
    speakBtnLabel: document.getElementById("speak-btn-label"),
    btnCopySummary: document.getElementById("btn-copy-summary"),
    actionFeedback: document.getElementById("action-feedback"),

    guidanceList: document.getElementById("guidance-list"),
    techSummaryLabel: document.getElementById("tech-summary-label"),
    modelsGrid: document.getElementById("models-grid"),
    latencyBar: document.getElementById("latency-bar"),

    historySection: document.getElementById("history-section"),
    historyList: document.getElementById("history-list"),
    btnClearHistory: document.getElementById("btn-clear-history"),

    tabBtnChecker: document.getElementById("tab-btn-checker"),
    tabBtnRecovery: document.getElementById("tab-btn-recovery"),
    tabPanelChecker: document.getElementById("tab-panel-checker"),
    tabPanelRecovery: document.getElementById("tab-panel-recovery"),
    btnJumpRecovery: document.getElementById("btn-jump-recovery"),
  };

  let originalImagePayload = null;
  let currentImagePayload = null;
  let lastResultSummaryText = "";
  let lastSpeechText = "";
  let isAnalyzing = false;
  let isSpeaking = false;

  // RAM-only session history (never written to localStorage/cookies)
  let sessionHistory = [];
  let activeHistoryId = null;
  let activeGuideBtn = null;

  // --- Speech Synthesis (Vietnamese TTS for Older Adults) ---
  function stopSpeaking() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    isSpeaking = false;
    els.btnSpeakResult.setAttribute("aria-pressed", "false");
    els.speakBtnLabel.textContent = "Nghe đọc kết quả";
    if (activeGuideBtn) {
      activeGuideBtn.textContent = "🔊 Nghe đọc 4 bước này";
      activeGuideBtn = null;
    }
  }

  function speakArbitraryText(text, guideBtn) {
    if (!("speechSynthesis" in window)) {
      alert("Trình duyệt hiện tại chưa hỗ trợ tính năng đọc giọng nói.");
      return;
    }
    if (isSpeaking && activeGuideBtn === guideBtn) {
      stopSpeaking();
      return;
    }
    stopSpeaking();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "vi-VN";
    utter.rate = 0.94;
    const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
    const viVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("vi"));
    if (viVoice) utter.voice = viVoice;

    utter.onstart = () => {
      isSpeaking = true;
      activeGuideBtn = guideBtn;
      guideBtn.textContent = "⏹ Dừng đọc";
    };
    utter.onend = () => stopSpeaking();
    utter.onerror = () => stopSpeaking();
    window.speechSynthesis.speak(utter);
  }

  function switchMainTab(tabName) {
    stopSpeaking();
    const isChecker = tabName === "checker";
    els.tabBtnChecker.classList.toggle("active", isChecker);
    els.tabBtnChecker.setAttribute("aria-selected", String(isChecker));
    els.tabPanelChecker.classList.toggle("hidden", !isChecker);

    els.tabBtnRecovery.classList.toggle("active", !isChecker);
    els.tabBtnRecovery.setAttribute("aria-selected", String(!isChecker));
    els.tabPanelRecovery.classList.toggle("hidden", isChecker);
  }

  function speakCurrentResult() {
    if (!("speechSynthesis" in window)) {
      els.actionFeedback.textContent = "Trình duyệt hiện tại chưa hỗ trợ tính năng đọc giọng nói.";
      return;
    }
    if (isSpeaking) {
      stopSpeaking();
      return;
    }
    if (!lastSpeechText) return;

    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(lastSpeechText);
    utter.lang = "vi-VN";
    utter.rate = 0.94; // Slightly slower, calm cadence for older adults

    const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
    const viVoice = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("vi"));
    if (viVoice) {
      utter.voice = viVoice;
    }

    utter.onstart = () => {
      isSpeaking = true;
      els.btnSpeakResult.setAttribute("aria-pressed", "true");
      els.speakBtnLabel.textContent = "Dừng đọc";
      els.actionFeedback.textContent = "";
    };
    utter.onend = () => stopSpeaking();
    utter.onerror = () => {
      stopSpeaking();
      els.actionFeedback.textContent = "Không phát được giọng đọc trên trình duyệt này.";
    };

    window.speechSynthesis.speak(utter);
  }

  // --- API Base URL Handling ---
  function normalizeBaseUrl(raw) {
    const trimmed = String(raw || "").trim().replace(/\/+$/, "");
    if (!trimmed) return "";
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
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (!data || !data.ok) throw new Error("Phản hồi không hợp lệ từ máy chủ.");

      const modelKeys = Object.keys(data.active_models || {});
      const label = modelKeys.length ? `Sẵn sàng (${modelKeys.join(" + ")})` : "Máy chủ sẵn sàng";
      setStatusPill("online", label);

      const details = modelKeys
        .map((k) => `${k} [${data.active_models[k].device}]`)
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

  // --- Image Preparation & Client-side JPEG 50% Simulation ---
  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onerror = () => reject(new Error("Tệp này không phải định dạng ảnh hợp lệ."));
      img.onload = () => resolve(img);
      img.src = src;
    });
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(new Error("Không đọc được tệp ảnh đã chọn."));
      reader.onload = () => resolve(reader.result);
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

    const rawDataUrl = await readFileAsDataUrl(file);
    const img = await loadImageElement(rawDataUrl);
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
      variant: "original",
    };
  }

  async function createJpeg50Variant(basePayload) {
    const img = await loadImageElement(basePayload.dataUrl);
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0);

    const compressedUrl = canvas.toDataURL("image/jpeg", 0.5);
    const approxBytes = estimateBase64Bytes(compressedUrl);
    const baseName = basePayload.filename.replace(/\.[^.]+$/, "");

    return {
      dataUrl: compressedUrl,
      filename: `${baseName}_jpeg50.jpg`,
      origW: img.naturalWidth,
      origH: img.naturalHeight,
      sentW: img.naturalWidth,
      sentH: img.naturalHeight,
      approxBytes,
      wasResized: false,
      variant: "jpeg_50",
    };
  }

  // --- Tone & Plain-Language Mapping (Dynamic for 2 or 3 models) ---
  function verdictToTone(verdict) {
    if (verdict === LABEL_AI_SIGNAL) return "alert";
    if (verdict === LABEL_UNCERTAIN) return "uncertain";
    return "neutral";
  }

  function shortVerdictLabel(verdict) {
    if (verdict === LABEL_AI_SIGNAL) return "Có dấu hiệu AI";
    if (verdict === LABEL_UNCERTAIN) return "Chưa đủ cơ sở";
    return "Chưa thấy dấu hiệu AI";
  }

  function formatKb(bytes) {
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }

  function computeMarkerPercent(score, low, high) {
    const s = Math.max(0, Math.min(1, Number(score) || 0));
    const lo = Math.max(0, Math.min(1, Number(low) || 0));
    const hi = Math.max(lo + 1e-6, Math.min(1, Number(high) || 1));

    if (s <= lo) return lo <= 0 ? 5 : Math.max(4, (s / lo) * 33);
    if (s >= hi) return hi >= 1 ? 95 : Math.min(96, 67 + ((s - hi) / (1 - hi)) * 33);
    return 33 + ((s - lo) / (hi - lo)) * 34;
  }

  function buildPrimaryViewModel(data) {
    const models = data.models || {};
    const keys = Object.keys(models);
    const verdicts = keys.map((k) => models[k].verdict);
    const uniqueVerdicts = [...new Set(verdicts)];
    const nModels = keys.length;

    if (uniqueVerdicts.length === 1) {
      const v = uniqueVerdicts[0];
      if (v === LABEL_AI_SIGNAL) {
        return {
          tone: "alert",
          icon: "!",
          title: LABEL_AI_SIGNAL,
          sub: data.consensus || "",
          explanation:
            `Cả ${nModels} mô hình đang kích hoạt đều ghi nhận tín hiệu nghi ngờ giống ảnh tạo bằng AI. ` +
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
          `Cả ${nModels} mô hình hiện tại đều chưa ghi nhận dấu hiệu ảnh AI trên bức ảnh này. ` +
          "Xin lưu ý: điều này KHÔNG có nghĩa là ảnh chắc chắn thật hoặc giao dịch an toàn — ảnh vẫn có thể do công cụ AI đời mới tạo ra hoặc đã chỉnh sửa.",
        guidance: [
          "Vẫn giữ cảnh giác nếu nội dung đi kèm yêu cầu chuyển tiền gấp, vay mượn bất thường hoặc hù dọa.",
          "Xác minh trực tiếp bằng số điện thoại quen thuộc trước khi thực hiện bất kỳ giao dịch nào.",
          "Khi còn phân vân, hãy bấm nút sao chép tóm tắt bên trên để gửi người thân cùng kiểm tra.",
        ],
      };
    }

    // Disagreement across 2 or 3 models
    const clipLpAi = models.CLIP_LP && models.CLIP_LP.verdict === LABEL_AI_SIGNAL;
    const baseNoSignal =
      (!models.UFD || models.UFD.verdict === LABEL_NO_AI_SIGNAL) &&
      (!models.NPR || models.NPR.verdict === LABEL_NO_AI_SIGNAL);

    const extraNote =
      clipLpAi && baseNoSignal
        ? " Mô hình thử nghiệm đa nguồn (CLIP_LP) ghi nhận dấu hiệu AI trong khi hai mô hình nền (UFD, NPR) chưa phát hiện — tình huống này thường gặp ở ảnh từ công cụ AI đời mới."
        : " Mỗi mô hình nhìn vào những đặc trưng khác nhau của bức ảnh (ngữ nghĩa tổng thể, điểm ảnh cục bộ hoặc dữ liệu đa nguồn), nên khi ảnh bị nén hoặc thuộc nguồn mới, kết quả có thể chưa đồng nhất.";

    return {
      tone: "uncertain",
      icon: "⇄",
      title: `Các mô hình (${nModels}) cho tín hiệu khác nhau — Cần kiểm chứng thêm`,
      sub: data.consensus || "",
      explanation:
        "Hệ thống ghi nhận tín hiệu chưa thống nhất giữa các mô hình." +
        extraNote +
        " Bạn hãy giữ tâm lý bình tĩnh và xác minh thêm qua kênh liên lạc tin cậy.",
      guidance: [
        "Coi đây là tín hiệu cần thận trọng: chưa vội tin bức ảnh là thật và cũng chưa kết luận ngay là lừa đảo.",
        "Không chuyển tiền hay cung cấp thông tin cá nhân khi chưa xác minh trực tiếp qua số điện thoại quen thuộc.",
        "Mở mục 'Xem chi tiết kỹ thuật' bên dưới nếu bạn muốn đối chiếu Điểm nghi ngờ của từng mô hình.",
      ],
    };
  }

  function showWorkspaceState(stateName) {
    els.stateLoading.classList.toggle("hidden", stateName !== "loading");
    els.stateError.classList.toggle("hidden", stateName !== "error");
    els.stateResult.classList.toggle("hidden", stateName !== "result");
  }

  function updatePreviewPanel(payload) {
    els.heroSection.classList.add("hero-compact");
    els.uploadSection.classList.add("hidden");
    els.workspaceSection.classList.remove("hidden");

    els.previewImg.src = payload.dataUrl;
    els.previewFilename.textContent = payload.filename;
    els.previewDimensions.textContent = `${payload.origW} × ${payload.origH} px · ${formatKb(
      payload.approxBytes
    )}`;

    const isJpeg50 = payload.variant === "jpeg_50";
    els.previewVariantBadge.classList.toggle("hidden", !isJpeg50);
    els.btnRestoreOriginal.classList.toggle("hidden", !isJpeg50 || !originalImagePayload);
    els.btnTestJpeg50.classList.toggle("hidden", isJpeg50);

    if (payload.wasResized) {
      els.previewResizeNote.textContent =
        `Ảnh gốc có dung lượng/kích thước lớn nên đã được thu gọn nhẹ về ${payload.sentW} × ${payload.sentH} px trước khi gửi (dưới mức trần 4 MB).`;
      els.previewResizeNote.classList.remove("hidden");
    } else if (isJpeg50) {
      els.previewResizeNote.textContent =
        "Đang kiểm tra phiên bản mô phỏng nén JPEG 50% (tương tự ảnh bị nén khi gửi qua ứng dụng nhắn tin/MXH).";
      els.previewResizeNote.classList.remove("hidden");
    } else {
      els.previewResizeNote.classList.add("hidden");
    }
  }

  // --- Session History (RAM only) ---
  function renderHistoryStrip() {
    if (!sessionHistory.length) {
      els.historySection.classList.add("hidden");
      return;
    }
    els.historySection.classList.remove("hidden");
    els.historyList.innerHTML = "";

    for (const item of sessionHistory) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `history-item${item.id === activeHistoryId ? " active" : ""}`;
      btn.innerHTML = `
        <img class="history-thumb" src="${item.payload.dataUrl}" alt="" />
        <div class="history-info">
          <span class="history-name" title="${item.payload.filename}">${item.payload.filename}</span>
          <span class="history-verdict">
            <span class="tone-dot tone-${item.tone}" aria-hidden="true"></span>
            ${item.shortLabel}
          </span>
        </div>
      `;
      btn.addEventListener("click", () => {
        stopSpeaking();
        activeHistoryId = item.id;
        currentImagePayload = item.payload;
        if (item.payload.variant === "original") {
          originalImagePayload = item.payload;
        }
        updatePreviewPanel(item.payload);
        renderResult(item.data, item.e2eMs, false);
        renderHistoryStrip();
      });
      els.historyList.appendChild(btn);
    }
  }

  function pushToHistory(payload, data, e2eMs, vm) {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    const shortLabel =
      vm.tone === "alert"
        ? "Có dấu hiệu AI"
        : vm.tone === "neutral"
        ? "Chưa thấy dấu hiệu AI"
        : "Cần xem thêm / Chưa rõ";

    sessionHistory.unshift({
      id,
      payload,
      data,
      e2eMs,
      tone: vm.tone,
      shortLabel,
    });
    if (sessionHistory.length > MAX_HISTORY_ITEMS) {
      sessionHistory = sessionHistory.slice(0, MAX_HISTORY_ITEMS);
    }
    activeHistoryId = id;
    renderHistoryStrip();
  }

  // --- Render Result ---
  function renderResult(data, e2eMs, saveToHistory = true) {
    stopSpeaking();
    const vm = buildPrimaryViewModel(data);
    const models = data.models || {};
    const modelKeys = Object.keys(models);

    els.verdictCard.classList.remove("tone-neutral", "tone-uncertain", "tone-alert");
    els.verdictCard.classList.add(`tone-${vm.tone}`);

    els.verdictIcon.classList.remove("tone-neutral", "tone-uncertain", "tone-alert");
    els.verdictIcon.classList.add(`tone-${vm.tone}`);
    els.verdictIcon.textContent = vm.icon;

    els.verdictTitle.textContent = vm.title;
    els.verdictConsensusSub.textContent = vm.sub;
    els.verdictPlainExplanation.textContent = vm.explanation;

    // Model quick pills right inside primary verdict card
    els.verdictModelPills.innerHTML = "";
    for (const key of modelKeys) {
      const m = models[key];
      const pill = document.createElement("span");
      pill.className = `summary-model-pill tone-${verdictToTone(m.verdict)}`;
      const tag = key === "CLIP_LP" ? "CLIP_LP (Thử nghiệm)" : key;
      pill.textContent = `${tag}: ${shortVerdictLabel(m.verdict)}`;
      els.verdictModelPills.appendChild(pill);
    }

    // Guidance bullets
    els.guidanceList.innerHTML = "";
    for (const item of vm.guidance) {
      const li = document.createElement("li");
      li.textContent = item;
      els.guidanceList.appendChild(li);
    }

    // Update technical summary heading dynamically
    els.techSummaryLabel.textContent = `Xem chi tiết kỹ thuật (${modelKeys.join(" / ")} · Ngưỡng khóa & Độ trễ)`;

    // Technical per-model cards
    els.modelsGrid.innerHTML = "";
    const summaryLines = [
      `[ScamCure — Tóm tắt kiểm tra ảnh]`,
      `Ảnh: ${currentImagePayload ? currentImagePayload.filename : "Không rõ"}`,
      `Kết luận sơ bộ: ${vm.title}`,
    ];

    for (const key of modelKeys) {
      const m = models[key];
      const meta = MODEL_META[key] || {
        title: key,
        role: m.is_experimental ? "Thử nghiệm" : "Mô hình nền",
        experimental: Boolean(m.is_experimental),
      };
      const tone = verdictToTone(m.verdict);
      const low = m.thresholds ? Number(m.thresholds.low) : 0.4;
      const high = m.thresholds ? Number(m.thresholds.high) : 0.6;
      const markerPct = computeMarkerPercent(m.score, low, high);

      summaryLines.push(
        `- ${meta.title}: ${m.verdict} (Điểm nghi ngờ: ${Number(m.score).toFixed(6)})`
      );

      const box = document.createElement("div");
      box.className = `model-box${meta.experimental ? " model-box-experimental" : ""}`;
      const trainingNoteHtml = m.training_note
        ? `<p class="model-training-note">${m.training_note}</p>`
        : "";

      box.innerHTML = `
        <div class="model-box-head">
          <div>
            <span class="model-name">${meta.title}</span>
            <span class="model-role-tag${meta.experimental ? " experimental" : ""}">${meta.role}</span>
          </div>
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
        ${trainingNoteHtml}
      `;
      els.modelsGrid.appendChild(box);
    }

    summaryLines.push(
      `Lưu ý: Kết quả chỉ mang tính tham khảo kỹ thuật; không xác nhận ảnh thật/giao dịch an toàn và không tự kết luận lừa đảo.`
    );
    lastResultSummaryText = summaryLines.join("\n");

    lastSpeechText = [
      `Kết quả kiểm tra sơ bộ từ ScamCure: ${vm.title}.`,
      vm.explanation,
      "Lưu ý quan trọng: Kết quả chưa phát hiện dấu hiệu AI không xác nhận đây là ảnh thật hay giao dịch an toàn, và kết quả có dấu hiệu ảnh AI không tự kết luận người gửi là lừa đảo.",
      "Gợi ý kiểm chứng bình tĩnh:",
      ...vm.guidance,
    ].join(" ");

    els.actionFeedback.textContent = "";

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
    if (saveToHistory && currentImagePayload) {
      pushToHistory(currentImagePayload, data, e2eMs, vm);
    }
  }

  // --- Core Analyze Flow ---
  async function analyzeCurrentImage() {
    if (!currentImagePayload || isAnalyzing) return;
    stopSpeaking();
    isAnalyzing = true;
    els.btnReanalyze.disabled = true;
    els.btnTestJpeg50.disabled = true;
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
            variant: currentImagePayload.variant,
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
      renderResult(data, e2eMs, true);
    } catch (err) {
      els.errorMessage.textContent =
        err.message ||
        "Không thể gửi ảnh tới máy chủ ScamCure. Hãy kiểm tra lại đường dẫn máy chủ hoặc kết nối mạng.";
      showWorkspaceState("error");
    } finally {
      isAnalyzing = false;
      els.btnReanalyze.disabled = false;
      els.btnTestJpeg50.disabled = false;
    }
  }

  async function handleIncomingFile(file) {
    try {
      switchMainTab("checker");
      const prepared = await prepareImageFile(file);
      originalImagePayload = prepared;
      currentImagePayload = prepared;
      updatePreviewPanel(prepared);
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

    // JPEG 50% Compression Simulation
    els.btnTestJpeg50.addEventListener("click", async () => {
      if (!originalImagePayload || isAnalyzing) return;
      try {
        const compressed = await createJpeg50Variant(originalImagePayload);
        currentImagePayload = compressed;
        updatePreviewPanel(compressed);
        await analyzeCurrentImage();
      } catch (err) {
        alert(err.message || "Không thể nén mô phỏng ảnh này.");
      }
    });

    els.btnRestoreOriginal.addEventListener("click", async () => {
      if (!originalImagePayload || isAnalyzing) return;
      currentImagePayload = originalImagePayload;
      updatePreviewPanel(originalImagePayload);
      await analyzeCurrentImage();
    });

    els.fileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) {
        handleIncomingFile(file);
        els.fileInput.value = "";
      }
    });

    // Drag & Drop anywhere on window
    window.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropZone.classList.add("drag-over");
    });
    window.addEventListener("dragleave", () => {
      els.dropZone.classList.remove("drag-over");
    });
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropZone.classList.remove("drag-over");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleIncomingFile(file);
    });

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

    // Speech & Copy Summary
    els.btnSpeakResult.addEventListener("click", () => speakCurrentResult());

    els.btnCopySummary.addEventListener("click", async () => {
      if (!lastResultSummaryText) return;
      try {
        await navigator.clipboard.writeText(lastResultSummaryText);
        els.actionFeedback.textContent = "Đã sao chép — bạn có thể dán vào Zalo/Tin nhắn để hỏi người thân.";
      } catch {
        els.actionFeedback.textContent = "Trình duyệt chưa cấp quyền sao chép tự động.";
      }
    });

    // Clear RAM session history
    els.btnClearHistory.addEventListener("click", () => {
      sessionHistory = [];
      activeHistoryId = null;
      renderHistoryStrip();
    });

    // Main Tabs (Checker vs Post-Scam Guide)
    els.tabBtnChecker.addEventListener("click", () => switchMainTab("checker"));
    els.tabBtnRecovery.addEventListener("click", () => switchMainTab("recovery"));
    if (els.btnJumpRecovery) {
      els.btnJumpRecovery.addEventListener("click", () => {
        switchMainTab("recovery");
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    }

    document.querySelectorAll(".btn-speak-guide").forEach((btn) => {
      btn.addEventListener("click", () => {
        const speech = btn.getAttribute("data-guide-speech");
        if (speech) speakArbitraryText(speech, btn);
      });
    });

    window.addEventListener("beforeunload", () => stopSpeaking());
  }

  // --- Boot ---
  bindEvents();
  checkApiHealth();
})();
