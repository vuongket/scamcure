/* ScamCure Minimalist Web UI — Fluid Sliding Transitions & Clean Progressive Disclosure */
(() => {
  "use strict";

  const LABEL_AI_SIGNAL = "Có dấu hiệu ảnh AI";
  const LABEL_UNCERTAIN = "Chưa đủ cơ sở kết luận";
  const LABEL_NO_AI_SIGNAL = "Chưa phát hiện dấu hiệu AI theo mô hình này";

  const MAX_PAYLOAD_BYTES = 3.8 * 1024 * 1024;
  const MAX_SIDE_PX = 1920;
  const MAX_HISTORY_ITEMS = 6;
  const STORAGE_API_KEY = "scamcure_web_api_base";
  const STORAGE_FONT_KEY = "scamcure_web_large_text";

  const MODEL_META = {
    UFD: { title: "UFD (CLIP:ViT-L/14)", role: "Mô hình nền", experimental: false },
    NPR: { title: "NPR (Pixel 2×2)", role: "Mô hình nền", experimental: false },
    CLIP_LP: { title: "CLIP_LP", role: "Thử nghiệm đa nguồn", experimental: true },
  };

  const els = {
    modeTabsNav: document.querySelector(".mode-tabs"),
    btnApiStatus: document.getElementById("btn-api-status"),
    apiStatusText: document.getElementById("api-status-text"),
    apiPanel: document.getElementById("api-settings-panel"),
    btnCloseApiPanel: document.getElementById("btn-close-api-panel"),
    inputApiBase: document.getElementById("input-api-base"),
    btnSaveApi: document.getElementById("btn-save-api"),
    apiHealthDetail: document.getElementById("api-health-detail"),
    btnFontToggle: document.getElementById("btn-font-toggle"),
    linkGradioBackup: document.getElementById("link-gradio-backup"),

    tabBtnChecker: document.getElementById("tab-btn-checker"),
    tabBtnRecovery: document.getElementById("tab-btn-recovery"),
    tabPanelChecker: document.getElementById("tab-panel-checker"),
    tabPanelRecovery: document.getElementById("tab-panel-recovery"),
    btnJumpRecovery: document.getElementById("btn-jump-recovery"),

    uploadSection: document.getElementById("upload-section"),
    workspaceSection: document.getElementById("workspace-section"),

    dropZone: document.getElementById("drop-zone"),
    fileInput: document.getElementById("file-input"),
    btnPickFile: document.getElementById("btn-pick-file"),
    btnChangeImage: document.getElementById("btn-change-image"),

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
    btnRunRobustness: document.getElementById("btn-run-robustness"),
    robustnessOutput: document.getElementById("robustness-output"),

    historySection: document.getElementById("history-section"),
    historyList: document.getElementById("history-list"),
    btnClearHistory: document.getElementById("btn-clear-history"),
  };

  let currentTab = "checker";
  let currentImagePayload = null;
  let currentResultData = null;
  let lastResultSummaryText = "";
  let lastSpeechText = "";
  let isAnalyzing = false;
  let isSpeaking = false;
  let activeGuideBtn = null;

  let sessionHistory = [];
  let activeHistoryId = null;

  // --- Vietnamese Speech Synthesis ---
  function stopSpeaking() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    isSpeaking = false;
    els.btnSpeakResult.setAttribute("aria-pressed", "false");
    els.speakBtnLabel.textContent = "Nghe đọc";
    if (activeGuideBtn) {
      activeGuideBtn.textContent = "🔊 Nghe đọc";
      activeGuideBtn = null;
    }
  }

  function pickViVoice() {
    const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
    return voices.find((v) => v.lang && v.lang.toLowerCase().startsWith("vi")) || null;
  }

  function speakCurrentResult() {
    if (!("speechSynthesis" in window)) {
      els.actionFeedback.textContent = "Trình duyệt chưa hỗ trợ đọc giọng nói.";
      return;
    }
    if (isSpeaking && !activeGuideBtn) {
      stopSpeaking();
      return;
    }
    if (!lastSpeechText) return;

    stopSpeaking();
    const utter = new SpeechSynthesisUtterance(lastSpeechText);
    utter.lang = "vi-VN";
    utter.rate = 0.94;
    const vi = pickViVoice();
    if (vi) utter.voice = vi;

    utter.onstart = () => {
      isSpeaking = true;
      els.btnSpeakResult.setAttribute("aria-pressed", "true");
      els.speakBtnLabel.textContent = "Dừng đọc";
    };
    utter.onend = () => stopSpeaking();
    utter.onerror = () => stopSpeaking();
    window.speechSynthesis.speak(utter);
  }

  function speakArbitraryText(text, guideBtn) {
    if (!("speechSynthesis" in window)) {
      alert("Trình duyệt chưa hỗ trợ đọc giọng nói.");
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
    const vi = pickViVoice();
    if (vi) utter.voice = vi;

    utter.onstart = () => {
      isSpeaking = true;
      activeGuideBtn = guideBtn;
      guideBtn.textContent = "⏹ Dừng đọc";
    };
    utter.onend = () => stopSpeaking();
    utter.onerror = () => stopSpeaking();
    window.speechSynthesis.speak(utter);
  }

  let tabCollapseTimer = null;

  // --- Concurrent Dual-Panel Sliding Tab Switcher (60fps, Zero Clip, Zero Jump) ---
  function switchMainTab(tabName) {
    if (tabName === currentTab) return;
    stopSpeaking();
    if (tabCollapseTimer) {
      clearTimeout(tabCollapseTimer);
      tabCollapseTimer = null;
    }

    const isChecker = tabName === "checker";
    currentTab = tabName;

    if (els.modeTabsNav) {
      els.modeTabsNav.setAttribute("data-active", tabName);
    }

    els.tabBtnChecker.classList.toggle("active", isChecker);
    els.tabBtnChecker.setAttribute("aria-selected", String(isChecker));

    els.tabBtnRecovery.classList.toggle("active", !isChecker);
    els.tabBtnRecovery.setAttribute("aria-selected", String(!isChecker));

    const incoming = isChecker ? els.tabPanelChecker : els.tabPanelRecovery;
    const outgoing = isChecker ? els.tabPanelRecovery : els.tabPanelChecker;
    const incomingStartClass = isChecker ? "is-inactive-left" : "is-inactive-right";
    const outgoingEndClass = isChecker ? "is-inactive-right" : "is-inactive-left";

    // Uncollapse incoming at its off-center starting offset, force layout read, then glide both concurrently
    incoming.classList.remove("is-collapsed", "is-active", "is-inactive-left", "is-inactive-right");
    incoming.classList.add(incomingStartClass);
    incoming.setAttribute("aria-hidden", "false");
    incoming.removeAttribute("inert");
    void incoming.offsetWidth;

    requestAnimationFrame(() => {
      incoming.classList.remove(incomingStartClass);
      incoming.classList.add("is-active");

      outgoing.classList.remove("is-active", "is-inactive-left", "is-inactive-right");
      outgoing.classList.add(outgoingEndClass);
      outgoing.setAttribute("aria-hidden", "true");
      outgoing.setAttribute("inert", "");
    });

    // Only collapse outgoing height AFTER its fade-out finishes (340ms)
    tabCollapseTimer = setTimeout(() => {
      outgoing.classList.add("is-collapsed");
      tabCollapseTimer = null;
    }, 360);
  }

  // --- Pixel-Accurate Smooth Height Engine (Works for Accordions & Drawers, Zero Snap) ---
  function animateExpandablePanel(panelEl, open) {
    if (!panelEl) return;
    if (panelEl._animTimer) {
      clearTimeout(panelEl._animTimer);
      panelEl._animTimer = null;
    }

    if (open) {
      panelEl.style.height = `${panelEl.offsetHeight}px`;
      const targetH = panelEl.scrollHeight;
      requestAnimationFrame(() => {
        panelEl.style.height = `${targetH}px`;
      });
      panelEl._animTimer = setTimeout(() => {
        panelEl.style.height = "auto";
        panelEl._animTimer = null;
      }, 380);
    } else {
      panelEl.style.height = `${panelEl.scrollHeight}px`;
      // Force layout read so browser transitions smoothly from exact scrollHeight -> 0px
      void panelEl.offsetHeight;
      requestAnimationFrame(() => {
        panelEl.style.height = "0px";
      });
    }
  }

  function toggleSmoothAccordion(accEl, forceOpen, exclusiveGroup) {
    const trigger = accEl.querySelector(":scope > .smooth-trigger");
    const panel = accEl.querySelector(":scope > .smooth-panel");
    const isOpen = accEl.classList.contains("is-open");
    const nextOpen = typeof forceOpen === "boolean" ? forceOpen : !isOpen;
    if (nextOpen === isOpen) return;

    if (nextOpen && exclusiveGroup) {
      exclusiveGroup.forEach((other) => {
        if (other !== accEl && other.classList.contains("is-open")) {
          other.classList.remove("is-open");
          const otherTrig = other.querySelector(":scope > .smooth-trigger");
          const otherPanel = other.querySelector(":scope > .smooth-panel");
          if (otherTrig) otherTrig.setAttribute("aria-expanded", "false");
          animateExpandablePanel(otherPanel, false);
        }
      });
    }

    accEl.classList.toggle("is-open", nextOpen);
    if (trigger) trigger.setAttribute("aria-expanded", String(nextOpen));
    animateExpandablePanel(panel, nextOpen);
  }

  // --- API Connection ---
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

  function setStatusPill(state, text) {
    els.btnApiStatus.classList.remove("status-checking", "status-online", "status-offline");
    els.btnApiStatus.classList.add(`status-${state}`);
    els.apiStatusText.textContent = text;
  }

  async function checkApiHealth() {
    const base = getApiBaseUrl();
    setStatusPill("checking", "Kết nối...");
    els.apiHealthDetail.textContent = `Đang kiểm tra ${base}/api/ext/health ...`;
    if (els.linkGradioBackup) els.linkGradioBackup.href = base ? `${base}/` : "/";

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
      if (!data || !data.ok) throw new Error("Phản hồi không hợp lệ.");

      const modelKeys = Object.keys(data.active_models || {});
      setStatusPill("online", modelKeys.length ? `Sẵn sàng (${modelKeys.length})` : "Sẵn sàng");
      els.apiHealthDetail.textContent = `Đã kết nối: ${base} · Mô hình: ${modelKeys.join(" + ")}`;
      return true;
    } catch (err) {
      clearTimeout(timer);
      setStatusPill("offline", "Chưa kết nối");
      els.apiHealthDetail.textContent = `Chưa kết nối được ${base} (${
        err.name === "AbortError" ? "quá thời gian" : err.message
      }).`;
      return false;
    }
  }

  function applyLargeText(enabled) {
    document.documentElement.classList.toggle("large-text", enabled);
    els.btnFontToggle.setAttribute("aria-pressed", String(enabled));
    localStorage.setItem(STORAGE_FONT_KEY, enabled ? "1" : "0");
  }

  // --- Image Preparation & In-Memory Social Compression Diagnostic ---
  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onerror = () => reject(new Error("Định dạng ảnh không hợp lệ."));
      img.onload = () => resolve(img);
      img.src = src;
    });
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(new Error("Không đọc được tệp ảnh."));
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
      throw new Error("Vui lòng chọn tệp hình ảnh (JPG, PNG, WEBP).");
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
      canvas.getContext("2d").drawImage(img, 0, 0, sentW, sentH);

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
      filename: file.name || "anh-dan.png",
      origW,
      origH,
      sentW,
      sentH,
      approxBytes,
      wasResized,
    };
  }

  async function compressToJpeg50DataUrl(sourceDataUrl) {
    const img = await loadImageElement(sourceDataUrl);
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    canvas.getContext("2d").drawImage(img, 0, 0);
    return canvas.toDataURL("image/jpeg", 0.5);
  }

  // --- View Model ---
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

    if (uniqueVerdicts.length === 1) {
      const v = uniqueVerdicts[0];
      if (v === LABEL_AI_SIGNAL) {
        return {
          tone: "alert",
          icon: "!",
          title: LABEL_AI_SIGNAL,
          explanation: "Các mô hình ghi nhận tín hiệu nghi ngờ giống ảnh AI. Hãy bình tĩnh xác minh thêm trước khi tin tưởng.",
          guidance: [
            "Khoan chuyển tiền, không chia sẻ mã OTP hay giấy tờ cá nhân.",
            "Gọi lại xác minh bằng số điện thoại cũ đã lưu.",
            "Gửi ảnh và kết quả này cho người thân tin cậy cùng xem.",
          ],
        };
      }
      if (v === LABEL_UNCERTAIN) {
        return {
          tone: "uncertain",
          icon: "?",
          title: LABEL_UNCERTAIN,
          explanation: "Tín hiệu nằm ở vùng trung gian (thường gặp khi ảnh bị nén hoặc gửi qua mạng xã hội).",
          guidance: [
            "Không vội tin tưởng hay bác bỏ hoàn toàn chỉ dựa vào kết quả này.",
            "Thử kiểm tra trên ảnh gốc (chưa chụp lại màn hình) nếu có.",
            "Xác minh trực tiếp qua cuộc gọi hoặc người thân nếu liên quan đến tiền bạc.",
          ],
        };
      }
      return {
        tone: "neutral",
        icon: "i",
        title: LABEL_NO_AI_SIGNAL,
        explanation: "Mô hình hiện tại chưa thấy dấu hiệu AI — nhưng ảnh từ công cụ AI mới vẫn có thể bị bỏ sót.",
        guidance: [
          "Vẫn cảnh giác nếu đi kèm yêu cầu chuyển tiền gấp hoặc hù dọa.",
          "Gọi xác minh trực tiếp qua số điện thoại quen thuộc.",
          "Nhờ người thân kiểm tra cùng nếu bạn còn phân vân.",
        ],
      };
    }

    const clipLpAi = models.CLIP_LP && models.CLIP_LP.verdict === LABEL_AI_SIGNAL;
    return {
      tone: "uncertain",
      icon: "⇄",
      title: "Các mô hình cho tín hiệu khác nhau",
      explanation: clipLpAi
        ? "Nhánh thử nghiệm đa nguồn (CLIP_LP) ghi nhận dấu hiệu AI trong khi mô hình nền chưa phát hiện. Hãy thận trọng xác minh thêm."
        : "Các mô hình chưa thống nhất kết quả trên bức ảnh này. Hãy mở Chi tiết kỹ thuật nếu cần xem từng mô hình.",
      guidance: [
        "Giữ thái độ thận trọng: chưa vội tin ảnh là thật và cũng chưa kết luận ngay là lừa đảo.",
        "Không chuyển tiền hay gửi thông tin cá nhân khi chưa gọi xác minh trực tiếp.",
        "Hỏi thêm người thân tin cậy trước khi quyết định.",
      ],
    };
  }

  function showWorkspaceState(stateName) {
    els.stateLoading.classList.toggle("hidden", stateName !== "loading");
    els.stateError.classList.toggle("hidden", stateName !== "error");
    els.stateResult.classList.toggle("hidden", stateName !== "result");
  }

  function updatePreviewPanel(payload) {
    els.uploadSection.classList.add("hidden");
    els.workspaceSection.classList.remove("hidden");

    els.previewImg.src = payload.dataUrl;
    els.previewFilename.textContent = payload.filename;
    els.previewDimensions.textContent = `${payload.origW}×${payload.origH} · ${formatKb(payload.approxBytes)}`;

    if (payload.wasResized) {
      els.previewResizeNote.textContent = `Đã thu gọn nhẹ về ${payload.sentW}×${payload.sentH} px (< 4 MB).`;
      els.previewResizeNote.classList.remove("hidden");
    } else {
      els.previewResizeNote.classList.add("hidden");
    }
  }

  // --- Session History ---
  function renderHistoryStrip() {
    if (sessionHistory.length < 2) {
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
        updatePreviewPanel(item.payload);
        renderResult(item.data, item.e2eMs, false);
        renderHistoryStrip();
      });
      els.historyList.appendChild(btn);
    }
  }

  function pushToHistory(payload, data, e2eMs, vm) {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const shortLabel =
      vm.tone === "alert" ? "Có dấu hiệu AI" : vm.tone === "neutral" ? "Chưa thấy AI" : "Cần xem thêm";

    sessionHistory.unshift({ id, payload, data, e2eMs, tone: vm.tone, shortLabel });
    if (sessionHistory.length > MAX_HISTORY_ITEMS) {
      sessionHistory = sessionHistory.slice(0, MAX_HISTORY_ITEMS);
    }
    activeHistoryId = id;
    renderHistoryStrip();
  }

  // --- Render Result ---
  function renderResult(data, e2eMs, saveToHistory = true) {
    stopSpeaking();
    currentResultData = data;
    const vm = buildPrimaryViewModel(data);
    const models = data.models || {};
    const modelKeys = Object.keys(models);

    els.verdictCard.classList.remove("tone-neutral", "tone-uncertain", "tone-alert");
    els.verdictCard.classList.add(`tone-${vm.tone}`);

    els.verdictIcon.classList.remove("tone-neutral", "tone-uncertain", "tone-alert");
    els.verdictIcon.classList.add(`tone-${vm.tone}`);
    els.verdictIcon.textContent = vm.icon;

    els.verdictTitle.textContent = vm.title;
    els.verdictPlainExplanation.textContent = vm.explanation;

    els.verdictModelPills.innerHTML = "";
    for (const key of modelKeys) {
      const m = models[key];
      const pill = document.createElement("span");
      pill.className = `summary-model-pill tone-${verdictToTone(m.verdict)}`;
      const tag = key === "CLIP_LP" ? "CLIP_LP*" : key;
      pill.textContent = `${tag}: ${shortVerdictLabel(m.verdict)}`;
      els.verdictModelPills.appendChild(pill);
    }

    els.guidanceList.innerHTML = "";
    for (const item of vm.guidance) {
      const li = document.createElement("li");
      li.textContent = item;
      els.guidanceList.appendChild(li);
    }

    els.techSummaryLabel.textContent = `Chi tiết kỹ thuật (${modelKeys.join(" · ")})`;

    els.modelsGrid.innerHTML = "";
    const summaryLines = [`[ScamCure] Kết quả sơ bộ: ${vm.title}`];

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

      summaryLines.push(`- ${meta.title}: ${m.verdict} (Điểm nghi ngờ: ${Number(m.score).toFixed(6)})`);

      const box = document.createElement("div");
      box.className = `model-box${meta.experimental ? " model-box-experimental" : ""}`;
      const noteHtml = m.training_note ? `<p class="model-training-note">${m.training_note}</p>` : "";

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
          Ngưỡng: [${low.toFixed(4)}, ${high.toFixed(4)}] · ${Number(m.model_latency_ms || 0).toFixed(1)} ms
        </div>
        ${noteHtml}
      `;
      els.modelsGrid.appendChild(box);
    }

    summaryLines.push(`Lưu ý: Không xác nhận ảnh thật hay giao dịch an toàn; không tự kết luận lừa đảo.`);
    lastResultSummaryText = summaryLines.join("\n");

    lastSpeechText = [
      `Kết quả sơ bộ: ${vm.title}.`,
      vm.explanation,
      "Lưu ý: Kết quả không xác nhận ảnh thật hay giao dịch an toàn, và không tự kết luận lừa đảo.",
      ...vm.guidance,
    ].join(" ");

    els.actionFeedback.textContent = "";

    // Reset background robustness box for the newly loaded image
    els.robustnessOutput.classList.add("hidden");
    els.robustnessOutput.innerHTML = "";
    els.btnRunRobustness.disabled = false;
    els.btnRunRobustness.textContent = "Chạy kiểm thử nén";

    const serverMs = Number(data.server_total_ms || 0).toFixed(1);
    els.latencyBar.innerHTML = `
      <span><strong>Toàn trình (E2E):</strong> ${Math.round(e2eMs)} ms</span>
      <span><strong>Server:</strong> ${serverMs} ms</span>
      <span><strong>Lưu ảnh:</strong> ${data.stores_uploaded_images ? "Có" : "Không (RAM)"}</span>
    `;

    showWorkspaceState("result");
    if (saveToHistory && currentImagePayload) {
      pushToHistory(currentImagePayload, data, e2eMs, vm);
    }
  }

  // --- Non-Destructive Background Robustness Check (Inside Tech Details only!) ---
  async function runBackgroundRobustnessCheck() {
    if (!currentImagePayload || !currentResultData) return;
    els.btnRunRobustness.disabled = true;
    els.btnRunRobustness.textContent = "Đang thử nén...";

    try {
      const jpeg50Url = await compressToJpeg50DataUrl(currentImagePayload.dataUrl);
      const base = getApiBaseUrl();
      const resp = await fetch(`${base}/api/ext/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({
          image_base64: jpeg50Url,
          crop_meta: { source: "scamcure-web-ui-robustness-jpeg50" },
        }),
      });
      const degData = await resp.json().catch(() => null);
      if (!resp.ok || !degData || !degData.ok) {
        throw new Error((degData && degData.error) || `Lỗi HTTP ${resp.status}`);
      }

      const origModels = currentResultData.models || {};
      const degModels = degData.models || {};
      const rowsHtml = Object.keys(origModels)
        .map((k) => {
          const o = origModels[k];
          const d = degModels[k];
          if (!d) return "";
          const same = o.verdict === d.verdict;
          const status = same ? "Ổn định (giữ kết luận)" : `Đổi → ${shortVerdictLabel(d.verdict)}`;
          return `
            <tr>
              <td><strong>${k}</strong></td>
              <td>${Number(o.score).toFixed(6)}</td>
              <td>${Number(d.score).toFixed(6)}</td>
              <td>${status}</td>
            </tr>
          `;
        })
        .join("");

      els.robustnessOutput.innerHTML = `
        <table class="robustness-table">
          <thead>
            <tr>
              <th>Mô hình</th>
              <th>Điểm (Ảnh hiện tại)</th>
              <th>Điểm (Qua nén JPEG 50%)</th>
              <th>Độ ổn định</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      `;
      els.robustnessOutput.classList.remove("hidden");
      els.btnRunRobustness.textContent = "Chạy lại kiểm thử";
    } catch (err) {
      els.robustnessOutput.textContent = `Không chạy được kiểm thử nén: ${err.message}`;
      els.robustnessOutput.classList.remove("hidden");
      els.btnRunRobustness.textContent = "Thử lại";
    } finally {
      els.btnRunRobustness.disabled = false;
    }
  }

  // --- Core Analyze Flow ---
  async function analyzeCurrentImage() {
    if (!currentImagePayload || isAnalyzing) return;
    stopSpeaking();
    isAnalyzing = true;
    showWorkspaceState("loading");

    const base = getApiBaseUrl();
    const t0 = performance.now();
    try {
      const resp = await fetch(`${base}/api/ext/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({
          image_base64: currentImagePayload.dataUrl,
          crop_meta: {
            source: "scamcure-web-ui",
            was_resized_client: currentImagePayload.wasResized,
          },
        }),
      });
      const e2eMs = performance.now() - t0;
      const data = await resp.json().catch(() => null);
      if (!resp.ok || !data || !data.ok) {
        throw new Error((data && data.error) || `Lỗi HTTP ${resp.status}.`);
      }
      const nModels = Object.keys(data.models || {}).length;
      setStatusPill("online", `Sẵn sàng (${nModels})`);
      renderResult(data, e2eMs, true);
    } catch (err) {
      els.errorMessage.textContent = err.message || "Không thể kết nối máy chủ ScamCure.";
      showWorkspaceState("error");
    } finally {
      isAnalyzing = false;
    }
  }

  async function handleIncomingFile(file) {
    try {
      if (currentTab !== "checker") switchMainTab("checker");
      const prepared = await prepareImageFile(file);
      currentImagePayload = prepared;
      updatePreviewPanel(prepared);
      await analyzeCurrentImage();
    } catch (err) {
      alert(err.message || "Không thể đọc tệp ảnh.");
    }
  }

  // --- Events ---
  function bindEvents() {
    applyLargeText(localStorage.getItem(STORAGE_FONT_KEY) === "1");
    els.btnFontToggle.addEventListener("click", () => {
      applyLargeText(!document.documentElement.classList.contains("large-text"));
    });

    // Smooth API Settings Drawer
    const toggleApiPanel = (forceOpen) => {
      const isOpen = els.apiPanel.classList.contains("is-open");
      const shouldOpen = typeof forceOpen === "boolean" ? forceOpen : !isOpen;
      if (shouldOpen === isOpen) return;
      els.apiPanel.classList.toggle("is-open", shouldOpen);
      els.apiPanel.setAttribute("aria-hidden", String(!shouldOpen));
      els.btnApiStatus.setAttribute("aria-expanded", String(shouldOpen));
      animateExpandablePanel(els.apiPanel, shouldOpen);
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
      if (cleaned) localStorage.setItem(STORAGE_API_KEY, cleaned);
      else localStorage.removeItem(STORAGE_API_KEY);
      await checkApiHealth();
    });

    // Sliding Tabs
    els.tabBtnChecker.addEventListener("click", () => switchMainTab("checker"));
    els.tabBtnRecovery.addEventListener("click", () => switchMainTab("recovery"));
    els.btnJumpRecovery.addEventListener("click", () => {
      switchMainTab("recovery");
      window.scrollTo({ top: 0, behavior: "smooth" });
    });

    // Bind all Smooth Accordions (exclusive inside .recovery-accordion-stack & .helper-pills)
    const recoveryGroup = Array.from(document.querySelectorAll(".recovery-item"));
    const helperGroup = Array.from(document.querySelectorAll(".pill-accordion"));

    document.querySelectorAll(".smooth-accordion").forEach((acc) => {
      const trig = acc.querySelector(":scope > .smooth-trigger");
      if (!trig) return;
      trig.addEventListener("click", () => {
        if (recoveryGroup.includes(acc)) {
          stopSpeaking();
          toggleSmoothAccordion(acc, undefined, recoveryGroup);
        } else if (helperGroup.includes(acc)) {
          toggleSmoothAccordion(acc, undefined, helperGroup);
        } else {
          toggleSmoothAccordion(acc);
        }
      });
    });

    document.querySelectorAll(".btn-speak-guide").forEach((btn) => {
      btn.addEventListener("click", () => {
        const speech = btn.getAttribute("data-guide-speech");
        if (speech) speakArbitraryText(speech, btn);
      });
    });

    // Upload & Drag-Drop & Paste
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
    els.btnRetryAnalyze.addEventListener("click", () => analyzeCurrentImage());
    els.btnRunRobustness.addEventListener("click", () => runBackgroundRobustnessCheck());

    els.fileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) {
        handleIncomingFile(file);
        els.fileInput.value = "";
      }
    });

    window.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropZone.classList.add("drag-over");
    });
    window.addEventListener("dragleave", () => els.dropZone.classList.remove("drag-over"));
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropZone.classList.remove("drag-over");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleIncomingFile(file);
    });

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

    els.btnSpeakResult.addEventListener("click", () => speakCurrentResult());

    els.btnCopySummary.addEventListener("click", async () => {
      if (!lastResultSummaryText) return;
      try {
        await navigator.clipboard.writeText(lastResultSummaryText);
        els.actionFeedback.textContent = "Đã sao chép tóm tắt.";
      } catch {
        els.actionFeedback.textContent = "Không sao chép tự động được.";
      }
    });

    els.btnClearHistory.addEventListener("click", () => {
      sessionHistory = [];
      activeHistoryId = null;
      renderHistoryStrip();
    });

    window.addEventListener("beforeunload", () => stopSpeaking());
  }

  bindEvents();
  checkApiHealth();
})();
