const DEFAULT_API_URL = "http://127.0.0.1:7860";

const urlInput = document.getElementById("api-url-input");
const saveCheckBtn = document.getElementById("save-check-btn");
const healthStatus = document.getElementById("health-status");
const startCropBtn = document.getElementById("start-crop-btn");
const openGradioLink = document.getElementById("open-gradio-link");
const lastSessionBox = document.getElementById("last-session-box");
const lastSessionContent = document.getElementById("last-session-content");
const clearSessionBtn = document.getElementById("clear-session-btn");

function normalizeUrl(raw) {
  return String(raw || "").trim().replace(/\/+$/, "") || DEFAULT_API_URL;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function checkApiHealth(targetUrl) {
  healthStatus.className = "status-text";
  healthStatus.textContent = "Đang kiểm tra kết nối tới server...";
  chrome.runtime.sendMessage(
    { type: "SCAMCURE_CHECK_HEALTH", apiUrl: targetUrl },
    (resp) => {
      if (!resp || !resp.ok) {
        healthStatus.className = "status-text status-err";
        healthStatus.textContent =
          (resp && resp.error) || "Không kết nối được tới ScamCure API.";
        return;
      }
      const models = Object.entries(resp.health.active_models || {})
        .map(([k, v]) => `${k} (${v.device})`)
        .join(", ");
      healthStatus.className = "status-text status-ok";
      healthStatus.textContent = `Đã kết nối (${resp.pingMs} ms) — Mô hình: ${models} | Không lưu ảnh`;
    }
  );
}

async function initPopup() {
  const stored = await chrome.storage.local.get(["scamcureApiUrl"]);
  const currentUrl = normalizeUrl(stored.scamcureApiUrl || DEFAULT_API_URL);
  urlInput.value = currentUrl;
  openGradioLink.href = currentUrl;
  checkApiHealth(currentUrl);

  if (chrome.storage && chrome.storage.session) {
    const sess = await chrome.storage.session.get(["scamcureLastSession"]);
    const s = sess.scamcureLastSession;
    if (s) {
      lastSessionBox.classList.remove("hidden");
      const ufd = s.models && s.models.UFD;
      const npr = s.models && s.models.NPR;
      const clipLp = s.models && s.models.CLIP_LP;
      lastSessionContent.innerHTML = `
        <div><strong>${escapeHtml(s.consensus)}</strong></div>
        ${clipLp ? `<div>• <strong>CLIP_LP (Đa nguồn):</strong> <code>${Number(clipLp.score).toFixed(6)}</code></div>` : ""}
        ${ufd ? `<div>• UFD (ProGAN): <code>${Number(ufd.score).toFixed(6)}</code></div>` : ""}
        ${npr ? `<div>• NPR (Pixel): <code>${Number(npr.score).toFixed(6)}</code></div>` : ""}
        <div style="color:#64748b;font-size:10.5px;">Vùng cắt: ${s.image_size.width}×${s.image_size.height}px | Phản hồi API: ${s.sw_roundtrip_ms} ms</div>
      `;
    }
  }
}

saveCheckBtn.addEventListener("click", async () => {
  const cleaned = normalizeUrl(urlInput.value);
  urlInput.value = cleaned;
  openGradioLink.href = cleaned;
  await chrome.storage.local.set({ scamcureApiUrl: cleaned });
  checkApiHealth(cleaned);
});

clearSessionBtn.addEventListener("click", async () => {
  if (chrome.storage && chrome.storage.session) {
    await chrome.storage.session.remove(["scamcureLastSession"]);
  }
  lastSessionBox.classList.add("hidden");
  lastSessionContent.innerHTML = "";
});

startCropBtn.addEventListener("click", async () => {
  const cleaned = normalizeUrl(urlInput.value);
  await chrome.storage.local.set({ scamcureApiUrl: cleaned });

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.id || !tab.url || /^(chrome|edge|about|chrome-extension):/i.test(tab.url)) {
    healthStatus.className = "status-text status-err";
    healthStatus.textContent =
      "Trình duyệt không cho phép chụp trên trang hệ thống (chrome://). Hãy mở một trang web http/https bất kỳ để khoanh vùng ảnh.";
    return;
  }

  try {
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["content_cropper.js"],
    });
    window.close();
  } catch (err) {
    healthStatus.className = "status-text status-err";
    healthStatus.textContent = `Không thể mở khung chọn vùng trên trang này: ${err.message || err}`;
  }
});

initPopup();
