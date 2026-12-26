const DEFAULT_API_URL = "http://127.0.0.1:7860";

const urlInput = document.getElementById("api-url-input");
const saveCheckBtn = document.getElementById("save-check-btn");
const healthStatus = document.getElementById("health-status");
const healthPill = document.getElementById("health-pill");
const serverDetails = document.getElementById("server-details");
const startCropBtn = document.getElementById("start-crop-btn");
const openGradioLink = document.getElementById("open-gradio-link");
const lastSessionBox = document.getElementById("last-session-box");
const lastSessionContent = document.getElementById("last-session-content");
const clearSessionBtn = document.getElementById("clear-session-btn");

function normalizeUrl(raw) {
  return (
    String(raw || "")
      .trim()
      .replace(/\/+$/, "")
      .replace(/\/ui(\/index\.html)?$/i, "") || DEFAULT_API_URL
  );
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function checkApiHealth(targetUrl) {
  healthPill.className = "status-pill";
  healthPill.textContent = "Kết nối...";
  healthStatus.className = "status-text";
  healthStatus.textContent = "Đang kiểm tra kết nối...";

  chrome.runtime.sendMessage(
    { type: "SCAMCURE_CHECK_HEALTH", apiUrl: targetUrl },
    (resp) => {
      if (!resp || !resp.ok) {
        healthPill.className = "status-pill err";
        healthPill.textContent = "Chưa kết nối";
        healthStatus.className = "status-text status-err";
        healthStatus.textContent =
          (resp && resp.error) || "Không kết nối được máy chủ ScamCure.";
        serverDetails.open = true;
        return;
      }
      const nModels = Object.keys(resp.health.active_models || {}).length;
      healthPill.className = "status-pill ok";
      healthPill.textContent = nModels ? `Sẵn sàng (${nModels})` : "Sẵn sàng";
      healthStatus.className = "status-text status-ok";
      healthStatus.textContent = `Đã kết nối (${resp.pingMs} ms) · Không lưu ảnh`;
    }
  );
}

async function initPopup() {
  const stored = await chrome.storage.local.get(["scamcureApiUrl"]);
  const currentUrl = normalizeUrl(stored.scamcureApiUrl || DEFAULT_API_URL);
  urlInput.value = currentUrl;
  openGradioLink.href = `${currentUrl}/ui/`;
  checkApiHealth(currentUrl);

  if (chrome.storage && chrome.storage.session) {
    const sess = await chrome.storage.session.get(["scamcureLastSession"]);
    const s = sess.scamcureLastSession;
    if (s) {
      lastSessionBox.classList.remove("hidden");
      lastSessionContent.innerHTML = `
        <div><strong>${escapeHtml(s.consensus)}</strong></div>
        <div style="color:#64748b;font-size:10.5px;margin-top:2px;">Vùng cắt: ${s.image_size.width}×${s.image_size.height} px · ${s.sw_roundtrip_ms} ms</div>
      `;
    }
  }
}

saveCheckBtn.addEventListener("click", async () => {
  const cleaned = normalizeUrl(urlInput.value);
  urlInput.value = cleaned;
  openGradioLink.href = `${cleaned}/ui/`;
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
    serverDetails.open = true;
    healthStatus.className = "status-text status-err";
    healthStatus.textContent =
      "Hãy mở một trang web bình thường (http/https) để khoanh vùng ảnh.";
    return;
  }

  try {
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files: ["content_cropper.js"],
    });
    window.close();
  } catch (err) {
    serverDetails.open = true;
    healthStatus.className = "status-text status-err";
    healthStatus.textContent = `Không mở được khung chọn vùng: ${err.message || err}`;
  }
});

initPopup();
