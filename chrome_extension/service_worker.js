/**
 * ScamCure Chrome Extension — Background Service Worker (Manifest V3).
 *
 * Nguyên tắc quyền riêng tư & bảo mật:
 * - Chỉ chụp vùng hiển thị (`captureVisibleTab`) khi có thao tác chủ động của người dùng
 *   trên tab đã cấp quyền tạm `activeTab`.
 * - Không tự động gửi ảnh đi đâu ở bước chụp: ảnh chụp chỉ dùng để cắt đúng hình chữ nhật
 *   người dùng đã chọn rồi hủy ngay ảnh toàn trang.
 * - Chỉ khi người dùng xem trước ảnh crop và bấm "Gửi vùng ảnh này", service worker mới gửi
 *   riêng vùng crop tới `/api/ext/analyze` (server xử lý trên RAM, không lưu ảnh).
 */

const DEFAULT_API_URL = "http://127.0.0.1:7860";

function normalizeBaseUrl(rawUrl) {
  const trimmed = String(rawUrl || "").trim().replace(/\/+$/, "");
  return trimmed || DEFAULT_API_URL;
}

async function getConfiguredApiUrl() {
  const data = await chrome.storage.local.get(["scamcureApiUrl"]);
  return normalizeBaseUrl(data.scamcureApiUrl || DEFAULT_API_URL);
}

async function saveSessionSummary(summary) {
  try {
    if (chrome.storage && chrome.storage.session) {
      await chrome.storage.session.set({ scamcureLastSession: summary });
    }
  } catch (_err) {
    // Bỏ qua nếu trình duyệt không bật session storage
  }
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || typeof message !== "object") {
    return false;
  }

  if (message.type === "SCAMCURE_CAPTURE_VISIBLE_TAB") {
    const winId = sender && sender.tab ? sender.tab.windowId : chrome.windows.WINDOW_ID_CURRENT;
    chrome.tabs.captureVisibleTab(winId, { format: "png" }, (dataUrl) => {
      if (chrome.runtime.lastError || !dataUrl) {
        sendResponse({
          ok: false,
          error:
            (chrome.runtime.lastError && chrome.runtime.lastError.message) ||
            "Không chụp được vùng hiển thị của tab hiện tại (hãy mở trang web thông thường http/https và bấm lại icon ScamCure).",
        });
        return;
      }
      sendResponse({ ok: true, dataUrl });
    });
    return true;
  }

  if (message.type === "SCAMCURE_CHECK_HEALTH") {
    (async () => {
      const baseUrl = normalizeBaseUrl(message.apiUrl || (await getConfiguredApiUrl()));
      const t0 = performance.now();
      try {
        const resp = await fetch(`${baseUrl}/api/ext/health`, {
          method: "GET",
          headers: { Accept: "application/json" },
          cache: "no-store",
        });
        const elapsedMs = Math.round(performance.now() - t0);
        const json = await resp.json();
        if (!resp.ok || !json.ok) {
          sendResponse({
            ok: false,
            error: (json && json.error) || `HTTP ${resp.status}`,
          });
          return;
        }
        sendResponse({ ok: true, health: json, pingMs: elapsedMs, apiUrl: baseUrl });
      } catch (err) {
        sendResponse({
          ok: false,
          error: `Không kết nối được tới ${baseUrl}/api/ext/health (${err.message || err}). Hãy kiểm tra server app.py đã chạy chưa.`,
        });
      }
    })();
    return true;
  }

  if (message.type === "SCAMCURE_ANALYZE_CROP") {
    (async () => {
      const baseUrl = await getConfiguredApiUrl();
      const t0 = performance.now();
      try {
        const resp = await fetch(`${baseUrl}/api/ext/analyze`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "application/json",
          },
          cache: "no-store",
          body: JSON.stringify({
            image_base64: message.imageBase64,
            crop_meta: message.cropMeta || {},
          }),
        });
        const swRoundtripMs = Math.round((performance.now() - t0) * 100) / 100;
        let json = null;
        try {
          json = await resp.json();
        } catch (_parseErr) {
          sendResponse({
            ok: false,
            error: `Phản hồi không phải JSON từ ${baseUrl} (HTTP ${resp.status}). Hãy đảm bảo Colab đang chạy bản app.py mới nhất.`,
          });
          return;
        }

        if (!resp.ok || !json.ok) {
          sendResponse({
            ok: false,
            error: (json && json.error) || `Lỗi server HTTP ${resp.status}`,
          });
          return;
        }

        const enriched = {
          ...json,
          api_url: baseUrl,
          sw_roundtrip_ms: swRoundtripMs,
          analyzed_at: new Date().toISOString(),
        };
        // Chỉ lưu tóm tắt kết quả dạng chữ vào bộ nhớ phiên RAM (không lưu ảnh gốc lên ổ cứng)
        await saveSessionSummary({
          consensus: enriched.consensus,
          models: enriched.models,
          image_size: enriched.image_size,
          server_total_ms: enriched.server_total_ms,
          sw_roundtrip_ms: swRoundtripMs,
          api_url: baseUrl,
          analyzed_at: enriched.analyzed_at,
        });
        sendResponse({ ok: true, result: enriched });
      } catch (err) {
        sendResponse({
          ok: false,
          error: `Lỗi kết nối tới ScamCure API (${baseUrl}): ${err.message || err}`,
        });
      }
    })();
    return true;
  }

  return false;
});
