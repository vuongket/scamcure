/**
 * ScamCure Chrome Extension — Background Service Worker (Manifest V3).
 *
 * Khắc phục triệt để lỗi CSP trên các trang như Google Images / Facebook / GitHub:
 * - Thực hiện giải mã ảnh chụp `captureVisibleTab` và cắt vùng chọn (`crop`) ngay trong
 *   Service Worker bằng `createImageBitmap` + `OffscreenCanvas` (không dùng `new Image()`
 *   trong content script nên không bao giờ bị `img-src` CSP của trang web chặn).
 * - Xuất thêm buffer pixel RGBA thu nhỏ cho `<canvas>` preview ở content script để hiển thị
 *   mượt trên 100% trang web kể cả trang chặn `img-src data:`.
 * - Vùng ảnh cắt chỉ giữ tạm trên biến RAM `pendingCropInRam` chờ người dùng bấm xác nhận gửi,
 *   và bị xóa ngay khi người dùng bấm Hủy / Đóng.
 */

const DEFAULT_API_URL = "http://127.0.0.1:7860";
const MAX_CROP_SIDE_PX = 1400;
const MAX_PAYLOAD_BYTES = 4 * 1024 * 1024;
const PREVIEW_MAX_W = 368;
const PREVIEW_MAX_H = 210;

let pendingCropInRam = null;

function normalizeBaseUrl(rawUrl) {
  const trimmed = String(rawUrl || "").trim().replace(/\/+$/, "");
  return trimmed || DEFAULT_API_URL;
}

async function getConfiguredApiUrl() {
  const data = await chrome.storage.local.get(["scamcureApiUrl"]);
  return normalizeBaseUrl(data.scamcureApiUrl || DEFAULT_API_URL);
}

function dataUrlToUint8Array(dataUrl) {
  const commaIdx = dataUrl.indexOf(",");
  const b64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl;
  const binStr = atob(b64);
  const len = binStr.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binStr.charCodeAt(i);
  }
  return bytes;
}

function uint8ArrayToBase64(bytes) {
  const chunkSize = 0x8000;
  const parts = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const sub = bytes.subarray(i, i + chunkSize);
    parts.push(String.fromCharCode.apply(null, sub));
  }
  return btoa(parts.join(""));
}

function captureTabAsync(windowId) {
  return new Promise((resolve, reject) => {
    chrome.tabs.captureVisibleTab(windowId, { format: "png" }, (dataUrl) => {
      if (chrome.runtime.lastError || !dataUrl) {
        reject(
          new Error(
            (chrome.runtime.lastError && chrome.runtime.lastError.message) ||
              "Không chụp được vùng hiển thị của tab hiện tại (hãy bấm lại icon ScamCure trên thanh công cụ rồi khoanh vùng)."
          )
        );
        return;
      }
      resolve(dataUrl);
    });
  });
}

async function captureAndCropInWorker(windowId, cssRect, viewportW, viewportH, dpr) {
  const fullDataUrl = await captureTabAsync(windowId);
  const fullBytes = dataUrlToUint8Array(fullDataUrl);
  const fullBlob = new Blob([fullBytes], { type: "image/png" });
  const bitmap = await createImageBitmap(fullBlob);

  try {
    const scaleX = bitmap.width / Math.max(1, viewportW);
    const scaleY = bitmap.height / Math.max(1, viewportH);

    const sx = Math.max(0, Math.round(cssRect.x * scaleX));
    const sy = Math.max(0, Math.round(cssRect.y * scaleY));
    const sw = Math.min(bitmap.width - sx, Math.max(16, Math.round(cssRect.width * scaleX)));
    const sh = Math.min(bitmap.height - sy, Math.max(16, Math.round(cssRect.height * scaleY)));

    if (sw < 12 || sh < 12) {
      throw new Error("Vùng chọn quá nhỏ. Vui lòng kéo khung lớn hơn quanh bức ảnh.");
    }

    let outW = sw;
    let outH = sh;
    if (Math.max(outW, outH) > MAX_CROP_SIDE_PX) {
      const ratio = MAX_CROP_SIDE_PX / Math.max(outW, outH);
      outW = Math.max(16, Math.round(outW * ratio));
      outH = Math.max(16, Math.round(outH * ratio));
    }
    if (outW % 2 === 1) outW -= 1;
    if (outH % 2 === 1) outH -= 1;

    const cropCanvas = new OffscreenCanvas(outW, outH);
    const cropCtx = cropCanvas.getContext("2d");
    cropCtx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, outW, outH);

    const cropBlob = await cropCanvas.convertToBlob({ type: "image/png" });
    const cropBuf = new Uint8Array(await cropBlob.arrayBuffer());
    if (cropBuf.byteLength > MAX_PAYLOAD_BYTES) {
      throw new Error(
        `Vùng ảnh đã cắt vượt giới hạn 4.0 MB (${(cropBuf.byteLength / (1024 * 1024)).toFixed(2)} MB). Vui lòng khoanh gọn vào đúng bức ảnh.`
      );
    }

    const cropBase64 = uint8ArrayToBase64(cropBuf);

    // Tạo ảnh thu nhỏ dạng pixel RGBA để vẽ trực tiếp lên <canvas> xem trước (miễn nhiễm 100% với img-src CSP)
    const thumbScale = Math.min(1, PREVIEW_MAX_W / outW, PREVIEW_MAX_H / outH);
    const thumbW = Math.max(16, Math.round(outW * thumbScale));
    const thumbH = Math.max(16, Math.round(outH * thumbScale));
    const thumbCanvas = new OffscreenCanvas(thumbW, thumbH);
    const thumbCtx = thumbCanvas.getContext("2d");
    thumbCtx.drawImage(cropCanvas, 0, 0, thumbW, thumbH);
    const thumbImgData = thumbCtx.getImageData(0, 0, thumbW, thumbH);
    const thumbRgbaB64 = uint8ArrayToBase64(
      new Uint8Array(
        thumbImgData.data.buffer,
        thumbImgData.data.byteOffset,
        thumbImgData.data.byteLength
      )
    );

    const cropMeta = {
      crop_width_px: outW,
      crop_height_px: outH,
      approx_bytes: cropBuf.byteLength,
      device_pixel_ratio: dpr,
      effective_capture_scale_x: Number(scaleX.toFixed(3)),
      effective_capture_scale_y: Number(scaleY.toFixed(3)),
      input_mode: "chrome_captureVisibleTab_offscreen_png_crop",
    };

    pendingCropInRam = {
      imageBase64: cropBase64,
      cropMeta,
    };

    return {
      cropMeta,
      thumbWidth: thumbW,
      thumbHeight: thumbH,
      thumbRgbaB64,
    };
  } finally {
    bitmap.close();
  }
}

async function saveSessionSummary(summary) {
  try {
    if (chrome.storage && chrome.storage.session) {
      await chrome.storage.session.set({ scamcureLastSession: summary });
    }
  } catch (_err) {
    // Bỏ qua nếu trình duyệt không hỗ trợ session storage
  }
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || typeof message !== "object") {
    return false;
  }

  if (message.type === "SCAMCURE_DISCARD_PENDING_CROP") {
    pendingCropInRam = null;
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === "SCAMCURE_CAPTURE_AND_CROP") {
    const winId = sender && sender.tab ? sender.tab.windowId : chrome.windows.WINDOW_ID_CURRENT;
    (async () => {
      try {
        const out = await captureAndCropInWorker(
          winId,
          message.cssRect,
          message.viewportW,
          message.viewportH,
          message.dpr || 1
        );
        sendResponse({ ok: true, ...out });
      } catch (err) {
        pendingCropInRam = null;
        sendResponse({
          ok: false,
          error: err.message || String(err),
        });
      }
    })();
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
          error: `Không kết nối được tới ${baseUrl}/api/ext/health (${err.message || err}). Hãy kiểm tra ô Địa chỉ ScamCure Server trong Popup đã dán link Colab https://xxxx.gradio.live chưa.`,
        });
      }
    })();
    return true;
  }

  if (message.type === "SCAMCURE_ANALYZE_CROP") {
    (async () => {
      const imgB64 =
        message.imageBase64 || (pendingCropInRam && pendingCropInRam.imageBase64);
      const cropMeta =
        message.cropMeta || (pendingCropInRam && pendingCropInRam.cropMeta) || {};

      if (!imgB64) {
        sendResponse({
          ok: false,
          error: "Không tìm thấy vùng ảnh tạm cần gửi. Vui lòng bấm 'Khoanh lại vùng khác'.",
        });
        return;
      }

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
            image_base64: imgB64,
            crop_meta: cropMeta,
          }),
        });
        const swRoundtripMs = Math.round((performance.now() - t0) * 100) / 100;
        let json = null;
        try {
          json = await resp.json();
        } catch (_parseErr) {
          sendResponse({
            ok: false,
            error: `Phản hồi không phải JSON từ ${baseUrl}/api/ext/analyze (HTTP ${resp.status}). Hãy đảm bảo trên Colab đã git pull bản mới nhất trước khi chạy python app.py --share.`,
          });
          return;
        }

        if (!resp.ok || !json.ok) {
          const detailStr =
            json && json.detail ? ` (${JSON.stringify(json.detail)})` : "";
          sendResponse({
            ok: false,
            error:
              (json && json.error) ||
              `Lỗi server HTTP ${resp.status}${detailStr}. Nếu bạn vừa cập nhật code, hãy Stop ô app.py trên Colab rồi chạy '!git pull && python app.py --share' và dán lại link mới vào Popup.`,
          });
          return;
        }

        const enriched = {
          ...json,
          api_url: baseUrl,
          sw_roundtrip_ms: swRoundtripMs,
          analyzed_at: new Date().toISOString(),
        };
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
          error: `Không kết nối được tới ScamCure Server (${baseUrl}): ${err.message || err}. Hãy mở Popup Extension kiểm tra lại URL Colab https://xxxx.gradio.live.`,
        });
      }
    })();
    return true;
  }

  return false;
});
