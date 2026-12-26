"""REST API không lưu ảnh (`Stateless In-Memory API`) phục vụ Prototype Chrome Extension `ScamCure`.

Thiết kế tuân thủ nghiêm ngặt hướng dẫn kỹ thuật & quyền riêng tư của Thầy Bách (`ScamCure-followup.md`):
1. **Không lưu ảnh mặc định (`Zero Disk Persistence`):**
   - Chỉ nhận vùng ảnh đã cắt (`crop`) dạng Base64 PNG/JPEG, giải mã trực tiếp trên RAM (`io.BytesIO`),
     suy luận xong giải phóng ngay, tuyệt đối không ghi file tạm ra đĩa hay ghi nội dung ảnh vào log.
2. **Giới hạn dung lượng & kích thước vùng chọn:**
   - Từ chối payload vượt quá `MAX_IMAGE_BYTES` (`4 MB`) để đảm bảo chỉ gửi vùng ảnh được khoanh chọn.
3. **Trả về đầy đủ 3 mức kết luận thận trọng, thời gian thực tế & cảnh báo giới hạn:**
   - Đo riêng `model_latency_ms` của từng detector (`UFD`, `NPR`) và `server_total_ms` (gồm cả giải mã
     Base64/PIL + suy luận trên server); phía Extension sẽ cộng thêm thời gian mạng để hiển thị
     **độ trễ toàn trình thực tế (`client_e2e_ms`)**, không dùng số throughput batch để quảng bá.
   - Luôn đính kèm cảnh báo rõ: ảnh `screenshot/crop` đã biến đổi tín hiệu so với file gốc, nhãn
     *Chưa phát hiện...* không xác nhận ảnh thật hay giao dịch an toàn, và nhãn *Có dấu hiệu ảnh AI*
     không đồng nghĩa lừa đảo.
"""

import base64
import binascii
import io
import time
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from contracts import (
    BaseDetector,
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    LABEL_AI_SIGNAL,
    LABEL_NO_AI_SIGNAL,
    LABEL_UNCERTAIN,
    classify_with_uncertainty,
    load_thresholds,
)

MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB tối đa cho vùng ảnh đã crop
MAX_SIDE_PX = 2048

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Accept",
    "Cache-Control": "no-store",
}


def decode_cropped_base64_in_memory(
    image_base64: str,
    max_bytes: int = MAX_IMAGE_BYTES,
) -> tuple[Image.Image, int]:
    """Giải mã ảnh Base64 hoàn toàn trên RAM, kiểm tra trần dung lượng `max_bytes`."""
    if not image_base64 or not isinstance(image_base64, str):
        raise ValueError("Thiếu dữ liệu ảnh Base64 (`image_base64`).")

    payload = image_base64.strip()
    if "," in payload and payload.lower().startswith("data:image/"):
        payload = payload.split(",", 1)[1].strip()

    # Ước lượng nhanh trước khi decode để chặn sớm payload quá lớn
    approx_bytes = (len(payload) * 3) // 4
    if approx_bytes > max_bytes:
        raise BufferError(
            f"Dung lượng vùng ảnh ({approx_bytes / (1024 * 1024):.2f} MB) vượt giới hạn cho phép "
            f"({max_bytes / (1024 * 1024):.1f} MB). Chỉ khoanh chọn vùng ảnh cần kiểm tra."
        )

    try:
        raw_bytes = base64.b64decode(payload, validate=False)
    except binascii.Error as exc:
        raise ValueError(f"Chuỗi Base64 không hợp lệ: {exc}") from exc

    n_bytes = len(raw_bytes)
    if n_bytes == 0:
        raise ValueError("Dữ liệu ảnh rỗng (0 bytes).")
    if n_bytes > max_bytes:
        raise BufferError(
            f"Dung lượng vùng ảnh ({n_bytes / (1024 * 1024):.2f} MB) vượt giới hạn "
            f"({max_bytes / (1024 * 1024):.1f} MB)."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Không giải mã được định dạng ảnh: {exc}") from exc

    if max(rgb.width, rgb.height) > MAX_SIDE_PX:
        scale = MAX_SIDE_PX / float(max(rgb.width, rgb.height))
        new_w = max(16, int(round(rgb.width * scale)))
        new_h = max(16, int(round(rgb.height * scale)))
        rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    return rgb, n_bytes


def _merge_detector_thresholds(
    detectors: Mapping[str, BaseDetector],
    thresholds: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, tuple[float, float]]:
    base = dict(thresholds if thresholds is not None else load_thresholds())
    for det in detectors.values():
        vt = getattr(det, "val_thresholds", None)
        if det.name not in base and isinstance(vt, tuple) and len(vt) == 2:
            base[det.name] = (float(vt[0]), float(vt[1]))
    return base


def analyze_cropped_image_in_memory(
    image_base64: str,
    detectors: Mapping[str, BaseDetector],
    thresholds: Mapping[str, tuple[float, float]] | None = None,
    crop_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Chạy suy luận trên RAM cho ảnh crop từ Chrome Extension và trả về JSON kết quả chuẩn."""
    t_start = time.perf_counter()
    rgb_img, byte_len = decode_cropped_base64_in_memory(image_base64)
    resolved_thresholds = _merge_detector_thresholds(detectors, thresholds)

    models_out: dict[str, Any] = {}
    verdicts: dict[str, str] = {}

    raw_entries: dict[str, dict[str, Any]] = {}
    for key in ("UFD", "CLIP_LP", "NPR"):
        det = detectors.get(key)
        if det is None:
            continue
        res = det.predict_single(rgb_img)
        m_name = str(res["model"])
        sc = float(res["score"])
        lat = float(res["latency_ms"])
        low_t, high_t = resolved_thresholds.get(
            m_name, (DEFAULT_LOW_THRESHOLD, DEFAULT_HIGH_THRESHOLD)
        )
        vd = classify_with_uncertainty(
            sc,
            model_name=m_name,
            thresholds=resolved_thresholds,
        )
        verdicts[key] = vd
        entry: dict[str, Any] = {
            "model": m_name,
            "device": str(getattr(det, "device", "cpu")),
            "score": round(sc, 6),
            "verdict": vd,
            "thresholds": {"low": low_t, "high": high_t},
            "model_latency_ms": round(lat, 2),
            "is_experimental": key == "CLIP_LP",
        }
        note = getattr(det, "training_note", None)
        if note:
            entry["training_note"] = str(note)
        raw_entries[key] = entry

    # Mô hình chính duy nhất ra kết luận cho người dùng phổ thông (ưu tiên CLIP_LP đa nguồn -> UFD)
    primary_model = (
        "CLIP_LP"
        if "CLIP_LP" in verdicts
        else ("UFD" if "UFD" in verdicts else (next(iter(verdicts)) if verdicts else ""))
    )
    for key in ("CLIP_LP", "UFD", "NPR"):
        if key in raw_entries:
            models_out[key] = {**raw_entries[key], "is_primary": key == primary_model}

    primary_verdict = verdicts.get(primary_model, "Chưa có mô hình nào được kích hoạt trên server.")
    is_agreed = len(set(verdicts.values())) <= 1
    consensus = primary_verdict

    server_total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return {
        "ok": True,
        "primary_model": primary_model,
        "primary_verdict": primary_verdict,
        "consensus": consensus,
        "is_agreed": is_agreed,
        "labels_schema": {
            "ai_signal": LABEL_AI_SIGNAL,
            "uncertain": LABEL_UNCERTAIN,
            "no_ai_signal": LABEL_NO_AI_SIGNAL,
        },
        "image_size": {
            "width": rgb_img.width,
            "height": rgb_img.height,
            "bytes": byte_len,
        },
        "crop_meta": dict(crop_meta) if isinstance(crop_meta, Mapping) else {},
        "stores_uploaded_images": False,
        "server_total_ms": server_total_ms,
        "models": models_out,
        "disclaimers": {
            "score_meaning": "Điểm nghi ngờ (score), KHÔNG phải xác suất đã hiệu chỉnh.",
            "no_real_or_safe_confirmation": (
                f"Nhãn '{LABEL_NO_AI_SIGNAL}' KHÔNG xác nhận ảnh thật hay giao dịch an toàn — "
                "ảnh vẫn có thể được tạo hoặc chỉnh sửa bằng AI."
            ),
            "no_fraud_conclusion": (
                f"Nhãn '{LABEL_AI_SIGNAL}' KHÔNG tự đồng nghĩa người gửi hay giao dịch là lừa đảo."
            ),
            "crop_and_source_limitation": (
                "Ảnh chụp vùng màn hình (screenshot/crop) đã thay đổi tín hiệu pixel và mất metadata so với file gốc; "
                "mô hình hiện chưa được kiểm chứng đầy đủ trên các nguồn sinh mới (ChatGPT, Gemini, Flux...)."
            ),
        },
    }


def register_extension_api_routes(
    fastapi_app: Any,
    detectors: Mapping[str, BaseDetector],
) -> None:
    """Gắn các route `/api/ext/health` và `/api/ext/analyze` trực tiếp bằng Starlette `Route` ở đầu router.

    Dùng `starlette.routing.Route` truyền thẳng `Request` vào handler mà không qua bộ phân tích
    tham số Pydantic của FastAPI, loại bỏ hoàn toàn lỗi `HTTP 422 Unprocessable Entity`.
    """
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    thresholds = _merge_detector_thresholds(detectors)

    async def _ext_health(request: Request) -> JSONResponse:
        if request.method == "OPTIONS":
            return JSONResponse({"ok": True}, headers=CORS_HEADERS)
        active_info = {}
        for k, det in detectors.items():
            low_t, high_t = thresholds.get(
                det.name, (DEFAULT_LOW_THRESHOLD, DEFAULT_HIGH_THRESHOLD)
            )
            active_info[k] = {
                "device": str(getattr(det, "device", "cpu")),
                "thresholds": {"low": low_t, "high": high_t},
            }
        return JSONResponse(
            {
                "ok": True,
                "service": "scamcure-extension-api",
                "stores_uploaded_images": False,
                "max_image_bytes": MAX_IMAGE_BYTES,
                "active_models": active_info,
            },
            headers=CORS_HEADERS,
        )

    async def _ext_analyze(request: Request) -> JSONResponse:
        if request.method == "OPTIONS":
            return JSONResponse({"ok": True}, headers=CORS_HEADERS)
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse(
                {"ok": False, "error": "Body yêu cầu phải là JSON hợp lệ."},
                status_code=400,
                headers=CORS_HEADERS,
            )

        img_b64 = body.get("image_base64", "") if isinstance(body, dict) else ""
        crop_meta = body.get("crop_meta") if isinstance(body, dict) else None
        try:
            result = analyze_cropped_image_in_memory(
                image_base64=img_b64,
                detectors=detectors,
                thresholds=thresholds,
                crop_meta=crop_meta,
            )
            return JSONResponse(result, status_code=200, headers=CORS_HEADERS)
        except BufferError as exc:
            return JSONResponse(
                {"ok": False, "error": str(exc)},
                status_code=413,
                headers=CORS_HEADERS,
            )
        except ValueError as exc:
            return JSONResponse(
                {"ok": False, "error": str(exc)},
                status_code=400,
                headers=CORS_HEADERS,
            )
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(
                {"ok": False, "error": f"Lỗi xử lý trên server: {exc}"},
                status_code=500,
                headers=CORS_HEADERS,
            )

    ext_routes = [
        Route("/api/ext/health", endpoint=_ext_health, methods=["GET", "OPTIONS"]),
        Route("/api/ext/analyze", endpoint=_ext_analyze, methods=["POST", "OPTIONS"]),
    ]
    # Chèn lên đầu danh sách route để ưu tiên trước mount "/" của Gradio
    fastapi_app.router.routes[0:0] = ext_routes


def register_web_ui_routes(
    fastapi_app: Any,
    web_ui_dir: str | Path | None = None,
) -> Path | None:
    """Phục vụ giao diện Web UI tĩnh thân thiện người dùng tại `/ui/` (giữ Gradio ở `/` làm dự phòng)."""
    from starlette.requests import Request
    from starlette.responses import FileResponse, JSONResponse, RedirectResponse
    from starlette.routing import Route

    ui_root = (
        Path(web_ui_dir).resolve()
        if web_ui_dir is not None
        else (Path(__file__).resolve().parent / "web_ui")
    )
    index_file = ui_root / "index.html"
    if not index_file.is_file():
        return None

    allowed_assets = {
        "index.html": ("text/html; charset=utf-8", ui_root / "index.html"),
        "styles.css": ("text/css; charset=utf-8", ui_root / "styles.css"),
        "app.js": ("application/javascript; charset=utf-8", ui_root / "app.js"),
        "logo-light.png": ("image/png", ui_root / "logo-light.png"),
        "logo-dark.png": ("image/png", ui_root / "logo-dark.png"),
        "favicon.png": ("image/png", ui_root / "favicon.png"),
    }

    async def _ui_redirect(_request: Request) -> RedirectResponse:
        return RedirectResponse(url="/ui/", status_code=307)

    async def _ui_index(_request: Request) -> FileResponse:
        return FileResponse(
            index_file,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    async def _ui_asset(request: Request) -> FileResponse | JSONResponse:
        filename = str(request.path_params.get("filename", ""))
        entry = allowed_assets.get(filename)
        if entry is None or not entry[1].is_file():
            return JSONResponse({"ok": False, "error": "Asset not found."}, status_code=404)
        media_type, path = entry
        return FileResponse(path, media_type=media_type, headers={"Cache-Control": "no-cache"})

    ui_routes = [
        Route("/ui", endpoint=_ui_redirect, methods=["GET"]),
        Route("/ui/", endpoint=_ui_index, methods=["GET"]),
        Route("/ui/{filename:str}", endpoint=_ui_asset, methods=["GET"]),
    ]
    fastapi_app.router.routes[0:0] = ui_routes
    return ui_root
