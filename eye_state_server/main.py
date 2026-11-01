import asyncio
import io
import logging
import math
import os
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

import anyio
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.datastructures import UploadFile
from starlette.types import ASGIApp, Receive, Scope, Send

# YOLO patches Image.open during startup and may try installing HEIF support on
# any decode failure. Keep the standard decoder for bounded upload validation.
open_image = Image.open

# ---------------------------------------------------------------------------
# Server-side eye region detection and cropping.
# The ESP32 on the helmet visor captures a wide QQVGA (160x120) frame to
# guarantee the eye is always in view regardless of helmet fit or head tilt.
# The server locates the eye, crops it, and feeds only the eye region to the
# YOLO classifier so the model receives clean, properly framed eye images.
# ---------------------------------------------------------------------------
_EYE_CASCADE_PATH = os.getenv(
    "EYE_CASCADE_PATH",
    os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml"),
)
_eye_cascade = cv2.CascadeClassifier(_EYE_CASCADE_PATH)
if _eye_cascade.empty():
    raise RuntimeError(f"Failed to load eye Haar cascade from {_EYE_CASCADE_PATH}")

# Minimum eye crop dimension (pixels) before it gets resized to IMAGE_SIZE.
# Detections smaller than this are likely noise; fall back to center crop.
MIN_EYE_CROP_PX = 20

# Expansion factor around the detected eye bounding box to include eyelid context.
EYE_CROP_PADDING = 0.25


def crop_eye_region(rgb_image: Image.Image, target_size: int) -> Image.Image:
    """Detect the eye in a visor-camera frame and return a square crop.

    Strategy (ordered by preference):
    1. Haar cascade eye detection → largest detected eye → padded square crop.
    2. If no eye detected → center square crop (the eye is roughly centered in
       a visor-mounted camera).

    The returned image is always ``target_size × target_size`` RGB, ready for
    the YOLO classifier.  Detection + crop takes < 1 ms on a 160×120 frame.
    """
    frame = np.array(rgb_image)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]

    # --- Haar cascade eye detection ---
    eyes = _eye_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=3,
        minSize=(MIN_EYE_CROP_PX, MIN_EYE_CROP_PX),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    if len(eyes) > 0:
        # Pick the largest detection (most likely the real eye in a visor view)
        areas = [ew * eh for (_, _, ew, eh) in eyes]
        idx = int(np.argmax(areas))
        ex, ey, ew, eh = eyes[idx]

        # Expand to a padded square around the detection center
        cx, cy = ex + ew // 2, ey + eh // 2
        side = int(max(ew, eh) * (1.0 + EYE_CROP_PADDING))
    else:
        # Fallback: center square crop (visor camera keeps eye roughly centered)
        cx, cy = w // 2, h // 2
        side = min(w, h)

    half = side // 2
    x1 = max(cx - half, 0)
    y1 = max(cy - half, 0)
    x2 = min(x1 + side, w)
    y2 = min(y1 + side, h)
    # Re-adjust origin if the crop hit an edge
    x1 = max(x2 - side, 0)
    y1 = max(y2 - side, 0)

    cropped = frame[y1:y2, x1:x2]
    cropped_pil = Image.fromarray(cropped)
    if cropped_pil.size != (target_size, target_size):
        cropped_pil = cropped_pil.resize((target_size, target_size), Image.LANCZOS)
    return cropped_pil

MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(os.path.dirname(__file__), "best.pt"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "96"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.0"))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(256 * 1024)))
MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 16 * 1024
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "1000000"))
MAX_UPLOAD_SECONDS = float(os.getenv("MAX_UPLOAD_SECONDS", "5"))
MAX_DEVICE_ID_LENGTH = 64

if min(IMAGE_SIZE, MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS) <= 0:
    raise ValueError("Image size and upload limits must be positive")
if not math.isfinite(MAX_UPLOAD_SECONDS) or MAX_UPLOAD_SECONDS <= 0:
    raise ValueError("MAX_UPLOAD_SECONDS must be finite and positive")
if not 0 <= CONFIDENCE_THRESHOLD <= 1:
    raise ValueError("CONFIDENCE_THRESHOLD must be between 0 and 1")

logger = logging.getLogger("eye_state_server")


class PredictionRuntime:
    def __init__(self) -> None:
        self.model: Any = None
        self.executor: ThreadPoolExecutor | None = None
        self.future: Future | None = None
        self.request_active = False

    @property
    def busy(self) -> bool:
        # Cancellation must not free a still-running model for another frame.
        return self.request_active or (self.future is not None and not self.future.done())


runtime = PredictionRuntime()


def load_model() -> Any:
    if not os.path.isfile(MODEL_PATH):
        raise RuntimeError(
            f"Model file not found: {MODEL_PATH}. Put best.pt beside main.py "
            "or set MODEL_PATH."
        )
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    model = YOLO(MODEL_PATH)
    if model.task != "classify":
        raise RuntimeError("Expected a YOLO classification model (task=classify)")
    names = model.names.values() if isinstance(model.names, dict) else model.names
    states = {normalize_class_name(str(name)) for name in names}
    if not {"OPEN", "CLOSED"}.issubset(states):
        raise RuntimeError("Model classes must include both open and closed eyes")
    with Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)) as image:
        model.predict(source=image, imgsz=IMAGE_SIZE, verbose=False)
    logger.info("Model loaded: %s; classes: %s", MODEL_PATH, model.names)
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime.model = await anyio.to_thread.run_sync(load_model)
    runtime.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eye-inference")
    try:
        yield
    finally:
        await anyio.to_thread.run_sync(runtime.executor.shutdown)
        runtime.executor = None
        runtime.model = None
        runtime.future = None


class FrameAdmissionMiddleware:
    """Admit one frame before reading/parsing it; never queue waiting frames."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].rstrip("/") != "/predict" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        async def reject(status: int, detail: str, retry: bool = False) -> None:
            # Let Uvicorn discard any unread body using HTTP framing. Forcing
            # an immediate close mid-upload can reset TCP and lose the response
            # on Windows. An upload timeout can close its stalled connection.
            headers = {"Connection": "close"} if status == 408 else {}
            if retry:
                headers["Retry-After"] = "1"
            await JSONResponse({"detail": detail}, status_code=status, headers=headers)(scope, receive, send)

        if runtime.model is None:
            await reject(503, "Model is not loaded", retry=True)
            return
        if runtime.busy:
            await reject(503, "Server is busy; discard this frame and retry with a fresh one", retry=True)
            return

        # No await between checking and reserving: atomic on the ASGI event loop.
        runtime.request_active = True
        try:
            headers = dict(scope["headers"])
            declared_size = headers.get(b"content-length")
            if declared_size is not None:
                try:
                    length = int(declared_size)
                except ValueError:
                    await reject(400, "Invalid Content-Length")
                    return
                if length < 0:
                    await reject(400, "Invalid Content-Length")
                    return
                if length > MAX_REQUEST_BYTES:
                    await reject(413, "Request body is too large")
                    return

            body = bytearray()
            try:
                with anyio.fail_after(MAX_UPLOAD_SECONDS):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                            await reject(413, "Request body is too large")
                            return
                        body.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                await reject(408, "Frame upload timed out")
                return

            if declared_size is not None and len(body) != length:
                await reject(400, "Content-Length does not match request body")
                return

            body_sent = False

            async def replay() -> dict[str, Any]:
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.app(scope, replay, send)
        finally:
            runtime.request_active = False


app = FastAPI(title="Eye State Prediction API", version="2.0.0", lifespan=lifespan)
app.add_middleware(FrameAdmissionMiddleware)


@app.get("/")
async def root() -> dict[str, str]:
    return {"status": "online", "service": "eye-state-api"}


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if runtime.model is not None else "starting",
        "model_loaded": runtime.model is not None,
        "busy": runtime.busy,
        "max_image_bytes": MAX_IMAGE_BYTES,
    }


def normalize_class_name(raw_name: str) -> str:
    words = raw_name.strip().lower().replace("_", " ").replace("-", " ").split()
    if "closed" in words or "close" in words:
        return "CLOSED"
    if "open" in words:
        return "OPEN"
    return "UNKNOWN"


def infer_image(image_bytes: bytes, device_id: str) -> dict[str, Any]:
    # Both decoding and inference run outside the event loop.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with open_image(io.BytesIO(image_bytes)) as source:
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Image dimensions exceed the pixel limit")
                image = source.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the pixel limit") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc

    with image:
        # Server-side eye detection and cropping: the visor camera sends a wide
        # 160x120 frame; we locate the eye region and crop it to IMAGE_SIZE x
        # IMAGE_SIZE before feeding to the YOLO classifier. This ensures the
        # model always receives a properly framed eye image regardless of helmet
        # fit, head tilt, or camera mount position.
        eye_crop = crop_eye_region(image, IMAGE_SIZE)

        start = time.perf_counter()
        try:
            results = runtime.model.predict(source=eye_crop, imgsz=IMAGE_SIZE, verbose=False)
            result = results[0]
            if result.probs is None:
                raise RuntimeError("Expected a YOLO classification result with result.probs")
            class_id = int(result.probs.top1)
            confidence = float(result.probs.top1conf.item())
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise RuntimeError("Model returned an invalid confidence")
            class_name = str(runtime.model.names[class_id])
            eye_state = normalize_class_name(class_name)
            if confidence < CONFIDENCE_THRESHOLD:
                eye_state = "UNKNOWN"
            return {
                "device_id": device_id,
                "eye_state": eye_state,
                "class_name": class_name[:128],
                "class_id": class_id,
                "confidence": round(confidence, 4),
                "inference_ms": round((time.perf_counter() - start) * 1000, 2),
            }
        except Exception as exc:
            logger.exception("Prediction failed")
            raise HTTPException(status_code=500, detail="Prediction failed") from exc
        finally:
            eye_crop.close()


@app.post("/predict", openapi_extra={
    "requestBody": {"required": True, "content": {
        "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
        "multipart/form-data": {"schema": {
            "type": "object", "required": ["file"], "properties": {
                "file": {"type": "string", "format": "binary"},
                "device_id": {"type": "string", "default": "unknown", "maxLength": 64},
            },
        }},
    }},
})
async def predict(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type == "multipart/form-data":
        async with request.form(max_files=1, max_fields=1) as form:
            file = form.get("file")
            device_id = form.get("device_id", "unknown")
            if not isinstance(file, UploadFile) or not isinstance(device_id, str):
                raise HTTPException(status_code=422, detail="Expected file and optional device_id fields")
            if file.content_type and not file.content_type.startswith("image/"):
                raise HTTPException(status_code=415, detail="Upload must be an image")
            image_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    elif content_type.startswith("image/"):
        image_bytes = await request.body()
        device_id = request.headers.get("x-device-id", "unknown")
    else:
        raise HTTPException(status_code=415, detail="Use an image body or multipart/form-data")

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds MAX_IMAGE_BYTES")
    if not device_id.strip() or len(device_id) > MAX_DEVICE_ID_LENGTH:
        raise HTTPException(status_code=422, detail="device_id must contain 1 to 64 characters")
    if runtime.executor is None:
        raise HTTPException(status_code=503, detail="Inference worker is not ready")

    future = runtime.executor.submit(infer_image, image_bytes, device_id)
    runtime.future = future
    wrapped = asyncio.wrap_future(future)
    wrapped.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    try:
        result = await asyncio.shield(wrapped)
        return JSONResponse(result)
    finally:
        if future.done():
            runtime.future = None
