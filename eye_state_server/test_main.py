"""Run with: python -m unittest discover -s eye_state_server -v.

Uses a controlled classifier, not best.pt, to exercise real decoding, ASGI
admission, multipart handling, cancellation, and concurrent requests.
"""
import asyncio
import io
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from PIL import Image

import main


def make_image(size=(160, 120), image_format="JPEG") -> bytes:
    with Image.new("RGB", size, color="white") as image:
        buffer = io.BytesIO()
        image.save(buffer, format=image_format)
        return buffer.getvalue()


JPEG = make_image()
IMAGE_HEADERS = {"Content-Type": "image/jpeg", "X-Device-ID": "xiao_1"}


class FakeClassifier:
    def __init__(self):
        self.names = {0: "open", 1: "closed"}
        self.task = "classify"
        self.class_id = 1
        self.confidence = 0.98
        self.error = None
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.calls = 0
        self.running = 0
        self.peak_running = 0

    def predict(self, source, **kwargs):
        self.calls += 1
        self.running += 1
        self.peak_running = max(self.peak_running, self.running)
        self.started.set()
        try:
            if not self.release.wait(5):
                raise RuntimeError("Test classifier timed out")
            if self.error:
                raise self.error
            assert source.mode == "RGB"
            return [SimpleNamespace(probs=SimpleNamespace(
                top1=self.class_id,
                top1conf=SimpleNamespace(item=lambda: self.confidence),
            ))]
        finally:
            self.running -= 1


class PredictionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = FakeClassifier()
        self.loader = patch.object(main, "load_model", return_value=self.model)
        self.loader.start()
        self.lifespan = main.app.router.lifespan_context(main.app)
        await self.lifespan.__aenter__()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://test"
        )

    async def asyncTearDown(self):
        self.model.release.set()
        await self.client.aclose()
        await self.lifespan.__aexit__(None, None, None)
        self.loader.stop()
        self.assertFalse(main.runtime.busy)

    async def post_frame(self, data=JPEG, headers=None):
        return await self.client.post("/predict", content=data, headers=headers or IMAGE_HEADERS)

    async def start_blocked_frame(self):
        self.model.release.clear()
        task = asyncio.create_task(self.post_frame())
        started = await asyncio.to_thread(self.model.started.wait, 2)
        self.assertTrue(started, "Inference did not start")
        return task

    async def wait_for_worker(self):
        async def wait():
            while main.runtime.future is not None and not main.runtime.future.done():
                await asyncio.sleep(0.001)
        await asyncio.wait_for(wait(), timeout=2)

    async def test_raw_jpeg_prediction(self):
        response = await self.post_frame()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["eye_state"], "CLOSED")
        self.assertEqual(response.json()["device_id"], "xiao_1")
        self.assertEqual(response.json()["confidence"], 0.98)
        self.assertLess(len(response.content), 1024)

    async def test_multipart_backwards_compatibility(self):
        response = await self.client.post(
            "/predict", files={"file": ("frame.jpg", JPEG, "image/jpeg")},
            data={"device_id": "old_client"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["device_id"], "old_client")

    async def test_default_device_id(self):
        response = await self.post_frame(headers={"Content-Type": "image/jpeg"})
        self.assertEqual(response.json()["device_id"], "unknown")

    async def test_empty_corrupt_and_truncated_images_recover(self):
        for data in (b"", b"not a JPEG", JPEG[:80]):
            with self.subTest(size=len(data)):
                self.assertEqual((await self.post_frame(data)).status_code, 400)
                self.assertFalse(main.runtime.busy)
        self.assertEqual(self.model.calls, 0)
        self.assertEqual((await self.post_frame()).status_code, 200)

    async def test_model_library_pillow_patch_does_not_change_upload_decoder(self):
        with patch.object(Image, "open", side_effect=ModuleNotFoundError("optional image plugin")) as patched:
            self.assertEqual((await self.post_frame(b"invalid jpeg")).status_code, 400)
            self.assertEqual((await self.post_frame()).status_code, 200)
            patched.assert_not_called()

    async def test_unsupported_media_type(self):
        response = await self.post_frame(headers={"Content-Type": "text/plain"})
        self.assertEqual(response.status_code, 415)
        self.assertEqual(self.model.calls, 0)

    async def test_byte_limit_applies_to_raw_and_multipart(self):
        body = b"x" * (main.MAX_IMAGE_BYTES + 1)
        self.assertEqual((await self.post_frame(body)).status_code, 413)
        response = await self.client.post(
            "/predict", files={"file": ("large.jpg", body, "image/jpeg")}
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.model.calls, 0)

    async def test_pixel_limit_before_inference(self):
        response = await self.post_frame(make_image((1024, 1024), "PNG"))
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.model.calls, 0)

    async def test_decompression_bomb_is_rejected(self):
        with patch.object(Image, "MAX_IMAGE_PIXELS", 100):
            response = await self.post_frame()
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.model.calls, 0)

    async def test_device_id_limits(self):
        for device_id in ("", "  ", "x" * 65):
            with self.subTest(device_id=device_id):
                response = await self.post_frame(headers={
                    "Content-Type": "image/jpeg", "X-Device-ID": device_id,
                })
                self.assertEqual(response.status_code, 422)

    async def test_multipart_part_limits_and_missing_file(self):
        response = await self.client.post("/predict", files=[
            ("file", ("a.jpg", JPEG, "image/jpeg")),
            ("extra", ("b.jpg", JPEG, "image/jpeg")),
        ])
        self.assertEqual(response.status_code, 400)
        response = await self.client.post("/predict", files={
            "file": ("a.jpg", JPEG, "image/jpeg")
        }, data={"device_id": "x", "extra": "y"})
        self.assertEqual(response.status_code, 400)
        response = await self.client.post("/predict", files={
            "other": ("a.jpg", JPEG, "image/jpeg")
        })
        self.assertEqual(response.status_code, 422)
        self.assertFalse(main.runtime.busy)

    async def test_low_confidence_and_list_class_names(self):
        self.model.names = ["open", "closed"]
        with patch.object(main, "CONFIDENCE_THRESHOLD", 0.99):
            response = await self.post_frame()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["eye_state"], "UNKNOWN")

    async def test_model_error_releases_admission_slot(self):
        self.model.error = RuntimeError("private model details")
        with self.assertLogs("eye_state_server", level="ERROR"):
            response = await self.post_frame()
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private model details", response.text)
        self.model.error = None
        self.assertEqual((await self.post_frame()).status_code, 200)

    async def test_invalid_confidence_is_not_returned_as_json(self):
        for confidence in (float("nan"), float("inf"), -0.1, 1.1):
            self.model.confidence = confidence
            with self.assertLogs("eye_state_server", level="ERROR"):
                response = await self.post_frame()
            self.assertEqual(response.status_code, 500)

    async def test_concurrent_burst_drops_frames_and_health_remains_responsive(self):
        first = await self.start_blocked_frame()
        try:
            start = time.perf_counter()
            health = await asyncio.wait_for(self.client.get("/health"), 0.5)
            self.assertTrue(health.json()["busy"])
            responses = await asyncio.wait_for(
                asyncio.gather(*(self.post_frame() for _ in range(40))), timeout=2
            )
            self.assertTrue(all(r.status_code == 503 for r in responses))
            self.assertTrue(all(r.headers["retry-after"] == "1" for r in responses))
            self.assertLess(time.perf_counter() - start, 2)
            self.assertEqual(self.model.calls, 1)
            self.assertEqual(self.model.peak_running, 1)
        finally:
            self.model.release.set()
            self.assertEqual((await first).status_code, 200)
        self.assertEqual((await self.post_frame()).status_code, 200)

    async def test_cancellation_does_not_admit_another_inference(self):
        first = await self.start_blocked_frame()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertTrue(main.runtime.busy)
        self.assertEqual((await self.post_frame()).status_code, 503)
        self.assertEqual(self.model.calls, 1)
        self.model.release.set()
        await self.wait_for_worker()
        self.assertEqual((await self.post_frame()).status_code, 200)
        self.assertEqual(self.model.peak_running, 1)

    async def test_slow_upload_times_out_and_recovers(self):
        async def chunks():
            yield b"first"
            await asyncio.sleep(1)
            yield b"last"
        with patch.object(main, "MAX_UPLOAD_SECONDS", 0.02):
            response = await self.post_frame(chunks())
        self.assertEqual(response.status_code, 408)
        self.assertFalse(main.runtime.busy)
        self.assertEqual((await self.post_frame()).status_code, 200)

    async def test_chunked_upload_cannot_bypass_request_limit(self):
        consumed = []
        async def chunks():
            for chunk in (b"x" * main.MAX_REQUEST_BYTES, b"x", b"must not be read"):
                consumed.append(len(chunk))
                yield chunk
        response = await self.post_frame(chunks())
        self.assertEqual(response.status_code, 413)
        self.assertEqual(len(consumed), 2)
        self.assertEqual(self.model.calls, 0)

    async def test_busy_request_is_rejected_before_reading_body(self):
        first = await self.start_blocked_frame()
        consumed = []
        async def chunks():
            consumed.append(True)
            yield JPEG
        try:
            self.assertEqual((await self.post_frame(chunks())).status_code, 503)
            self.assertEqual(consumed, [])
        finally:
            self.model.release.set()
            await first

    async def test_invalid_length_headers_and_oversized_declared_body(self):
        for value, status in (("-1", 400), ("bad", 400), (str(main.MAX_REQUEST_BYTES + 1), 413)):
            response = await self.post_frame(headers={**IMAGE_HEADERS, "Content-Length": value})
            self.assertEqual(response.status_code, status)
        self.assertFalse(main.runtime.busy)

    async def test_content_length_mismatch(self):
        response = await self.post_frame(headers={**IMAGE_HEADERS, "Content-Length": "1"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.model.calls, 0)

    async def test_repeated_frames_leave_no_backlog(self):
        for _ in range(100):
            self.assertEqual((await self.post_frame()).status_code, 200)
            self.assertFalse(main.runtime.busy)
        self.assertEqual(self.model.calls, 100)
        self.assertEqual(self.model.peak_running, 1)

    async def test_unavailable_model_rejects_without_reading_body(self):
        model = main.runtime.model
        main.runtime.model = None
        try:
            response = await self.post_frame()
            self.assertEqual(response.status_code, 503)
            self.assertFalse((await self.client.get("/health")).json()["model_loaded"])
        finally:
            main.runtime.model = model


class ConfigurationTests(unittest.TestCase):
    def load_fake_model(self, model):
        with patch.object(main.os.path, "isfile", return_value=True):
            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda path: model)}):
                return main.load_model()

    def test_classification_model_is_warmed_up_once(self):
        model = FakeClassifier()
        self.assertIs(self.load_fake_model(model), model)
        self.assertEqual(model.calls, 1)

    def test_detection_model_is_rejected_at_startup(self):
        model = FakeClassifier()
        model.task = "detect"
        with self.assertRaisesRegex(RuntimeError, "classification model"):
            self.load_fake_model(model)
        self.assertEqual(model.calls, 0)

    def test_missing_eye_classes_are_rejected_at_startup(self):
        model = FakeClassifier()
        model.names = {0: "cat", 1: "dog"}
        with self.assertRaisesRegex(RuntimeError, "both open and closed"):
            self.load_fake_model(model)

    def test_list_class_names_are_supported_at_startup(self):
        model = FakeClassifier()
        model.names = ["open_eyes", "closed_eyes"]
        self.assertIs(self.load_fake_model(model), model)

    def test_missing_model_fails_with_actionable_error(self):
        with patch.object(main, "MODEL_PATH", "missing-test-model.pt"):
            with self.assertRaisesRegex(RuntimeError, "Model file not found"):
                main.load_model()

    def test_normalize_classes(self):
        for name, expected in (("closed_eyes", "CLOSED"), ("OPEN-EYE", "OPEN"),
                               ("close", "CLOSED"), ("unopened", "UNKNOWN"),
                               ("unknown", "UNKNOWN")):
            self.assertEqual(main.normalize_class_name(name), expected)


if __name__ == "__main__":
    unittest.main()
