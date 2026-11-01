"""Exercise the production ASGI app through a real loopback HTTP connection."""
import asyncio
import importlib.util
import socket
import threading
import time
import unittest
from unittest.mock import patch

import httpx
import uvicorn

import main
from test_main import FakeClassifier, JPEG, IMAGE_HEADERS


class HTTPTransportTests(unittest.IsolatedAsyncioTestCase):
    http_protocol = "h11"

    async def asyncSetUp(self):
        self.model = FakeClassifier()
        self.loader = patch.object(main, "load_model", return_value=self.model)
        self.loader.start()
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(16)
        self.port = self.listener.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(
            main.app, log_level="error", limit_concurrency=16,
            backlog=16, timeout_keep_alive=15, loop="asyncio", http=self.http_protocol,
        ))
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [self.listener]}, daemon=True
        )
        self.thread.start()
        start = time.monotonic()
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() - start > 5:
                raise RuntimeError("Loopback test server did not start")
            await asyncio.sleep(0.01)
        self.client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{self.port}", timeout=3,
            trust_env=False, limits=httpx.Limits(max_connections=8),
        )

    async def asyncTearDown(self):
        self.model.release.set()
        await self.client.aclose()
        self.server.should_exit = True
        await asyncio.to_thread(self.thread.join, 5)
        self.listener.close()
        self.loader.stop()
        self.assertFalse(self.thread.is_alive(), "Test server failed to shut down")

    async def frame(self, content=JPEG):
        return await self.client.post("/predict", content=content, headers=IMAGE_HEADERS)

    async def test_keep_alive_stream_and_multipart_recover_after_bad_frame(self):
        for _ in range(50):
            response = await self.frame()
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["eye_state"], "CLOSED")
        self.assertEqual((await self.frame(b"corrupt")).status_code, 400)
        response = await self.client.post("/predict", files={
            "file": ("frame.jpg", JPEG, "image/jpeg")
        }, data={"device_id": "wire_client"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["device_id"], "wire_client")
        self.assertEqual(self.model.peak_running, 1)

    async def test_burst_during_inference_and_recovery(self):
        self.model.release.clear()
        first = asyncio.create_task(self.frame())
        try:
            self.assertTrue(await asyncio.to_thread(self.model.started.wait, 2))
            health = await self.client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["busy"])
            responses = await asyncio.gather(*(self.frame() for _ in range(20)))
            self.assertTrue(all(response.status_code == 503 for response in responses))
            self.assertEqual(self.model.calls, 1)
        finally:
            self.model.release.set()
            self.assertEqual((await first).status_code, 200)
        self.assertEqual((await self.frame()).status_code, 200)

    async def test_chunked_body_limit_over_http(self):
        async def chunks():
            yield b"x" * (main.MAX_REQUEST_BYTES // 2)
            yield b"x" * (main.MAX_REQUEST_BYTES // 2 + 1)
        response = await self.frame(chunks())
        self.assertEqual(response.status_code, 413)
        self.assertEqual((await self.frame()).status_code, 200)

    async def test_incomplete_upload_timeout_over_http(self):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        try:
            with patch.object(main, "MAX_UPLOAD_SECONDS", 0.05):
                writer.write(
                    b"POST /predict HTTP/1.1\r\nHost: localhost\r\n"
                    b"Content-Type: image/jpeg\r\nContent-Length: 1000\r\n\r\npartial"
                )
                await writer.drain()
                response = await asyncio.wait_for(reader.read(), 2)
            self.assertIn(b"408 Request Timeout", response)
        finally:
            writer.close()
            await writer.wait_closed()
        self.assertEqual((await self.frame()).status_code, 200)


@unittest.skipUnless(importlib.util.find_spec("httptools"), "Install uvicorn[standard] to test httptools")
class HTTPToolsTransportTests(HTTPTransportTests):
    http_protocol = "httptools"


if __name__ == "__main__":
    unittest.main()
