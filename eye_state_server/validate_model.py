"""Exercise the actual checkpoint through a temporary localhost Uvicorn server.

This checks execution, frame admission, and recovery on synthetic JPEGs. It does
not measure classification accuracy. Run with the complete model dependencies:

    python eye_state_server/validate_model.py --frames 100 --burst 20

The server runs in a child process so a hung native model call cannot leave the
probe running indefinitely. No model outputs are mocked or delayed.
"""

import argparse
import asyncio
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import socket
import statistics
import sys
import time
import traceback

import httpx
from PIL import Image, ImageDraw
import psutil


WORKSPACE = Path(__file__).resolve().parent.parent
DEVICE_ID = "real_model_probe"


def run_server(listener, stop_event, counters, weights, config_dir, metadata_path, log_path):
    """Child process: run the production app and count real predict() entries."""
    import contextlib

    with open(log_path, "w", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                import threading

                os.environ["MODEL_PATH"] = weights
                os.environ["YOLO_CONFIG_DIR"] = config_dir
                os.environ["MPLCONFIGDIR"] = str(Path(config_dir) / "matplotlib")
                os.environ["YOLO_AUTOINSTALL"] = "false"
                os.environ["YOLO_OFFLINE"] = "true"
                os.environ["YOLO_VERBOSE"] = "false"

                # Match Uvicorn: import the application before model startup.
                import main
                import ultralytics
                from ultralytics import settings
                import torch
                import uvicorn

                settings.update({"sync": False})
                original_load_model = main.load_model

                def observed_load_model():
                    model = original_load_model()
                    original_predict = model.predict

                    def observed_predict(*args, **kwargs):
                        with counters.get_lock():
                            counters[0] += 1
                            counters[1] += 1
                            counters[2] = max(counters[2], counters[1])
                        try:
                            return original_predict(*args, **kwargs)
                        finally:
                            with counters.get_lock():
                                counters[1] -= 1

                    model.predict = observed_predict
                    metadata = {
                        "task": model.task,
                        "names": model.names,
                        "device": str(model.device),
                        "image_size": main.IMAGE_SIZE,
                        "max_image_bytes": main.MAX_IMAGE_BYTES,
                        "max_request_bytes": main.MAX_REQUEST_BYTES,
                        "ultralytics": ultralytics.__version__,
                        "torch": torch.__version__,
                    }
                    Path(metadata_path).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    return model

                # Instrument the real object without replacing model results.
                main.load_model = observed_load_model
                server = uvicorn.Server(uvicorn.Config(
                    main.app, host="127.0.0.1", log_level="warning", loop="asyncio",
                    limit_concurrency=64, backlog=32, timeout_keep_alive=15,
                    timeout_graceful_shutdown=5,
                ))

                def watch_shutdown():
                    stop_event.wait()
                    server.should_exit = True

                threading.Thread(target=watch_shutdown, daemon=True).start()
                server.run(sockets=[listener])
            except BaseException:
                traceback.print_exc(file=log)
                raise SystemExit(1)


def jpeg_frames() -> list[bytes]:
    frames = []
    for background, foreground in (("white", "black"), ("black", "white"),
                                    ("gray", "navy"), ("beige", "brown")):
        with Image.new("RGB", (160, 120), background) as image:
            draw = ImageDraw.Draw(image)
            for x in (30, 90):
                draw.ellipse((x, 40, x + 35, 65), outline=foreground, width=3)
            draw.line((50, 90, 110, 90), fill=foreground, width=2)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=80)
            frames.append(buffer.getvalue())
    return frames


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def validate_prediction(response: httpx.Response) -> dict:
    require(response.status_code == 200,
            f"Expected 200, received {response.status_code}: {response.text[:200]}")
    require(len(response.content) <= 1024, "Prediction exceeds the client's 1024-byte limit")
    payload = response.json()
    require(payload.get("device_id") == DEVICE_ID, "Prediction device_id does not match")
    require(payload.get("eye_state") in {"OPEN", "CLOSED", "UNKNOWN"}, "Invalid eye_state")
    confidence = payload.get("confidence")
    require(isinstance(confidence, (int, float)) and math.isfinite(confidence)
            and 0 <= confidence <= 1, "Invalid confidence")
    return payload


def timing_summary(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "count": len(samples),
        "min_ms": round(ordered[0], 3),
        "median_ms": round(statistics.median(ordered), 3),
        "p95_ms": round(ordered[math.ceil(len(ordered) * 0.95) - 1], 3),
        "max_ms": round(ordered[-1], 3),
    }


async def exercise(args, process, port, metadata_path, counters, report):
    frames = jpeg_frames()
    request_headers = {"Content-Type": "image/jpeg", "X-Device-ID": DEVICE_ID}
    base_url = f"http://127.0.0.1:{port}"
    async with httpx.AsyncClient(
        base_url=base_url, trust_env=False,
        timeout=httpx.Timeout(args.request_timeout, pool=args.request_timeout),
        limits=httpx.Limits(max_connections=args.burst + 5, max_keepalive_connections=args.burst + 5),
    ) as client:
        started = time.perf_counter()
        while True:
            require(process.is_alive(), f"Model server exited during startup; see {report['server_log']}")
            try:
                response = await client.get("/health")
                if response.status_code == 200 and response.json().get("model_loaded"):
                    break
            except httpx.TransportError:
                pass
            require(time.perf_counter() - started < args.startup_timeout,
                    f"Model startup exceeded {args.startup_timeout}s; see {report['server_log']}")
            await asyncio.sleep(0.05)
        report["startup_seconds"] = round(time.perf_counter() - started, 3)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        report["model"] = metadata

        async def raw_frame(frame=frames[0]):
            return await client.post("/predict", content=frame, headers=request_headers)

        # Validate raw/multipart contracts and allow native runtime caches to warm.
        initial = validate_prediction(await raw_frame())
        multipart = await client.post(
            "/predict", files={"file": ("frame.jpg", frames[1], "image/jpeg")},
            data={"device_id": DEVICE_ID},
        )
        validate_prediction(multipart)
        for frame in frames:
            validate_prediction(await raw_frame(frame))
        report["checks"] = {"raw_jpeg": True, "multipart": True}
        report["example_synthetic_prediction"] = initial
        rss_process = psutil.Process(process.pid)
        rss_before = rss_process.memory_info().rss
        rss_samples = [{"sequential_frames": 0, "rss_bytes": rss_before}]
        sample_frames = {min(100, args.frames), args.frames}
        sample_frames.update(max(1, args.frames * step // 10) for step in range(1, 11))

        elapsed_ms, inference_ms = [], []
        for index in range(args.frames):
            start = time.perf_counter()
            payload = validate_prediction(await raw_frame(frames[index % len(frames)]))
            elapsed_ms.append((time.perf_counter() - start) * 1000)
            inference_ms.append(float(payload["inference_ms"]))
            if index + 1 in sample_frames:
                rss_samples.append({"sequential_frames": index + 1,
                                    "rss_bytes": rss_process.memory_info().rss})
        health = await client.get("/health")
        require(health.status_code == 200 and not health.json()["busy"],
                "Server retained a backlog after sequential frames")
        report["checks"]["sequential_no_backlog"] = True
        report["sequential_round_trip"] = timing_summary(elapsed_ms)
        report["sequential_inference"] = timing_summary(inference_ms)

        for payload, expected in ((b"not a jpeg", 400),
                                  (b"x" * (metadata["max_request_bytes"] + 1), 413)):
            response = await raw_frame(payload)
            require(response.status_code == expected,
                    f"Invalid-frame check expected {expected}, got {response.status_code}")
            validate_prediction(await raw_frame())
        report["checks"]["invalid_frame_recovery"] = True
        report["checks"]["oversized_frame_recovery"] = True

        async def timed_health():
            start = time.perf_counter()
            health = await client.get("/health")
            require(health.status_code == 200, f"Health failed with {health.status_code}")
            require(health.json()["model_loaded"], "Model was lost during burst")
            return {"latency_ms": round((time.perf_counter() - start) * 1000, 3),
                    "busy_observed": health.json()["busy"]}

        burst_tasks = [asyncio.create_task(raw_frame(frames[index % len(frames)]))
                       for index in range(args.burst)]
        health_task = asyncio.create_task(timed_health())
        burst_responses = await asyncio.gather(*burst_tasks)
        report["health_during_burst"] = await health_task
        status_counts = {}
        for response in burst_responses:
            status_counts[str(response.status_code)] = status_counts.get(str(response.status_code), 0) + 1
            require(response.status_code in (200, 503),
                    f"Unexpected burst response {response.status_code}: {response.text[:200]}")
            if response.status_code == 200:
                validate_prediction(response)
            else:
                require(response.headers.get("retry-after") == "1", "Busy response omitted Retry-After")
        require(status_counts.get("200", 0) >= 1, "No burst frame completed inference")
        report["burst_status_counts"] = status_counts
        report["burst_note"] = (
            "Real inference was not delayed; 503 counts depend on observed overlap."
        )
        validate_prediction(await raw_frame())
        report["checks"]["burst_recovery"] = True
        with counters.get_lock():
            calls, running, peak = counters[:]
        require(running == 0, "Model inference remained in flight after requests finished")
        require(peak == 1, f"Model calls overlapped: peak {peak}")
        report["real_model_calls"] = calls
        report["peak_concurrent_model_calls"] = peak
        report["checks"]["serialized_real_inference"] = True
        rss_after = rss_process.memory_info().rss
        report["memory"] = {
            "rss_after_warmup_bytes": rss_before,
            "rss_after_requests_bytes": rss_after,
            "rss_delta_bytes": rss_after - rss_before,
            "sequential_samples": rss_samples,
            "interpretation": "A short RSS observation; native caches may grow. This is not a leak proof.",
        }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("best.pt"))
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--burst", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=240, help="Whole probe deadline in seconds")
    parser.add_argument("--startup-timeout", type=float, default=120)
    parser.add_argument("--request-timeout", type=float, default=15)
    parser.add_argument("--report", type=Path, default=WORKSPACE / ".validation_tools" / "model-validation.json")
    args = parser.parse_args()
    if not 1 <= args.frames <= 10000 or not 2 <= args.burst <= 40:
        parser.error("frames must be 1..10000 and burst must be 2..40")
    for name in ("timeout", "startup_timeout", "request_timeout"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name.replace('_', '-')} must be finite and positive")
    if not args.weights.is_file():
        parser.error(f"Model file does not exist: {args.weights}")
    return args


def main():
    args = parse_args()
    args.report = args.report.resolve()
    args.weights = args.weights.resolve()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.report.with_suffix(".model.json")
    log_path = args.report.with_suffix(".server.log")
    config_dir = WORKSPACE / ".validation_tools" / "yolo-config"
    config_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "passed": False,
        "scope": "Real model execution and HTTP protocol on synthetic frames; accuracy and ESP32 hardware are not tested.",
        "weights": str(args.weights),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "requested_sequential_frames": args.frames,
        "requested_burst_frames": args.burst,
        "server_log": str(log_path),
    }
    context = multiprocessing.get_context("spawn")
    stop_event = context.Event()
    counters = context.Array("q", [0, 0, 0], lock=True)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(32)
    port = listener.getsockname()[1]
    process = context.Process(target=run_server, args=(
        listener, stop_event, counters, str(args.weights), str(config_dir),
        str(metadata_path), str(log_path),
    ), daemon=True)
    start = time.perf_counter()
    started = False
    try:
        process.start()
        started = True
        listener.close()

        async def bounded_exercise():
            async with asyncio.timeout(args.timeout):
                await exercise(args, process, port, metadata_path, counters, report)

        asyncio.run(bounded_exercise())
        report["passed"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        listener.close()
        if started:
            stop_event.set()
            process.join(10)
            graceful = not process.is_alive()
            if not graceful:
                process.terminate()
                process.join(5)
            if process.is_alive():
                process.kill()
                process.join(2)
            report["server_graceful_shutdown"] = graceful
            report["server_exit_code"] = process.exitcode
            if not graceful or process.exitcode != 0:
                report["passed"] = False
                report.setdefault("error", "Model server did not shut down cleanly")
            process.close()
        report["elapsed_seconds"] = round(time.perf_counter() - start, 3)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report: {args.report}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
