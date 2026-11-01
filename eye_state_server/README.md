# Eye State Prediction System

The ESP32 captures JPEGs and sends them to the FastAPI YOLO classification server.
Both sides apply backpressure: there is one client request at a time and one
admitted server frame at a time. Extra frames are discarded, rather than queued.

## Server setup (Windows PowerShell, Python 3.11+)

Run from `eye_state_server`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The supplied extracted `../best/` checkpoint has been repacked as
`eye_state_server/best.pt` and tested with the server. It contains a YOLO11n
classification model with classes `closed` and `open`, trained at image size 96.
Ultralytics is pinned to the checkpoint's version, 8.4.175. To use other trained
weights, replace `best.pt` or set `MODEL_PATH`. Startup checks the model task and
class names and warms up the model.
Use a fresh virtual environment if an existing installation reports incompatible
FastAPI and Starlette versions; let pip resolve Starlette through FastAPI.

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1 --limit-concurrency 16 --backlog 16 --timeout-keep-alive 15
```

Keep **one worker**: each additional worker loads another model and has its own
admission limit. Avoid `--reload` for a running device. The Uvicorn connection
limits also bound work before requests reach the application.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

`/health` reports `model_loaded`, `busy`, and `max_image_bytes`. Health remains
responsive during image decoding and inference, which run in a separate worker.

## Prediction contract

`POST /predict` supports both formats:

- Preferred for the ESP32: a raw JPEG body, `Content-Type: image/jpeg`, and
  `X-Device-ID: xiao_1`. This avoids allocating a multipart copy on the board.
- Existing clients: multipart fields `file` (image) and `device_id` (optional).
  Only one file and one text field are allowed.

The response includes `device_id`, `eye_state` (`OPEN`, `CLOSED`, or `UNKNOWN`),
`class_name`, `class_id`, `confidence`, and `inference_ms`.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'image/jpeg' -Headers @{'X-Device-ID'='xiao_1'} -InFile .\frame.jpg
```

Configuration is read from environment variables at startup:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | `best.pt` beside `main.py` | Classification weights |
| `IMAGE_SIZE` | `96` | YOLO inference input size; match training |
| `CONFIDENCE_THRESHOLD` | `0.0` | Predictions below this become `UNKNOWN` |
| `MAX_IMAGE_BYTES` | `262144` (256 KiB) | Compressed image limit |
| `MAX_IMAGE_PIXELS` | `1000000` | Limit before RGB decoding/allocation |
| `MAX_UPLOAD_SECONDS` | `5` | Total time allowed to receive a frame |

The total request limit is `MAX_IMAGE_BYTES + 16 KiB` for multipart overhead.
Both declared-length and streamed/chunked uploads are bounded **before** multipart
parsing. Device IDs are limited to 64 characters. Uploaded files and decoded
images are closed on success and failure.

| Status | Client action |
| --- | --- |
| `200` | Validate JSON/device ID and use a fresh prediction |
| `400`, `415`, `422` | Discard frame; check image/request format |
| `408` | Discard the slow upload and capture a new frame after backoff |
| `413` | Reduce frame bytes/dimensions or deliberately raise the server limits |
| `503` with `Retry-After: 1` | Server busy; wait and capture a **new** frame |
| `500` | Discard frame; inspect the server error log |

A cancelled HTTP request does not cancel an already-running native model call.
The server keeps admission closed until that call finishes, preventing overlapping
inference and hidden executor backlogs. A model call that never returns requires
restarting the process; Python cannot safely terminate a native inference thread.

## ESP32 setup

Open `XIAO_Drowsiness_Persistent_HTTPS/XIAO_Drowsiness_Persistent_HTTPS.ino` in Arduino
IDE. Install the Espressif ESP32 board package (3.x) and **ArduinoJson 6.x or 7.x**
(6.21.5 uses a fixed-capacity JSON document and is recommended here).
Select **XIAO_ESP32S3**, enable USB CDC on boot, and select **OPI PSRAM** for the
XIAO ESP32-S3 Sense's PSRAM. Upload, then use Serial Monitor at 115200 baud with
Newline or Both NL & CR. Enter the HTTPS URL, SSID, and password.

The firmware uses:

- A single JPEG frame buffer in PSRAM when available, with a DRAM fallback.
- A 10 MHz XCLK, reducing camera/DMA pressure. It allocates the receive buffer
  at VGA (PSRAM) or QVGA (DRAM), then lowers sensor output to QQVGA (160x120).
  This gives the small JPEG extra buffer headroom for detailed/noisy scenes.
- Direct JPEG upload while retaining ownership of the camera buffer; every path
  releases it exactly once. It discards the queued frame before each new capture.
- At least 250 ms rest after a completed request. Failures use exponential
  backoff from 500 ms to 8 s plus small jitter, respecting `Retry-After` up to 8 s.
- A fixed 1024-byte response buffer and bounded JSON parsing. Content-Length and
  chunked responses have a total body-read deadline of 2 s, shortened when the
  frame's remaining 5 s freshness budget is smaller. Chunk lines, trailers, and
  total framing are bounded. Oversized/error pages, stalled/partial responses,
  invalid JSON, and mismatched device IDs are discarded. Connect, TLS handshake,
  and HTTP-header handling use HTTPClient's configured timeouts.
- Socket cleanup after failures, Wi-Fi reconnection, and camera reinitialization
  after three consecutive capture failures. Failed camera startup retries later.

These camera changes follow [Espressif's camera overflow and frame-skipping guidance](https://docs.espressif.com/projects/esp-faq/en/latest/application-solution/camera-application.html)
and its [larger initial frame allocation example](https://github.com/espressif/arduino-esp32/blob/master/libraries/ESP32/examples/Camera/CameraWebServer/CameraWebServer.ino).
Actual sensor timing still needs checking on the board.

Three consecutive **fresh** `CLOSED` predictions trigger the existing diagnostic
alarm state. `OPEN`, `UNKNOWN`, failed capture/upload/response, or a prediction
gap over 5 s breaks the streak. Results older than 5 s are discarded. The counter
saturates at three to avoid integer overflow during long operation. During an
outage the detector is unavailable; an OFF diagnostic is not proof of alertness.
The sketch prints alarm status; no physical buzzer/output pin is configured.

The HTTPS connection retains the original prototype's `setInsecure()` setting.
Configure trusted CA verification before production use.

## Cloudflare Quick Tunnel

Keep the server running, then in another PowerShell window:

```powershell
cloudflared tunnel --url http://localhost:8000
```

Enter the current `https://....trycloudflare.com` URL at the board's boot prompt.
Quick Tunnel URLs can change after restarting; reboot and enter the new URL.

## Automated validation

Install test dependencies in the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s . -v
```

From the repository root, use `python -m unittest discover -s eye_state_server -v`.
The suite uses a controlled classifier to test real image decoding, raw and
multipart requests, byte/pixel limits, malformed uploads, slow/chunked uploads,
concurrent bursts, health responsiveness, cancellation, and recovery. It does
not require `best.pt` or prove real model accuracy.

Run the optional actual-model probe from the workspace root with complete model
dependencies (the prepared `model-venv` reuses this machine's existing PyTorch):

```powershell
& '.\.validation_tools\model-venv\Scripts\python.exe' eye_state_server\validate_model.py --frames 2000 --burst 20 --report '.validation_tools\model-validation-soak.json'
```

It launches a temporary localhost server, checks real inference and recovery,
records latency and memory samples, and shuts down afterward. Its generated
images test execution and protocol behavior; they do not measure accuracy.

The portable client response parser also has 23 C++ constant-evaluation checks
for stalls, deadlines, chunk framing, size limits, and timer rollover. With the
Python `libclang` package available, run from the workspace root:

```powershell
python XIAO_Drowsiness_Persistent_HTTPS\tests\check_response_reader.py
```

These checks compile/evaluate the parser logic, not the complete ESP32 sketch.

## Hardware acceptance check

With the actual model and board:

1. Confirm startup reports PSRAM YES, camera 160x120, and the expected model classes.
2. Run for at least 30 minutes, including detailed/noisy and low-light scenes.
   Watch for `FB-OVF`, `EV-EOF-OVF`, watchdog resets, capture failures, or a steadily
   falling free-heap reading; heap can change while TLS caches initialize.
3. Pause the server, interrupt Wi-Fi, and restart the tunnel. Confirm retries are
   paced, no old frame is replayed, and valid predictions resume after recovery.
4. Check three CLOSED predictions trigger, OPEN clears, and UNKNOWN/network
   failures break continuity. If round trips exceed 5 s, reduce model/network
   latency before adjusting freshness limits.
5. Verify accuracy using images that match the training pipeline. This server
   classifies the whole received image; it does **not** detect or crop eyes.
   If the model was trained on cropped eyes, supply matching crops before relying
   on the predictions.

See [VALIDATION.md](VALIDATION.md) for the checks completed in this workspace and
the checks that still require the model, board, and ESP32 toolchain.
