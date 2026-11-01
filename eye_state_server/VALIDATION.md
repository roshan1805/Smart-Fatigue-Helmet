# Frame handling review and validation

Validated on 28 October 2026. The server, ESP32 sketch, and supplied trained
checkpoint were reviewed. The actual-model checks below exercise processing and
HTTP behavior using synthetic images; they do not measure classification accuracy.

## Recovered model

`C:\Users\HP\Downloads\ABC (2)\best` was an extracted PyTorch archive. All 251
referenced tensor storage files were present with matching byte sizes. Its 257
records were repacked unchanged into `eye_state_server/best.pt` and compared
byte-for-byte against the source records. The source folder was left unchanged.
The rebuilt archive loaded and ran inference successfully.

- Model: YOLO11n classification variant, Ultralytics 8.4.175.
- Training input size: 96; classes: `{0: closed, 1: open}`.
- Archive SHA-256: `eda58a7480112d959feaa92f88f8cc668bc5726d79785dafc9eba340af8737c4`.
- `requirements.txt` pins Ultralytics to the checkpoint's version.

## Findings and changes

| Finding | Change |
| --- | --- |
| Synchronous YOLO prediction and RGB decoding inside an async endpoint blocked other requests. Waiting connections could accumulate. | Decode/infer on one dedicated worker; reject excess frames before reading/parsing them; keep health asynchronous. |
| Upload size was checked after an unrestricted read, with no decoded-pixel or total upload-time limit. | Bound reception before multipart parsing, limit compressed bytes and pixels, and expire slow uploads. |
| Early validation failures could bypass file cleanup. | Multipart and decoded-image context managers close resources on failure and success. |
| Client allocated multipart metadata and a full JPEG copy for every request. | Upload the owned camera JPEG directly and release it once on every exit path. |
| Queued camera frames could be stale after network delays. | Drop the queued frame before acquiring a new one; reject late predictions. |
| Camera receive headroom/rate could be insufficient for detailed or noisy JPEGs. Exact overflow logs were unavailable. | Reserve a larger receive buffer, keep QQVGA output, lower XCLK to 10 MHz, and retain one noncontinuous frame buffer. Hardware confirmation remains necessary. |
| Responses could grow the heap; string searching did not validate JSON. A fixed sink alone did not prevent HTTPClient waiting indefinitely for a stalled body. | Fixed 1024-byte buffer, explicit deadline-bounded Content-Length/chunked reader, bounded framing, structured JSON validation, and device-ID matching. |
| Actual-model testing exposed Ultralytics replacing Pillow's opener and trying an optional HEIF plugin on corrupt JPEGs, producing 500 responses. | Bind the standard Pillow decoder before model startup and disable automatic dependency installation. Corrupt images return 400 without plugin installation. |
| Requests had no rest interval/backoff, and several early failure paths retained temporal state. | Rest after success, exponential retry delays with jitter, and consistent detection/socket cleanup after failure. |
| CLOSED count could eventually overflow; history used repeated String allocations. | Saturate the count at three and store history as enum values. |
| Failed camera initialization left the device permanently idle. | Retry initialization and restart the camera after repeated capture failures. |

## Server regression checks

**37 tests passed**, including eight real loopback HTTP tests covering both
Uvicorn h11 and httptools. Coverage includes raw/multipart requests, repeated
keep-alive uploads, concurrent bursts, health responsiveness, cancellation while
native inference continues, byte/pixel limits, corrupt/truncated images,
decompression bombs, malformed lengths, slow/chunked uploads, and recovery.
The regression classifier is controlled; model execution is tested separately.

Wire tests caught a Windows TCP reset when rejection forcibly closed a connection
during an upload. Rejections now let Uvicorn discard the unread body using HTTP
framing, so retry/error responses arrive reliably. Stalled upload timeouts close
their connection.

The isolated regression environment passed `pip check` with FastAPI 0.162.0,
Starlette 1.10.0, Uvicorn 0.54.0, Pillow 12.3.0, python-multipart 0.0.32,
AnyIO 4.15.1, HTTPX 0.28.1, and httptools 0.9.0. The pre-existing machine-wide
FastAPI 0.110.0 / Starlette 1.9.0 installation was incompatible and was left
untouched. Use a fresh production environment as described in the README.

From the workspace root:

```powershell
& '.\.validation_tools\server-venv\Scripts\python.exe' -m unittest discover -s eye_state_server -v
```

## Actual-model HTTP and sustained processing

The recovered checkpoint passed a separate probe through a temporary localhost
Uvicorn server, using Ultralytics 8.4.175 and PyTorch 2.13.0+cpu. The probe reused
the host's installed PyTorch through `.validation_tools/model-venv`; it is separate
from the isolated regression environment. Inherited unrelated protobuf dependency
conflicts in host packages were not changed.

The final run completed **2,000 sequential frames**, raw/multipart checks, malformed
and oversized-frame recovery, a 20-request burst, and post-burst recovery. It
made 2,017 real model calls, with a peak of **one concurrent call**. After the
sequential run, the server reported no backlog. The process shut down cleanly.

| Observation | Result |
| --- | --- |
| Median localhost round trip | 11.293 ms |
| 95th percentile localhost round trip | 15.276 ms |
| Maximum localhost round trip | 89.889 ms |
| Median reported model inference | 4.285 ms |
| 20-request burst | 8 accepted, 12 busy responses with Retry-After |
| Health during burst | 150.008 ms; busy state observed |
| Total probe time including startup/shutdown | 30.439 s |

During sequential processing, RSS grew from 367,112,192 bytes after warmup to
about 370 MB, then fluctuated within a small range over the later samples. It was
370,384,896 bytes at frame 2,000 and 372,674,560 bytes after the burst. This is an
observed short-run plateau, not proof that a long-running deployment cannot leak.
Localhost timings exclude ESP32 capture, Wi-Fi, TLS, and Cloudflare latency.

Detailed results: [model-validation-soak.json](../.validation_tools/model-validation-soak.json).

```powershell
& '.\.validation_tools\model-venv\Scripts\python.exe' eye_state_server\validate_model.py --frames 2000 --burst 20 --report '.validation_tools\model-validation-soak.json'
```

The probe disables Ultralytics synchronization and automatic installs. Its
synthetic images have no ground-truth eye labels; their predicted states must not
be used to infer model accuracy.

## Client response-reader checks

**23 C++ constant-evaluation simulations passed** against the actual portable
`BoundedHttpResponse.h`, using Python libclang's frontend. Cases cover fixed and
chunked bodies, partial/stalled connections, trickled bytes, failed reads despite
available data, timer rollover, exact/oversized bodies, malformed/huge chunk sizes,
extensions/trailers, framing/count limits, and preserving the next message boundary.

```powershell
python XIAO_Drowsiness_Persistent_HTTPS\tests\check_response_reader.py
```

The response-body deadline is the smaller of two seconds and the remaining
five-second frame freshness budget. Connect, TLS handshake, and HTTP headers
still use HTTPClient's existing configured timeouts. Successful reads complete
HTTPClient's lifecycle and preserve permitted keep-alive connections; failures
stop TLS before cleanup.

These tests evaluate the parser at compile time. They do not build the entire
sketch, execute the ESP32 TLS adapter, or test a physical camera.

## Remaining board and accuracy validation

**The full firmware has not been compiled or flashed here.** A portable Arduino
CLI is available, but the ESP32 core/compiler is not installed. Board-index
downloads were too slow to finish setup; the official Windows ESP32 3.3.2 package
dependencies total approximately 1.58 GiB. No serial COM port was visible during
the device check. API usage was reviewed against Espressif headers/examples.

For a machine with Arduino CLI and network access, compile from the workspace root:

```powershell
arduino-cli core update-index --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core install esp32:esp32@3.3.2 --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli lib install ArduinoJson@6.21.5
arduino-cli compile --fqbn 'esp32:esp32:XIAO_ESP32S3:PSRAM=opi,CDCOnBoot=default' .\XIAO_Drowsiness_Persistent_HTTPS
```

Run the README's hardware acceptance check with the board and real labelled eye
images before calling the complete system validated. The server classifies the
whole supplied image and does not detect/crop eyes. The sketch's alarm remains a
serial diagnostic, and HTTPS certificate verification remains disabled as in
the original prototype.
