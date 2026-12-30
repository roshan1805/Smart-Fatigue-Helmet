# Smart Fatigue Helmet

A wearable, camera-assisted driver fatigue and drowsiness detection system combining an embedded **Seeed Studio XIAO ESP32-S3 Sense** visor client with a **FastAPI YOLO11n** classification server.

---

## System Overview

The system actively monitors driver alertness by evaluating eye state over time:
1. **Helmet-Mounted Camera:** The XIAO ESP32-S3 Sense captures low-latency JPEG frames of the driver's eye region through an optical line-of-sight visor mount.
2. **Persistent HTTP Streaming:** Frames are transmitted over Wi-Fi to a local or cloud-tunneled prediction server.
3. **Server-Side AI Inference:** A Python FastAPI service uses OpenCV Haar cascades to isolate and crop the eye region before passing it to a trained **YOLO11n** classification model (trained on $96 \times 96$ eye images).
4. **Temporal Decision Logic:** To prevent false alarms from natural blinking (100–150 ms), the firmware requires **3 consecutive CLOSED predictions** ($\approx 250$ ms) before latching into an alarm state.
5. **Tactile & Audible Alert:** An L9110 motor driver triggers an ERM vibration motor against the driver's forehead and sounds an active piezo buzzer to wake the driver.

---

## Repository Structure

```
Smart-Fatigue-Helmet/
├── eye_state_server/                 # Python FastAPI prediction backend
│   ├── main.py                       # ASGI app with FrameAdmissionMiddleware & Haar crop
│   ├── best.pt                       # Pretrained YOLO11n eye classification model (open/closed)
│   ├── requirements.txt              # Production Python dependencies
│   ├── requirements-dev.txt          # Development dependencies
│   ├── test_main.py                  # Server regression test suite (37 tests)
│   └── test_transport.py             # Wire protocol & transport tests
├── XIAO_Drowsiness_Persistent_HTTPS/ # ESP32 firmware (Arduino IDE)
│   ├── XIAO_Drowsiness_Persistent_HTTPS/
│   │   └── XIAO_Drowsiness_Persistent_HTTPS.ino # Firmware source code
│   ├── BoundedHttpResponse.h         # Zero-allocation bounded HTTP response parser
│   └── tests/                        # C++ constant-evaluation unit tests
├── setup_local_env.ps1               # Automated environment setup script
└── README.md                         # Project documentation
```

---

## Getting Started

### 1. Server Setup (Python 3.11+)

Navigate to the `eye_state_server` directory:

```bash
cd eye_state_server

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate       # On Windows: .\.venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Run server with Uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1 --limit-concurrency 16
```

Verify server status:
```bash
curl http://127.0.0.1:8000/health
# Response: {"status":"ok","model_loaded":true,"busy":false,"max_image_bytes":262144}
```

### 2. ESP32 Firmware Setup

1. Open `XIAO_Drowsiness_Persistent_HTTPS/XIAO_Drowsiness_Persistent_HTTPS/XIAO_Drowsiness_Persistent_HTTPS.ino` in **Arduino IDE**.
2. Install the **esp32** board package (by Espressif Systems, version 2.x or 3.x) and **ArduinoJson** (6.21.5 or 7.x).
3. Board Configuration:
   - **Board:** `XIAO_ESP32S3`
   - **PSRAM:** `OPI PSRAM`
   - **USB CDC On Boot:** `Enabled`
4. Set your Wi-Fi SSID, Password, and Server IP in the sketch definitions or configure them upon first boot via the interactive Serial Monitor (115200 baud).
5. Attach the external U.FL antenna and upload the firmware.

---

## Hardware Specifications

- **Microcontroller:** Seeed Studio XIAO ESP32-S3 Sense (Xtensa Dual-Core LX7 @ 240 MHz, 8 MB PSRAM)
- **Camera Sensor:** OV2640 / OV3660 DVP Camera (QQVGA 160×120 output)
- **Actuators:**
  - L9110 Motor Driver Module
  - Eccentric Rotating Mass (ERM) Vibration Motor
  - Active Piezo Buzzer (Pin D0 / GPIO 1)
  - Status LED (Pin GPIO 21)
- **Power Supply:** 3.7V–5V LiPo / Battery pack with regulated 3.3V buck converter

---

## Model Benchmark & Validation

| Metric | Measured Value |
| :--- | :--- |
| **Test Set Size** | 6,991 images (3,450 closed, 3,541 open) |
| **Classification Accuracy** | **99.50%** |
| **Closed Eye Precision / Recall** | **99.4% / 99.6%** |
| **Model Inference Latency** | **4.29 ms** (CPU) |
| **End-to-End Response Time** | $\approx 11.29$ ms (localhost) / $\approx 15$ ms (Wi-Fi LAN) |
| **Soak Test Reliability** | 2,000 / 2,000 successful requests (100%) |

---

## Authors

- **Abeed Rahmam **
- **Eldho Binu**
- **Deon Johny**
- **Roshan Johnson** (@roshan1805)

Department of Electronics and Communication Engineering  
Viswajyothi College of Engineering and Technology, Vazhakulam  
APJ Abdul Kalam Technological University
