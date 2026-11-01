#include <Arduino.h>
#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>  // Compatible with both ArduinoJson 6.x and 7.x
#include <Preferences.h>  // Built-in ESP32 Non-Volatile Storage (NVS)
#include <cstring>

// ============================================================================
// HELMET VISOR DROWSINESS DETECTOR CONFIGURATION
// ============================================================================
// Fallback defaults if memory is completely empty:
#define DEFAULT_WIFI_SSID     "RJ"
#define DEFAULT_WIFI_PASSWORD "12345678"
#define DEFAULT_SERVER_URL    "http://172.27.5.221:8000/predict"

// CAMERA RESOLUTION SETTING:
// - Set to true  : Camera captures Native 96x96 eye crop directly on ESP.
// - Set to false : Camera captures wide QQVGA 160x120; server crops the eye.
#define USE_NATIVE_96X96 false

// Physical alarm indicators for helmet wearer (buzzer / vibration motor):
#define BUZZER_PIN 1   // D0 on XIAO ESP32-S3 (active buzzer or vibration motor)
#define LED_PIN    21  // Built-in yellow LED on XIAO ESP32-S3

// XIAO ESP32-S3 Sense Camera Pinout
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  10
#define SIOD_GPIO_NUM  40
#define SIOC_GPIO_NUM  39
#define Y9_GPIO_NUM    48
#define Y8_GPIO_NUM    11
#define Y7_GPIO_NUM    12
#define Y6_GPIO_NUM    14
#define Y5_GPIO_NUM    16
#define Y4_GPIO_NUM    18
#define Y3_GPIO_NUM    17
#define Y2_GPIO_NUM    15
#define VSYNC_GPIO_NUM 38
#define HREF_GPIO_NUM  47
#define PCLK_GPIO_NUM  13

// ============================================================================
// EMBEDDED BOUNDED HTTP RESPONSE PARSER (No external .h file required)
// ============================================================================
namespace bounded_http {

enum class ReadResult { OK, TIMED_OUT, INCOMPLETE, TOO_LARGE, INVALID_FRAMING };

template <size_t Capacity>
class Response {
 public:
  constexpr bool append(int byte) {
    if (used_ == Capacity) return false;
    buffer_[used_++] = static_cast<char>(byte);
    buffer_[used_] = '\0';
    return true;
  }
  constexpr const char *data() const { return buffer_; }
  constexpr size_t size() const { return used_; }
  constexpr size_t remaining() const { return Capacity - used_; }

 private:
  char buffer_[Capacity + 1] = {};
  size_t used_ = 0;
};

template <typename Stream, typename Clock, typename Idle>
class DeadlineInput {
 public:
  constexpr DeadlineInput(Stream &stream, Clock clock, Idle idle, uint32_t timeoutMs)
      : stream_(stream), clock_(clock), idle_(idle), started_(clock()), timeoutMs_(timeoutMs) {}

  constexpr int read() {
    while (static_cast<uint32_t>(clock_() - started_) < timeoutMs_) {
      if (stream_.available() > 0) {
        const int value = stream_.read();
        if (value >= 0) return value;
      } else if (!stream_.connected()) {
        error_ = ReadResult::INCOMPLETE;
        return -1;
      }
      idle_();
    }
    error_ = ReadResult::TIMED_OUT;
    return -1;
  }

  constexpr ReadResult error() const { return error_; }

 private:
  Stream &stream_;
  Clock clock_;
  Idle idle_;
  uint32_t started_;
  uint32_t timeoutMs_;
  ReadResult error_ = ReadResult::INCOMPLETE;
};

template <typename Input>
constexpr ReadResult readLine(Input &input, char *line, size_t capacity, size_t &framingBytes) {
  size_t length = 0;
  while (true) {
    const int byte = input.read();
    if (byte < 0) return input.error();
    if (++framingBytes > 4096) return ReadResult::TOO_LARGE;
    if (byte == '\r') {
      const int next = input.read();
      if (next < 0) return input.error();
      if (++framingBytes > 4096) return ReadResult::TOO_LARGE;
      if (next != '\n') return ReadResult::INVALID_FRAMING;
      line[length] = '\0';
      return ReadResult::OK;
    }
    if ((byte < 32 && byte != '\t') || byte > 126 || length + 1 >= capacity) {
      return ReadResult::INVALID_FRAMING;
    }
    line[length++] = static_cast<char>(byte);
  }
}

constexpr bool chunkLength(const char *line, size_t remaining, size_t &length) {
  length = 0;
  size_t digits = 0;
  const char *cursor = line;
  for (; *cursor; ++cursor) {
    unsigned int digit = 0;
    if (*cursor >= '0' && *cursor <= '9') digit = *cursor - '0';
    else if (*cursor >= 'a' && *cursor <= 'f') digit = *cursor - 'a' + 10;
    else if (*cursor >= 'A' && *cursor <= 'F') digit = *cursor - 'A' + 10;
    else break;
    if (length > remaining / 16 || (length == remaining / 16 && digit > remaining % 16)) return false;
    length = length * 16 + digit;
    ++digits;
  }
  if (!digits) return false;
  while (*cursor == ' ' || *cursor == '\t') ++cursor;
  return !*cursor || *cursor == ';';
}

template <size_t Capacity, typename Stream, typename Clock, typename Idle>
constexpr ReadResult readResponse(Stream &stream, Response<Capacity> &response, int contentLength,
                        bool chunked, uint32_t timeoutMs, Clock clock, Idle idle) {
  DeadlineInput<Stream, Clock, Idle> input(stream, clock, idle, timeoutMs);
  if (!chunked) {
    if (contentLength < 0) return ReadResult::INVALID_FRAMING;
    if (static_cast<size_t>(contentLength) > response.remaining()) return ReadResult::TOO_LARGE;
    for (int i = 0; i < contentLength; ++i) {
      const int byte = input.read();
      if (byte < 0) return input.error();
      if (!response.append(byte)) return ReadResult::TOO_LARGE;
    }
    return ReadResult::OK;
  }

  char line[129] = {};
  size_t framingBytes = 0;
  for (unsigned int chunks = 0; chunks < 256; ++chunks) {
    ReadResult result = readLine(input, line, sizeof(line), framingBytes);
    if (result != ReadResult::OK) return result;
    size_t length = 0;
    if (!chunkLength(line, response.remaining(), length)) return ReadResult::INVALID_FRAMING;
    if (length == 0) {
      for (unsigned int trailers = 0; trailers < 16; ++trailers) {
        result = readLine(input, line, sizeof(line), framingBytes);
        if (result != ReadResult::OK) return result;
        if (!line[0]) return ReadResult::OK;
        size_t colon = 0;
        while (line[colon] && line[colon] != ':') ++colon;
        if (!line[colon] || !colon || line[0] == ' ' || line[0] == '\t') return ReadResult::INVALID_FRAMING;
      }
      return ReadResult::TOO_LARGE;
    }
    for (size_t i = 0; i < length; ++i) {
      const int byte = input.read();
      if (byte < 0) return input.error();
      if (!response.append(byte)) return ReadResult::TOO_LARGE;
    }
    const int cr = input.read();
    if (cr < 0) return input.error();
    const int lf = input.read();
    if (lf < 0) return input.error();
    framingBytes += 2;
    if (framingBytes > 4096) return ReadResult::TOO_LARGE;
    if (cr != '\r' || lf != '\n') return ReadResult::INVALID_FRAMING;
  }
  return ReadResult::TOO_LARGE;
}

}  // namespace bounded_http

// ============================================================================
// APPLICATION STATE & TIMINGS
// ============================================================================
Preferences preferences;

String SERVER_URL = DEFAULT_SERVER_URL;
String WIFI_SSID = DEFAULT_WIFI_SSID;
String WIFI_PASSWORD = DEFAULT_WIFI_PASSWORD;
const char *DEVICE_ID = "xiao_visor_1";

const int BUFFER_SIZE = 7;
const int REQUIRED_CLOSED_STREAK = 3;
const unsigned long MAX_FRAME_GAP_MS = 5000;
const unsigned long MAX_PREDICTION_AGE_MS = 5000;
const unsigned long FRAME_INTERVAL_MS = 50; // Low-latency 50ms rest interval
const unsigned long MAX_RETRY_MS = 3000;
const unsigned long CAMERA_RETRY_MS = 3000;
const size_t MAX_FRAME_BYTES = 32 * 1024;
const size_t MAX_RESPONSE_BYTES = 1024;
const unsigned long MAX_RESPONSE_READ_MS = 1500;

using BoundedResponse = bounded_http::Response<MAX_RESPONSE_BYTES>;
bool readPredictionResponse(BoundedResponse &response, unsigned long capturedAt);

enum EyeState : uint8_t { EYE_UNKNOWN, EYE_OPEN, EYE_CLOSED };
void processEyePrediction(EyeState state);
void setAlarm(bool active);

EyeState eyeBuffer[BUFFER_SIZE] = {};
int bufferIndex = 0;
int validFrameCount = 0;
int consecutiveClosedFrames = 0;
unsigned long lastPredictionTime = 0;
bool drowsyLatched = false;
bool cameraReady = false;
uint8_t captureFailures = 0;
uint8_t requestFailures = 0;
unsigned long lastAttemptFinished = 0;
unsigned long nextAttemptDelay = FRAME_INTERVAL_MS;
unsigned long serverRetryDelay = 0;
unsigned long lastCameraAttempt = 0;
unsigned long totalFrames = 0;
unsigned long totalSuccess = 0;
unsigned long lastDashboardPrint = 0;
const unsigned long DASHBOARD_INTERVAL_MS = 500;

WiFiClient plainClient;
WiFiClientSecure secureClient;
HTTPClient http;
bool httpSessionReady = false;

class CameraFrame {
 public:
  explicit CameraFrame(camera_fb_t *frame) : frame_(frame) {}
  ~CameraFrame() { release(); }
  CameraFrame(const CameraFrame &) = delete;
  CameraFrame &operator=(const CameraFrame &) = delete;
  camera_fb_t *get() const { return frame_; }
  void release() {
    if (frame_) {
      esp_camera_fb_return(frame_);
      frame_ = nullptr;
    }
  }

 private:
  camera_fb_t *frame_;
};

void setAlarm(bool active) {
  digitalWrite(BUZZER_PIN, active ? HIGH : LOW);
  digitalWrite(LED_PIN, active ? LOW : HIGH);
}

// ----------------------------------------------------------------------------
// INTERACTIVE PROMPT FOR CREDENTIALS & URL (SAVED TO FLASH VIA PREFERENCES)
// ----------------------------------------------------------------------------
String promptUserString(const char *label, const String &currentVal, bool isPassword = false) {
  // Clear any residual serial input
  while (Serial.available() > 0) Serial.read();

  Serial.println();
  Serial.print("➤ ");
  Serial.print(label);
  if (currentVal.length() > 0) {
    Serial.print(" [Press ENTER to keep: ");
    if (isPassword) {
      Serial.print("********");
    } else {
      Serial.print(currentVal);
    }
    Serial.print("]");
  }
  Serial.print(": ");

  String input = "";
  while (true) {
    if (Serial.available() > 0) {
      char c = (char)Serial.read();
      if (c == '\r') continue; // Ignore CR
      if (c == '\n') {
        input.trim();
        Serial.println();
        if (input.length() == 0 && currentVal.length() > 0) {
          return currentVal;
        }
        if (input.length() > 0 || isPassword) {
          return input;
        }
        // If empty and no default, prompt again
        Serial.print("➤ ");
        Serial.print(label);
        Serial.print(": ");
      } else {
        input += c;
        if (!isPassword) {
          Serial.print(c); // Echo characters
        } else {
          Serial.print('*');
        }
      }
    }
    delay(10);
  }
}

void loadSettings() {
  preferences.begin("drowsy_cfg", false);
  SERVER_URL = preferences.getString("url", DEFAULT_SERVER_URL);
  if (SERVER_URL.indexOf("YOUR_CLOUDFLARE_URL") != -1 || SERVER_URL.length() == 0) {
    SERVER_URL = DEFAULT_SERVER_URL;
  }

  // Set credentials to default ("RJ" / "12345678")
  WIFI_SSID = DEFAULT_WIFI_SSID;
  WIFI_PASSWORD = DEFAULT_WIFI_PASSWORD;

  // Persist to NVS flash memory
  preferences.putString("url", SERVER_URL);
  preferences.putString("ssid", WIFI_SSID);
  preferences.putString("pass", WIFI_PASSWORD);
  preferences.end();
}

void configureSettings() {
  preferences.begin("drowsy_cfg", false);
  SERVER_URL = preferences.getString("url", DEFAULT_SERVER_URL);
  WIFI_SSID = preferences.getString("ssid", DEFAULT_WIFI_SSID);
  WIFI_PASSWORD = preferences.getString("pass", DEFAULT_WIFI_PASSWORD);

  Serial.println("\n╔═══════════════════════════════════════════════════════════════╗");
  Serial.println("║             INTERACTIVE DEVICE CONFIGURATION                  ║");
  Serial.println("║ Enter your details below. Press ENTER to keep current values. ║");
  Serial.println("╚═══════════════════════════════════════════════════════════════╝");

  // 1. Prompt for Cloudflare / Server URL
  while (true) {
    String url = promptUserString("Enter Server / Cloudflare URL", SERVER_URL);
    url.trim();
    while (url.endsWith("/")) url.remove(url.length() - 1);
    if (!url.startsWith("http://") && !url.startsWith("https://")) {
      Serial.println("\n[!] Error: URL must start with https:// or http://. Please re-enter.");
      continue;
    }
    if (!url.endsWith("/predict")) {
      url += "/predict";
    }
    SERVER_URL = url;
    break;
  }
  Serial.print("✔ Server URL set to: ");
  Serial.println(SERVER_URL);

  // 2. Prompt for Wi-Fi SSID
  WIFI_SSID = promptUserString("Enter Wi-Fi SSID", WIFI_SSID);
  Serial.print("✔ Wi-Fi SSID set to: ");
  Serial.println(WIFI_SSID);

  // 3. Prompt for Wi-Fi Password
  WIFI_PASSWORD = promptUserString("Enter Wi-Fi Password (leave blank for open network)", WIFI_PASSWORD, true);
  Serial.println("✔ Wi-Fi Password set.");

  // Save updated settings to NVS Flash memory
  preferences.putString("url", SERVER_URL);
  preferences.putString("ssid", WIFI_SSID);
  preferences.putString("pass", WIFI_PASSWORD);
  preferences.end();

  Serial.println("\n[OK] Configuration saved to persistent flash memory!\n");
}

bool connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  // Lower TX power to 15dBm to avoid peak current spikes / voltage sag on battery
  WiFi.setTxPower(WIFI_POWER_15dBm);
  WiFi.begin(WIFI_SSID.c_str(), WIFI_PASSWORD.c_str());
  Serial.print("Connecting to Wi-Fi '");
  Serial.print(WIFI_SSID);
  Serial.print("'");
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 15000) {
    // Blink LED slowly while searching for Wi-Fi (visual feedback on battery)
    digitalWrite(LED_PIN, (millis() / 250) % 2 == 0 ? LOW : HIGH);
    delay(100);
    Serial.print('.');
  }
  Serial.println();
  if (WiFi.status() != WL_CONNECTED) {
    digitalWrite(LED_PIN, HIGH); // Turn off LED
    Serial.println("[!] Wi-Fi connection failed.");
    WiFi.disconnect();
    return false;
  }
  // Connected! 3 fast blinks confirm Wi-Fi connection on battery
  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_PIN, LOW); delay(100);
    digitalWrite(LED_PIN, HIGH); delay(100);
  }
  Serial.print("✔ ESP32 Connected! Local IP: ");
  Serial.println(WiFi.localIP());
  return true;
}

void closeHttpSession() {
  if (SERVER_URL.startsWith("https://")) {
    secureClient.stop();
  } else {
    plainClient.stop();
  }
  http.end();
  httpSessionReady = false;
}

bool ensureHttpSession() {
  if (WiFi.status() != WL_CONNECTED) return false;
  if (httpSessionReady) return true;

  http.setConnectTimeout(4000);
  http.setTimeout(5000);
  http.setReuse(true);
  http.setAcceptEncoding("identity");

  bool beginOk = false;
  if (SERVER_URL.startsWith("https://")) {
    secureClient.setInsecure();
    secureClient.setHandshakeTimeout(4);
    beginOk = http.begin(secureClient, SERVER_URL);
  } else {
    beginOk = http.begin(plainClient, SERVER_URL);
  }

  if (!beginOk) {
    Serial.println("HTTP session setup failed.");
    return false;
  }
  const char *responseHeaders[] = {"Retry-After", "Transfer-Encoding", "Content-Encoding"};
  http.collectHeaders(responseHeaders, 3);
  httpSessionReady = true;
  return true;
}

bool readPredictionResponse(BoundedResponse &response, unsigned long capturedAt) {
  const unsigned long age = millis() - capturedAt;
  if (age >= MAX_PREDICTION_AGE_MS) return false;
  unsigned long budget = MAX_PREDICTION_AGE_MS - age;
  if (budget > MAX_RESPONSE_READ_MS) budget = MAX_RESPONSE_READ_MS;

  String encoding = http.header("Content-Encoding");
  encoding.trim();
  if (encoding.length() && !encoding.equalsIgnoreCase("identity")) return false;
  String transfer = http.header("Transfer-Encoding");
  transfer.trim();
  const bool chunked = transfer.equalsIgnoreCase("chunked");
  if (transfer.length() && !chunked && !transfer.equalsIgnoreCase("identity")) return false;

  auto *stream = http.getStreamPtr();
  if (!stream) return false;
  const bounded_http::ReadResult result = bounded_http::readResponse(
      *stream, response, http.getSize(), chunked, static_cast<uint32_t>(budget),
      []() -> uint32_t { return static_cast<uint32_t>(millis()); },
      []() { delay(1); });
  if (result != bounded_http::ReadResult::OK) {
    Serial.printf("Response read error (%u).\n", static_cast<unsigned int>(result));
    return false;
  }
  http.end();
  httpSessionReady = false;
  return response.size() > 0;
}

bool initializeCamera() {
  const bool hasPSRAM = psramFound();
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000; // 20 MHz XCLK for low-latency readout
  config.pixel_format = PIXFORMAT_JPEG;
#if USE_NATIVE_96X96
  config.frame_size = FRAMESIZE_96X96;
#else
  config.frame_size = hasPSRAM ? FRAMESIZE_VGA : FRAMESIZE_QVGA;
#endif
  config.jpeg_quality = 15;
  config.fb_count = 1;
  config.grab_mode = CAMERA_GRAB_LATEST;
  config.fb_location = hasPSRAM ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;

  Serial.printf("PSRAM: %s | Free heap: %u bytes\n", hasPSRAM ? "YES" : "NO", ESP.getFreeHeap());
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera initialization failed: 0x%x\n", err);
    return false;
  }
  sensor_t *sensor = esp_camera_sensor_get();
#if USE_NATIVE_96X96
  if (!sensor || sensor->set_framesize(sensor, FRAMESIZE_96X96) != 0) {
    Serial.println("Could not set camera to 96x96 resolution.");
    esp_camera_deinit();
    return false;
  }
  Serial.println("Camera ready: Native 96x96 eye crop, CAMERA_GRAB_LATEST, 20 MHz XCLK.");
#else
  if (!sensor || sensor->set_framesize(sensor, FRAMESIZE_QQVGA) != 0) {
    Serial.println("Could not set camera to QQVGA resolution.");
    esp_camera_deinit();
    return false;
  }
  Serial.println("Camera ready: QQVGA 160x120 (server crops eye), CAMERA_GRAB_LATEST, 20 MHz XCLK.");
#endif

  if (sensor && sensor->id.PID == OV3660_PID) {
    sensor->set_vflip(sensor, 1);
    sensor->set_brightness(sensor, 1);
    sensor->set_saturation(sensor, -2);
  }
  captureFailures = 0;
  return true;
}

void resetDetectionState() {
  for (int i = 0; i < BUFFER_SIZE; ++i) eyeBuffer[i] = EYE_UNKNOWN;
  bufferIndex = 0;
  validFrameCount = 0;
  consecutiveClosedFrames = 0;
  lastPredictionTime = 0;
  if (drowsyLatched) {
    Serial.println("Alert reset | Alarm: OFF");
    setAlarm(false);
  }
  drowsyLatched = false;
}

void processEyePrediction(EyeState state) {
  const unsigned long now = millis();
  if (state == EYE_UNKNOWN) {
    consecutiveClosedFrames = 0;
    if (drowsyLatched) {
      drowsyLatched = false;
      setAlarm(false);
      Serial.println("[ALERT OFF] Detection uncertain — alarm cleared.");
    }
    return;
  }

  if (lastPredictionTime != 0 && (now - lastPredictionTime) > MAX_FRAME_GAP_MS) {
    resetDetectionState();
  }
  lastPredictionTime = now;

  eyeBuffer[bufferIndex] = state;
  bufferIndex = (bufferIndex + 1) % BUFFER_SIZE;
  if (validFrameCount < BUFFER_SIZE) ++validFrameCount;

  if (state == EYE_CLOSED) {
    if (consecutiveClosedFrames < REQUIRED_CLOSED_STREAK) ++consecutiveClosedFrames;
  } else {
    consecutiveClosedFrames = 0;
  }

  const bool drowsy = (consecutiveClosedFrames >= REQUIRED_CLOSED_STREAK);
  if (drowsy && !drowsyLatched) {
    Serial.println();
    Serial.println("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
    Serial.println("!!!   WARNING: USER IS DROWSY — EYES CLOSED!   !!!");
    Serial.println("!!!   ALARM ACTIVATED — WAKE UP!                !!!");
    Serial.println("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
    Serial.println();
    setAlarm(true);
  } else if (!drowsy && drowsyLatched) {
    Serial.println();
    Serial.println("---------------------------------------------------");
    Serial.println("  OK: User is AWAKE — Eyes open. Alarm cleared.");
    Serial.println("---------------------------------------------------");
    Serial.println();
    setAlarm(false);
  }
  drowsyLatched = drowsy;

  // Visual heartbeat when awake: a brief 20ms pulse confirms active readings on battery
  if (!drowsyLatched) {
    digitalWrite(LED_PIN, LOW);
    delay(20);
    digitalWrite(LED_PIN, HIGH);
  }
}

void getHistoryString(char *buf, size_t bufSize) {
  size_t pos = 0;
  int count = validFrameCount < BUFFER_SIZE ? validFrameCount : BUFFER_SIZE;
  int startIdx = (bufferIndex - count + BUFFER_SIZE) % BUFFER_SIZE;
  for (int i = 0; i < count && pos + 3 < bufSize; ++i) {
    int idx = (startIdx + i) % BUFFER_SIZE;
    if (i > 0) buf[pos++] = ' ';
    switch (eyeBuffer[idx]) {
      case EYE_OPEN:    buf[pos++] = 'O'; break;
      case EYE_CLOSED:  buf[pos++] = 'C'; break;
      default:          buf[pos++] = '?'; break;
    }
  }
  buf[pos] = '\0';
}

void printDashboard(unsigned long latencyMs) {
  unsigned long uptime = millis() / 1000;
  unsigned int hrs = uptime / 3600;
  unsigned int mins = (uptime % 3600) / 60;
  unsigned int secs = uptime % 60;

  char history[BUFFER_SIZE * 2 + 1];
  getHistoryString(history, sizeof(history));

  Serial.println("╔═══════════════════════════════════════════════════╗");
  if (drowsyLatched) {
    Serial.println("║  ██████  DROWSY — USER IS NOT ALERT  ██████       ║");
    Serial.println("║  STATUS: *** DROWSY *** — ALARM ACTIVE            ║");
  } else {
    Serial.println("║  ✓  USER IS AWAKE AND ALERT                       ║");
    Serial.println("║  STATUS: AWAKE — All clear                        ║");
  }
  Serial.printf( "║  Eye State : %-8s  |  Confidence Streak: %d/%d   ║\n",
    (validFrameCount > 0)
      ? (eyeBuffer[(bufferIndex - 1 + BUFFER_SIZE) % BUFFER_SIZE] == EYE_CLOSED ? "CLOSED"
        : eyeBuffer[(bufferIndex - 1 + BUFFER_SIZE) % BUFFER_SIZE] == EYE_OPEN ? "OPEN"
        : "UNKNOWN")
      : "N/A",
    consecutiveClosedFrames, REQUIRED_CLOSED_STREAK);
  Serial.printf( "║  History   : [%-14s]                        ║\n", history);
  Serial.printf( "║  Latency   : %3lu ms     |  Frames: %lu/%lu          \n",
    latencyMs, totalSuccess, totalFrames);
  Serial.printf( "║  Uptime    : %02u:%02u:%02u    |  Heap: %u bytes       \n",
    hrs, mins, secs, ESP.getFreeHeap());
  Serial.println("╚═══════════════════════════════════════════════════╝");
}

void recordCaptureFailure() {
  if (++captureFailures >= 3) {
    Serial.println("Repeated camera capture failures; restarting camera.");
    esp_camera_deinit();
    cameraReady = false;
    lastCameraAttempt = millis();
  }
}

bool sendFrameToServer() {
  serverRetryDelay = 0;
  ++totalFrames;
  if (WiFi.status() != WL_CONNECTED) {
    closeHttpSession();
    WiFi.reconnect();
    return false;
  }
  if (!ensureHttpSession()) return false;

  const unsigned long capturedAt = millis();
  CameraFrame frame(esp_camera_fb_get());
  camera_fb_t *fb = frame.get();
  if (!fb || !fb->buf || fb->format != PIXFORMAT_JPEG || fb->len < 4 ||
      fb->len > MAX_FRAME_BYTES || fb->buf[0] != 0xff || fb->buf[1] != 0xd8) {
    Serial.println("Invalid/corrupt JPEG; discarding frame.");
    frame.release();
    recordCaptureFailure();
    return false;
  }
  captureFailures = 0;

  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Device-ID", DEVICE_ID);
  http.addHeader("Accept", "application/json");

  const unsigned long requestStart = millis();
  const int status = http.POST(fb->buf, fb->len);
  frame.release();

  if (status <= 0) {
    Serial.printf("HTTP post failed: %s\n", HTTPClient::errorToString(status).c_str());
    return false;
  }

  const long retrySeconds = http.header("Retry-After").toInt();
  if (retrySeconds > 0) serverRetryDelay = (unsigned long)(retrySeconds > 4 ? 4 : retrySeconds) * 1000UL;

  if (status != HTTP_CODE_OK) {
    Serial.printf("HTTP %d; server busy/error.\n", status);
    return false;
  }

  if (http.getSize() > (int)MAX_RESPONSE_BYTES) return false;

  BoundedResponse response;
  if (!readPredictionResponse(response, capturedAt)) {
    return false;
  }

#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonDocument document;
  const DeserializationError error = deserializeJson(document, response.data(), response.size());
  if (error || !document["eye_state"].is<JsonString>()) {
    Serial.println("JSON parse error.");
    return false;
  }
  const char *state = document["eye_state"].as<const char *>();
#else
  StaticJsonDocument<1024> document;
  const DeserializationError error = deserializeJson(document, response.data(), response.size());
  if (error || !document["eye_state"].is<const char *>()) {
    Serial.println("JSON parse error.");
    return false;
  }
  const char *state = document["eye_state"].as<const char *>();
#endif

  EyeState eyeState;
  if (strcmp(state, "OPEN") == 0) eyeState = EYE_OPEN;
  else if (strcmp(state, "CLOSED") == 0) eyeState = EYE_CLOSED;
  else eyeState = EYE_UNKNOWN;

  const unsigned long latencyMs = millis() - requestStart;
  ++totalSuccess;
  processEyePrediction(eyeState);

  if (millis() - lastDashboardPrint >= DASHBOARD_INTERVAL_MS) {
    lastDashboardPrint = millis();
    printDashboard(latencyMs);
  }
  return true;
}

void setup() {
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  setAlarm(false);

  Serial.begin(115200);
#if ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxTimeoutMs(0); // CRITICAL FOR BATTERY: Do not hang/freeze on Serial when USB host is disconnected
#endif

  // Brief check for Serial Monitor (max 500ms so battery boots immediately)
  unsigned long startWait = millis();
  while (!Serial && (millis() - startWait < 500)) {
    delay(10);
  }

  Serial.println("\n=== Helmet Visor Drowsiness Detection System ===");

  resetDetectionState();

  // Load configured settings (defaults: Wi-Fi "RJ" and password "12345678")
  loadSettings();

  Serial.println("\n--- Active Configuration ---");
  Serial.print("Server URL : "); Serial.println(SERVER_URL);
  Serial.print("Wi-Fi SSID : "); Serial.println(WIFI_SSID);
  Serial.println("----------------------------");

  // Allow interactive setup ONLY if actively connected to a computer Serial Monitor
  if (Serial) {
    Serial.println("Auto-connecting to Wi-Fi in 1 second... (Press any key for manual setup)");
    unsigned long promptStart = millis();
    bool enterManualConfig = false;
    while (millis() - promptStart < 1000) {
      if (Serial.available()) {
        while (Serial.available()) Serial.read(); // flush buffer
        enterManualConfig = true;
        break;
      }
      delay(50);
    }
    if (enterManualConfig) {
      configureSettings();
    }
  }

  // Connect to Wi-Fi; on battery, automatically retry instead of locking in Serial prompt
  while (!connectWiFi()) {
    Serial.println("\n[!] Could not connect to Wi-Fi.");
    if (Serial) {
      Serial.println("Let's re-enter your details:");
      configureSettings();
    } else {
      // 5 rapid flashes on battery to indicate Wi-Fi retry
      for (int i = 0; i < 5; i++) {
        digitalWrite(LED_PIN, LOW); delay(80);
        digitalWrite(LED_PIN, HIGH); delay(80);
      }
      delay(2000);
    }
  }

  cameraReady = initializeCamera();
  lastCameraAttempt = millis();
  lastAttemptFinished = millis();
}

void loop() {
  if (!cameraReady) {
    if (millis() - lastCameraAttempt >= CAMERA_RETRY_MS) {
      lastCameraAttempt = millis();
      cameraReady = initializeCamera();
    }
    delay(10);
    return;
  }

  if (millis() - lastAttemptFinished < nextAttemptDelay) {
    delay(5);
    return;
  }

  if (sendFrameToServer()) {
    requestFailures = 0;
    nextAttemptDelay = FRAME_INTERVAL_MS;
  } else {
    closeHttpSession();
    if (requestFailures < 4) ++requestFailures;
    unsigned long backoff = 200UL << (requestFailures - 1);
    if (serverRetryDelay > backoff) backoff = serverRetryDelay;
    nextAttemptDelay = backoff;
  }

  if (lastPredictionTime != 0 && (millis() - lastPredictionTime > MAX_FRAME_GAP_MS)) {
    resetDetectionState();
  }

  lastAttemptFinished = millis();
}
