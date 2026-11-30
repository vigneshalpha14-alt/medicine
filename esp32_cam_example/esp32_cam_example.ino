#include <WiFi.h>
#include <esp_camera.h>

const char *WIFI_SSID = "YOUR_WIFI_SSID";
const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

const int CAMERA_PIN_PWDN = 32;
const int CAMERA_PIN_RESET = -1;
const int CAMERA_PIN_XCLK = 0;
const int CAMERA_PIN_SIOD = 26;
const int CAMERA_PIN_SIOC = 27;
const int CAMERA_PIN_Y9 = 35;
const int CAMERA_PIN_Y8 = 34;
const int CAMERA_PIN_Y7 = 39;
const int CAMERA_PIN_Y6 = 36;
const int CAMERA_PIN_Y5 = 21;
const int CAMERA_PIN_Y4 = 14;
const int CAMERA_PIN_Y3 = 5;
const int CAMERA_PIN_Y2 = 4;
const int CAMERA_PIN_VSYNC = 25;
const int CAMERA_PIN_HREF = 23;
const int CAMERA_PIN_PCLK = 22;

WiFiServer server(80);

bool startCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = CAMERA_PIN_Y2;
  config.pin_d1 = CAMERA_PIN_Y3;
  config.pin_d2 = CAMERA_PIN_Y4;
  config.pin_d3 = CAMERA_PIN_Y5;
  config.pin_d4 = CAMERA_PIN_Y6;
  config.pin_d5 = CAMERA_PIN_Y7;
  config.pin_d6 = CAMERA_PIN_Y8;
  config.pin_d7 = CAMERA_PIN_Y9;
  config.pin_xclk = CAMERA_PIN_XCLK;
  config.pin_pclk = CAMERA_PIN_PCLK;
  config.pin_vsync = CAMERA_PIN_VSYNC;
  config.pin_href = CAMERA_PIN_HREF;
  config.pin_sccb_sda = CAMERA_PIN_SIOD;
  config.pin_sccb_scl = CAMERA_PIN_SIOC;
  config.pin_pwdn = CAMERA_PIN_PWDN;
  config.pin_reset = CAMERA_PIN_RESET;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_SVGA;
  config.jpeg_quality = 10;
  config.fb_count = psramFound() ? 2 : 1;

  esp_err_t result = esp_camera_init(&config);
  if (result != ESP_OK) {
    Serial.printf("Camera initialization failed: 0x%x\n", result);
    return false;
  }
  return true;
}

void sendCapture(WiFiClient &client) {
  camera_fb_t *frame = esp_camera_fb_get();
  if (!frame) {
    client.println("HTTP/1.1 503 Service Unavailable");
    client.println("Content-Type: text/plain");
    client.println("Connection: close");
    client.println();
    client.println("Camera frame capture failed.");
    return;
  }

  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: image/jpeg");
  client.print("Content-Length: ");
  client.println(frame->len);
  client.println("Connection: close");
  client.println();
  client.write(frame->buf, frame->len);
  esp_camera_fb_return(frame);
}

void sendStream(WiFiClient &client) {
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: multipart/x-mixed-replace; boundary=frame");
  client.println("Cache-Control: no-cache");
  client.println("Connection: close");
  client.println();

  while (client.connected()) {
    camera_fb_t *frame = esp_camera_fb_get();
    if (!frame) {
      delay(50);
      continue;
    }

    client.print("--frame\r\n");
    client.println("Content-Type: image/jpeg");
    client.print("Content-Length: ");
    client.println(frame->len);
    client.println();
    client.write(frame->buf, frame->len);
    client.print("\r\n");
    esp_camera_fb_return(frame);
    delay(1);
  }
}

void sendIndex(WiFiClient &client) {
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: text/plain; charset=utf-8");
  client.println("Connection: close");
  client.println();
  client.println("ESP32-CAM ready");
  client.print("IP address: ");
  client.println(WiFi.localIP());
  client.println("Capture: /capture");
  client.println("MJPEG stream: /stream");
}

void setup() {
  Serial.begin(115200);
  delay(300);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("Camera URL: http://");
  Serial.print(WiFi.localIP());
  Serial.println("/");

  if (!startCamera()) {
    Serial.println("Camera startup failed. Check wiring and board settings.");
    while (true) {
      delay(1000);
    }
  }

  server.begin();
  Serial.println("HTTP server started on port 80.");
}

void loop() {
  WiFiClient client = server.available();
  if (!client) {
    return;
  }

  client.setTimeout(3000);
  String requestLine = client.readStringUntil('\r\n');
  while (client.connected() && client.available()) {
    client.read();
  }

  if (requestLine.startsWith("GET /capture ")) {
    sendCapture(client);
  } else if (requestLine.startsWith("GET /stream ")) {
    sendStream(client);
  } else {
    sendIndex(client);
  }

  delay(1);
  client.stop();
}
