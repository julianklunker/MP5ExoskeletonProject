// ExoBridge (Arduino Due, library due_can)
// Reads the ankle potentiometer on A1 and passes CAN frames between the PC (USB) and the CyberGear.
//   to PC:    "<count>" pot 0..4095 at 100 Hz | "r <id> <dlc> <data>" CAN frame | "# ..." info | "! ..." error
//   from PC:  "t <id> <data>" CAN frame | "w <motor> <host> <ms>" watchdog | "p" ping
// Watchdog: if no line comes from the PC for <ms>, the motor gets a stop frame.

#include <due_can.h>

const char* FW_VERSION = "ExoBridge v4";
const int POT_PIN = A1;
const uint32_t POT_PERIOD_US = 10000;

bool wdArmed = false;
uint8_t wdMotor = 127, wdHost = 253;
uint32_t wdTimeout = 0, lastRxMs = 0;

char lineBuf[80];
uint8_t lineLen = 0;

uint32_t lastPotUs = 0, potSum = 0, potN = 0;
uint32_t lastTxErrorMs = 0;

int hexNibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

void sendFrame(uint32_t id, const uint8_t* data) {
  CAN_FRAME f;
  f.id = id & 0x1FFFFFFF;
  f.extended = true;
  f.rtr = 0;
  f.length = 8;
  for (int i = 0; i < 8; i++) f.data.bytes[i] = data[i];
  if (!Can0.sendFrame(f) && millis() - lastTxErrorMs > 500) {
    Serial.println("! CAN send failed");
    lastTxErrorMs = millis();
  }
}

void sendStop(uint8_t motor, uint8_t host) {
  uint8_t d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  sendFrame((4UL << 24) | ((uint32_t)host << 8) | motor, d);
}

void handleTx(const char* s) {
  uint32_t id = 0;
  uint8_t d[8];
  while (*s == ' ') s++;
  for (int i = 0; i < 8; i++) {
    int n = hexNibble(s[i]);
    if (n < 0) { Serial.println("! bad t line"); return; }
    id = (id << 4) | n;
  }
  s += 8;
  while (*s == ' ') s++;
  for (int i = 0; i < 8; i++) {
    int hi = hexNibble(s[2 * i]), lo = hexNibble(s[2 * i + 1]);
    if (hi < 0 || lo < 0) { Serial.println("! bad t line"); return; }
    d[i] = (hi << 4) | lo;
  }
  sendFrame(id, d);
}

void handleWatchdog(const char* s) {
  long m, h, ms;
  if (sscanf(s, "%ld %ld %ld", &m, &h, &ms) != 3 || m < 0 || m > 255 || h < 0 || h > 255 || ms < 0) {
    Serial.println("! bad w line");
    return;
  }
  wdMotor = m;
  wdHost = h;
  wdTimeout = ms;
  wdArmed = ms > 0;
  lastRxMs = millis();
  Serial.print("# watchdog ");
  Serial.println(ms);
}

void handleLine(char* line) {
  lastRxMs = millis();
  switch (line[0]) {
    case 't': handleTx(line + 1); break;
    case 'w': handleWatchdog(line + 1); break;
    case 'p': Serial.print("# pong "); Serial.println(FW_VERSION); break;
    case 0: break;
    default: Serial.print("! unknown command: "); Serial.println(line); break;
  }
}

void readSerial() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      lineBuf[lineLen] = 0;
      handleLine(lineBuf);
      lineLen = 0;
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    } else {
      lineLen = 0;
      Serial.println("! line too long");
    }
  }
}

void readCan() {
  CAN_FRAME f;
  while (Can0.available() > 0) {
    Can0.read(f);
    char out[48];
    int n = snprintf(out, sizeof(out), "r %08lX %d ", (unsigned long)f.id, f.length);
    for (int i = 0; i < f.length && i < 8; i++) {
      n += snprintf(out + n, sizeof(out) - n, "%02X", f.data.bytes[i]);
    }
    Serial.println(out);
  }
}

void setup() {
  analogReadResolution(12);
  Serial.begin(115200);
  if (!Can0.begin(CAN_BPS_1000K, 255)) {
    Serial.println("! CAN init failed");
  }
  // mailboxes 0-6 take all extended frames (watchFor() does not work with extended ids)
  for (uint8_t mb = 0; mb < 7; mb++) {
    Can0.setRXFilter(mb, 0, 0, true);
  }
  Serial.print("# ");
  Serial.print(FW_VERSION);
  Serial.println(" ready");
  lastPotUs = micros();
}

void loop() {
  readSerial();
  readCan();

  // average all pot readings over 10 ms
  potSum += analogRead(POT_PIN);
  potN++;
  uint32_t now = micros();
  if (now - lastPotUs >= POT_PERIOD_US) {
    lastPotUs += POT_PERIOD_US;
    if (now - lastPotUs > POT_PERIOD_US) lastPotUs = now;
    Serial.println((potSum + potN / 2) / potN);
    potSum = 0;
    potN = 0;
  }

  if (wdArmed && millis() - lastRxMs > wdTimeout) {
    sendStop(wdMotor, wdHost);
    wdArmed = false;
    Serial.println("! watchdog: no command from the PC, motor stopped");
  }
}
