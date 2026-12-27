#include <Wire.h>
#include <math.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

#define FW_VERSION         "LockStep_IMU v3-batt"
#define DEVICE_NAME        "LockStep_IMU"
#define SERVICE_UUID       "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
#define TX_CHAR_UUID       "beb5483e-36e1-4688-b7f5-ea07361b26a8"

#define I2C_SDA_PIN        15
#define I2C_SCL_PIN        14
#define I2C_CLOCK_HZ       100000

#define ENABLE_SERIAL      1
#define SIMULATE_IF_NO_MPU 1

#define MPU_SAMPLE_US      5000UL
#define SEND_INTERVAL_US   16667UL

#define ENABLE_BATTERY     1
#define BATT_ADC_PIN       32
#define BATT_DIV_RATIO     2.0f
#define BATT_V_FULL        4.20f
#define BATT_V_EMPTY       3.30f
#define BATT_READ_US       1000000UL
#define BATT_EMA_ALPHA     0.25f

BLEServer* pServer = nullptr;
BLECharacteristic* pTx = nullptr;
volatile bool connected = false;
bool pendingReAdv = false;

bool mpuReady = false;
uint8_t mpuAddr = 0x68;
uint16_t i2cFailStreak = 0;

uint32_t disconnectMs = 0;
uint16_t seq = 0;
uint32_t lastSampleUs = 0;
uint32_t lastSendUs = 0;

int32_t ax_sum = 0, ay_sum = 0, az_sum = 0;
int32_t gx_sum = 0, gy_sum = 0, gz_sum = 0;
float vib_sq = 0.0f;
float acc_mag_avg = 1.0f;
uint8_t sampleCount = 0;

float battPct = -1.0f;
uint32_t lastBattUs = 0;

static inline uint8_t batteryPercent() {
  #if ENABLE_BATTERY
  float v_pack = (analogReadMilliVolts(BATT_ADC_PIN) * 0.001f) * BATT_DIV_RATIO;
  if (v_pack < BATT_V_EMPTY * 0.6f) return 0xFF;
  float pct = (v_pack - BATT_V_EMPTY) / (BATT_V_FULL - BATT_V_EMPTY) * 100.0f;
  if (pct < 0.0f) pct = 0.0f;
  if (pct > 100.0f) pct = 100.0f;
  return (uint8_t)lroundf(pct);
  #else
  return 0xFF;
  #endif
}

static inline uint8_t battByte() {
  return (battPct < 0.0f) ? 0xFF : (uint8_t)lroundf(battPct);
}

static inline uint8_t crc8(const uint8_t* data, size_t len) {
  uint8_t crc = 0;
  for (size_t i = 0; i < len; i++) {
    crc ^= data[i];
    for (uint8_t b = 0; b < 8; b++) {
      crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x07) : (uint8_t)(crc << 1);
    }
  }
  return crc;
}

static inline bool mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(reg);
  Wire.write(val);
  return (Wire.endTransmission(true) == 0);
}

uint8_t scanForMpu() {
  #if ENABLE_SERIAL
  Serial.printf("[I2C] Scanning SDA=IO%d, SCL=IO%d @ %d Hz...\n", I2C_SDA_PIN, I2C_SCL_PIN, I2C_CLOCK_HZ);
  #endif

  uint8_t foundMpu = 0;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission(true) == 0) {
      #if ENABLE_SERIAL
      Serial.printf("[I2C] Found device at 0x%02X\n", addr);
      #endif
      if (addr == 0x68 || addr == 0x69) {
        foundMpu = addr;
      }
    }
  }
  return foundMpu;
}

bool mpuInit() {
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(I2C_CLOCK_HZ);
  delay(50);

  uint8_t detected = scanForMpu();
  if (detected == 0) {
    #if ENABLE_SERIAL
    Serial.println("[MPU] No MPU-6050 found at 0x68 or 0x69.");
    #endif
    return false;
  }
  mpuAddr = detected;

  Wire.beginTransmission(mpuAddr);
  Wire.write(0x75);
  if (Wire.endTransmission(true) == 0 && Wire.requestFrom(mpuAddr, (uint8_t)1) == 1) {
    uint8_t who = Wire.read();
    #if ENABLE_SERIAL
    Serial.printf("[MPU] Addr=0x%02X WHO_AM_I=0x%02X\n", mpuAddr, who);
    #endif
  }

  bool ok = true;
  ok &= mpuWrite(0x6B, 0x00);
  delay(10);
  ok &= mpuWrite(0x1A, 0x04);
  ok &= mpuWrite(0x19, 0x04);
  ok &= mpuWrite(0x1B, 0x10);
  ok &= mpuWrite(0x1C, 0x08);
  return ok;
}

bool mpuRead(int16_t* a, int16_t* g) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(0x3B);
  if (Wire.endTransmission(true) != 0) return false;
  if (Wire.requestFrom(mpuAddr, (uint8_t)14) != 14) return false;

  a[0] = (int16_t)((Wire.read() << 8) | Wire.read());
  a[1] = (int16_t)((Wire.read() << 8) | Wire.read());
  a[2] = (int16_t)((Wire.read() << 8) | Wire.read());
  Wire.read();
  Wire.read();
  g[0] = (int16_t)((Wire.read() << 8) | Wire.read());
  g[1] = (int16_t)((Wire.read() << 8) | Wire.read());
  g[2] = (int16_t)((Wire.read() << 8) | Wire.read());
  return true;
}

void resetAccumulators() {
  ax_sum = ay_sum = az_sum = 0;
  gx_sum = gy_sum = gz_sum = 0;
  vib_sq = 0.0f;
  acc_mag_avg = 1.0f;
  sampleCount = 0;
}

class ServerCB : public BLEServerCallbacks {
  void onConnect(BLEServer* server, esp_ble_gatts_cb_param_t* param) override {
    connected = true;
    pendingReAdv = false;
    lastSampleUs = micros();
    lastSendUs = micros();
    resetAccumulators();
    if (param != nullptr) {
      server->updateConnParams(param->connect.remote_bda, 6, 12, 0, 200);
    }
    #if ENABLE_SERIAL
    Serial.println("[BLE] connected");
    #endif
  }

  void onDisconnect(BLEServer*) override {
    connected = false;
    pendingReAdv = true;
    disconnectMs = millis();
    #if ENABLE_SERIAL
    Serial.println("[BLE] disconnected");
    #endif
  }
};

void sendPacket(const int16_t vals[6], uint8_t vib, uint8_t ver, uint8_t batt) {
  uint8_t pkt[23];
  pkt[0] = 0xA5;
  pkt[1] = ver;
  pkt[2] = (uint8_t)(seq & 0xFF);
  pkt[3] = (uint8_t)((seq >> 8) & 0xFF);

  uint32_t t = millis();
  pkt[4] = (uint8_t)(t & 0xFF);
  pkt[5] = (uint8_t)((t >> 8) & 0xFF);
  pkt[6] = (uint8_t)((t >> 16) & 0xFF);
  pkt[7] = (uint8_t)((t >> 24) & 0xFF);

  int off = 8;
  for (int i = 0; i < 6; i++) {
    pkt[off++] = (uint8_t)(vals[i] & 0xFF);
    pkt[off++] = (uint8_t)((vals[i] >> 8) & 0xFF);
  }
  pkt[20] = vib;
  pkt[21] = batt;
  pkt[22] = crc8(pkt, 22);

  pTx->setValue(pkt, sizeof(pkt));
  pTx->notify();
  seq++;
}

void setup() {
  setCpuFrequencyMhz(80);

  #if ENABLE_SERIAL
  Serial.begin(115200);
  delay(400);
  Serial.println("\n=============================");
  Serial.println(FW_VERSION);
  Serial.println("=============================");
  #endif

  mpuReady = mpuInit();
  #if ENABLE_SERIAL
  if (mpuReady) {
    Serial.println("[STATUS] MPU_OK -> Live IMU mode");
  } else {
    Serial.println("[STATUS] MPU_MISSING -> Failsafe mode");
  }
  #endif

  BLEDevice::init(DEVICE_NAME);
  BLEDevice::setMTU(64);
  BLEDevice::setPower(ESP_PWR_LVL_N6);

  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCB());

  BLEService* svc = pServer->createService(SERVICE_UUID);
  pTx = svc->createCharacteristic(TX_CHAR_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  pTx->addDescriptor(new BLE2902());
  svc->start();

  BLEAdvertising* adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(SERVICE_UUID);
  adv->setScanResponse(true);
  adv->setMinInterval(160);
  adv->setMaxInterval(320);
  BLEDevice::startAdvertising();

  #if ENABLE_SERIAL
  Serial.println("[BLE] advertising");
  #endif
}

void loop() {
  uint32_t nowMs = millis();
  uint32_t nowUs = micros();

  #if ENABLE_BATTERY
  if ((uint32_t)(nowUs - lastBattUs) >= BATT_READ_US) {
    lastBattUs = nowUs;
    uint8_t raw = batteryPercent();
    if (raw == 0xFF) {
      battPct = -1.0f;
    } else if (battPct < 0.0f) {
      battPct = (float)raw;
    } else {
      battPct += BATT_EMA_ALPHA * ((float)raw - battPct);
    }
    #if ENABLE_SERIAL
    static uint32_t lastBattLogMs = 0;
    if (nowMs - lastBattLogMs >= 10000) {
      lastBattLogMs = nowMs;
      if (battPct < 0.0f) Serial.println("[BATT] n/a");
      else Serial.printf("[BATT] %.1f%%\n", battPct);
    }
    #endif
  }
  #endif

  if (!connected && pendingReAdv && (nowMs - disconnectMs >= 300)) {
    pendingReAdv = false;
    BLEDevice::startAdvertising();
    #if ENABLE_SERIAL
    Serial.println("[BLE] re-advertising");
    #endif
  }

  if (!connected) {
    delay(10);
    return;
  }

  if (!mpuReady) {
    #if SIMULATE_IF_NO_MPU
    if ((uint32_t)(nowUs - lastSendUs) >= SEND_INTERVAL_US) {
      lastSendUs = nowUs;
      int16_t dummy[6] = {0, 0, 8192, 0, 0, 0};
      sendPacket(dummy, 0, 0x01, battByte());
    }
    #else
    delay(10);
    #endif
    return;
  }

  if ((uint32_t)(nowUs - lastSampleUs) >= MPU_SAMPLE_US) {
    lastSampleUs = nowUs;
    int16_t a[3], g[3];
    if (mpuRead(a, g)) {
      i2cFailStreak = 0;
      ax_sum += a[0]; ay_sum += a[1]; az_sum += a[2];
      gx_sum += g[0]; gy_sum += g[1]; gz_sum += g[2];

      float ax = a[0] / 8192.0f;
      float ay = a[1] / 8192.0f;
      float az = a[2] / 8192.0f;
      float mag = sqrtf(ax * ax + ay * ay + az * az);
      acc_mag_avg += 0.01f * (mag - acc_mag_avg);
      float dev = mag - acc_mag_avg;
      vib_sq += dev * dev;
      sampleCount++;
    } else {
      i2cFailStreak++;
      if (i2cFailStreak >= 20) {
        mpuReady = false;
        #if ENABLE_SERIAL
        Serial.println("[MPU] 20 consecutive I2C read failures -> failsafe mode");
        #endif
      }
    }
  }

  if (sampleCount > 0 && (uint32_t)(nowUs - lastSendUs) >= SEND_INTERVAL_US) {
    lastSendUs = nowUs;

    int16_t vals[6] = {
      (int16_t)(ax_sum / sampleCount),
      (int16_t)(ay_sum / sampleCount),
      (int16_t)(az_sum / sampleCount),
      (int16_t)(gx_sum / sampleCount),
      (int16_t)(gy_sum / sampleCount),
      (int16_t)(gz_sum / sampleCount)
    };

    float vib_g = sqrtf(vib_sq / (float)sampleCount);
    int vib = (int)lroundf(vib_g / 0.002f);
    if (vib < 0) vib = 0;
    if (vib > 255) vib = 255;

    sendPacket(vals, (uint8_t)vib, 0x00, battByte());
    resetAccumulators();
  }
}