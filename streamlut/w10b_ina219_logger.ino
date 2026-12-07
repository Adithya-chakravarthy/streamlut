// w10b_ina219_logger.ino - StreamLUT Week 10b: the power that enters the Cmod A7 (its VU pin), per running design.
// Arduino Nano (ATmega328P) + INA219 module with a 0.1-ohm shunt (R100), I2C address 0x40.
//
// Wiring (paper2-w10b-steps.md; the Week 10a sensor test plus three wires):
//   Nano 5V -> INA219 VIN+ ;  INA219 VIN- -> Cmod A7 pin 24 (VU) ;  Nano GND -> Cmod A7 pin 25 (GND)
//   INA219 VCC -> Nano 5V ;  INA219 GND -> Nano GND ;  INA219 SDA -> A4 ;  INA219 SCL -> A5
//   Cmod A7 pins 26, 27, 28 -> Nano D2, D3, D4 (the design that runs; bit 0, 1, 2 of the mode)
//
// The INA219 converts shunt and bus voltage continuously, 12 bits without averaging (532 us each, about 940
// pairs per second). The Nano adds up every conversion and prints one line per 250-ms window, or earlier when
// the mode on D2-D4 changes, so that no window mixes two designs:
//   t_ms,n,sum_shunt,sum_bus,mode
// sum_shunt is in units of 10 uV (current = mean x 10 uV / 0.1 ohm = mean x 0.1 mA); sum_bus is in units of
// 4 mV (the voltage at VIN-, i.e. at the board). w10b_log.py averages thousands of conversions per mode, so
// the noise of single conversions averages out far below one bit.
// D2-D4 are inputs WITHOUT pull-ups: the FPGA drives them at 3.3 V. Never make them outputs.

#include <Wire.h>

const uint8_t INA = 0x40;                  // A0 and A1 open on the module
const uint16_t CAL = 4096;                 // only so that the conversion-ready flag behaves as documented
const uint16_t CFG_PROBE = 0x1FFF;         // shunt +-320 mV, 12 bits x 128 samples: to choose the range once
const uint16_t CFG_BASE = 0x019F;          // 16-V bus, 12-bit single conversions (shunt and bus), continuous; | PGA << 11
const unsigned long WINDOW_MS = 250;

bool wr16(uint8_t reg, uint16_t v) {
  Wire.beginTransmission(INA);
  Wire.write(reg);
  Wire.write((uint8_t)(v >> 8));
  Wire.write((uint8_t)(v & 0xFF));
  return Wire.endTransmission() == 0;
}

bool rd16(uint8_t reg, uint16_t &v) {
  Wire.beginTransmission(INA);
  Wire.write(reg);
  if (Wire.endTransmission() != 0) return false;
  if (Wire.requestFrom(INA, (uint8_t)2) != 2) return false;
  v = ((uint16_t)Wire.read() << 8);
  v |= Wire.read();
  return true;
}

long sumSh = 0, sumBus = 0;
uint16_t n = 0;
uint8_t winMode = 255;
unsigned long winStart = 0;
long fullScale = 4000;                     // shunt counts at the end of the chosen range
unsigned long nearFull = 0, i2cErr = 0;
bool warnedFull = false, warnedErr = false;

void flushWindow(unsigned long now) {
  if (n > 0) {
    Serial.print(now);    Serial.print(',');
    Serial.print(n);      Serial.print(',');
    Serial.print(sumSh);  Serial.print(',');
    Serial.print(sumBus); Serial.print(',');
    Serial.println(winMode);
  }
  n = 0;
  sumSh = 0;
  sumBus = 0;
  winStart = now;
}

void setup() {
  DDRD &= ~0x1C;                           // D2, D3, D4: inputs
  PORTD &= ~0x1C;                          // no pull-ups
  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(400000);
  delay(50);
  Serial.println(F("# w10b_ina219_logger: INA219 at 0x40, R_shunt = 0.1 ohm"));
  if (!wr16(0x00, 0x8000)) {
    Serial.println(F("# ERROR: no INA219 at 0x40. Check VCC->5V, GND->GND, SDA->A4, SCL->A5, then press RESET."));
  }
  delay(5);
  wr16(0x05, CAL);
  wr16(0x00, CFG_PROBE);
  delay(300);                              // two 68-ms conversion pairs
  uint16_t sh = 0, bus = 0;
  rd16(0x01, sh);
  rd16(0x02, bus);
  long uv = labs((long)(int16_t)sh) * 10;
  uint8_t pga = uv < 32000L ? 0 : (uv < 72000L ? 1 : (uv < 150000L ? 2 : 3));
  fullScale = 4000L << pga;
  uint16_t cfg = CFG_BASE | ((uint16_t)pga << 11);
  wr16(0x00, cfg);
  uint16_t c = 0;
  if (rd16(0x00, c) && c == cfg) {
    Serial.print(F("# INA219 configured: 0x"));
    Serial.print(cfg, HEX);
    Serial.print(F(", shunt range +-"));
    Serial.print(40 << pga);
    Serial.print(F(" mV; at start "));
    Serial.print(uv / 100);
    Serial.print(F(" mA, "));
    Serial.print((long)(bus >> 3) * 4);
    Serial.println(F(" mV"));
  } else {
    Serial.println(F("# ERROR: INA219 did not accept its configuration"));
  }
  Serial.println(F("t_ms,n,sum_shunt,sum_bus,mode"));
  winStart = millis();
}

void loop() {
  uint16_t bus = 0, sh = 0, pw = 0;
  if (!rd16(0x02, bus)) { i2cErr++; return; }
  if (!(bus & 0x0002)) return;             // no new conversion yet
  if (!rd16(0x01, sh)) { i2cErr++; return; }
  rd16(0x03, pw);                          // clears the conversion-ready flag
  uint8_t mode = (PIND >> 2) & 0x07;       // D2-D4, read at once
  unsigned long now = millis();
  if (mode != winMode || now - winStart >= WINDOW_MS) {
    flushWindow(now);
    winMode = mode;
  }
  int16_t s = (int16_t)sh;
  sumSh += s;
  sumBus += (bus >> 3);
  n++;
  if (labs((long)s) >= fullScale - 50) nearFull++;
  if (nearFull > 10 && !warnedFull) {
    Serial.println(F("# WARNING: the shunt reading is near the end of its range; press RESET on the Nano"));
    warnedFull = true;
  }
  if (i2cErr > 100 && !warnedErr) {
    Serial.println(F("# WARNING: I2C errors; check SDA->A4 and SCL->A5"));
    warnedErr = true;
  }
}
