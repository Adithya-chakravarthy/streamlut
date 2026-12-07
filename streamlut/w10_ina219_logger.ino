// w10_ina219_logger.ino - StreamLUT Week 10: power of the Cmod A7, measured on its VU input.
// Arduino Nano (ATmega328P) + INA219 module with a 0.1-ohm shunt (R100), I2C address 0x40.
//
// Wiring (see paper2-w10a-steps.md):
//   INA219 VCC -> Nano 5V      INA219 GND -> Nano GND
//   INA219 SDA -> Nano A4      INA219 SCL -> Nano A5
//   Nano 5V -> INA219 VIN+ ;  INA219 VIN- -> Cmod A7 pin 24 (VU) ;  Nano GND -> Cmod A7 pin 25 (GND)
//   (the Cmod A7 is powered from the laptop through the Nano's 5V pin; its own USB cable is unplugged while measuring)
//   Week 10b only: Cmod A7 pins 26, 27, 28 -> Nano D2, D3, D4 (the FPGA tells which design is running)
//
// One CSV line per INA219 conversion (shunt and bus, each averaged over 128 samples: about 7 lines/s):
//   t_ms,bus_mV,shunt_uV,mA,mW,mode
// bus_mV is the voltage at VIN- (the board side), so mW is the power that enters the Cmod A7.
// D2-D4 are inputs WITHOUT pull-ups: the FPGA drives them at 3.3 V. Never make them outputs:
// a 5-V output on these pins could damage the FPGA.

#include <Wire.h>

const uint8_t INA = 0x40;                   // A0 and A1 open on the module
const uint8_t MODE_PINS[3] = {2, 3, 4};     // bit 0, 1, 2 of the mode, from the Cmod A7 (Week 10b)
const uint16_t CONFIG = 0x17FF;             // 16-V bus range, shunt +-160 mV, 12 bits x 128 samples (shunt and bus), continuous
const uint16_t CALIB = 4096;                // 0.1 mA per bit with 0.1 ohm (only so that the conversion-ready flag behaves as documented)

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

unsigned long lastLine = 0;
bool warned = false;

void setup() {
  for (uint8_t i = 0; i < 3; i++) pinMode(MODE_PINS[i], INPUT);   // no pull-ups
  Serial.begin(115200);
  Wire.begin();
  delay(50);
  Serial.println(F("# w10_ina219_logger: INA219 at 0x40, R_shunt = 0.1 ohm"));
  if (!wr16(0x00, 0x8000)) {                                       // reset
    Serial.println(F("# ERROR: no INA219 at 0x40. Check VCC->5V, GND->GND, SDA->A4, SCL->A5, then press RESET."));
  }
  delay(5);
  wr16(0x05, CALIB);
  wr16(0x00, CONFIG);
  uint16_t c = 0;
  if (rd16(0x00, c) && c == CONFIG) Serial.println(F("# INA219 configured"));
  else Serial.println(F("# ERROR: INA219 did not accept its configuration"));
  Serial.println(F("t_ms,bus_mV,shunt_uV,mA,mW,mode"));
  lastLine = millis();
}

void loop() {
  uint16_t bus = 0, sh = 0, pw = 0;
  if (!rd16(0x02, bus)) { delay(2); return; }
  if (!(bus & 0x0002)) {                                           // conversion not ready yet
    if (!warned && millis() - lastLine > 2000) {
      Serial.println(F("# WARNING: no conversion for 2 s"));
      warned = true;
    }
    delay(2);
    return;
  }
  rd16(0x01, sh);
  rd16(0x03, pw);                                                   // clears the conversion-ready flag
  long bus_mV = (long)(bus >> 3) * 4;
  long shunt_uV = (long)(int16_t)sh * 10;
  float mA = shunt_uV / 100.0;                                      // I = V / 0.1 ohm
  float mW = mA * bus_mV / 1000.0;
  uint8_t mode = 0;
  for (uint8_t i = 0; i < 3; i++) mode |= (digitalRead(MODE_PINS[i]) == HIGH ? 1 : 0) << i;
  lastLine = millis();
  warned = false;
  Serial.print(lastLine);   Serial.print(',');
  Serial.print(bus_mV);     Serial.print(',');
  Serial.print(shunt_uV);   Serial.print(',');
  Serial.print(mA, 2);      Serial.print(',');
  Serial.print(mW, 1);      Serial.print(',');
  Serial.println(mode);
}
