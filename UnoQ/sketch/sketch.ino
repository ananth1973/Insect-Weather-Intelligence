#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_MAX44009.h>
#include <Adafruit_MS8607.h>
#include <Arduino_RouterBridge.h>

Adafruit_MAX44009 max44009;
Adafruit_MS8607 ms8607;

const unsigned long SENSOR_INTERVAL_MS = 1000;

unsigned long previousMillis = 0;
unsigned long sampleCount = 0;

void setup() {
  Bridge.begin();

  Wire1.begin();

  if (!max44009.begin(MAX44009_DEFAULT_ADDRESS, &Wire1)) {
    Bridge.notify("record_environment_status", "ERROR: MAX44009 not found");
    while (true) {
      delay(1000);
    }
  }

  if (!ms8607.begin(&Wire1)) {
    Bridge.notify("record_environment_status", "ERROR: MS8607 not found");
    while (true) {
      delay(1000);
    }
  }

  Bridge.notify("record_environment_status", "MAX44009 and MS8607 initialized");
}

void loop() {
  unsigned long currentMillis = millis();

  if (currentMillis - previousMillis >= SENSOR_INTERVAL_MS) {
    previousMillis = currentMillis;
    sampleCount++;

    float lux = max44009.readLux();

    sensors_event_t pressure;
    sensors_event_t temp;
    sensors_event_t humidity;

    ms8607.getEvent(&pressure, &temp, &humidity);

    Bridge.notify(
      "record_environment_sample",
      sampleCount,
      lux,
      pressure.pressure,
      temp.temperature,
      humidity.relative_humidity
    );
  }
}