#include <math.h>
#include "tree_model.h"

static const uint8_t REPEATS = 100;
volatile uint8_t sink;

void setup() {
  Serial.begin(115200);
  Serial.println(F("Decision Tree fault classifier on Arduino (7 features)"));
  Serial.println(F("idx | true | python | arduino | time_us"));

  uint8_t ok_true = 0;
  uint8_t ok_py = 0;
  unsigned long total_us = 0;
  unsigned long max_us = 0;

  for (uint8_t s = 0; s < N_SAMPLES; s++) {
    float f[N_FEAT];
    for (uint8_t i = 0; i < N_RAW; i++) {
      f[i] = pgm_read_float(&TEST_X[(uint16_t)s * N_RAW + i]);
    }
    f[N_RAW] = log10(fabs(f[0] + f[1] + f[2]) + 0.001f);

    uint8_t pred = tree_predict(f);

    unsigned long t0 = micros();
    for (uint8_t r = 0; r < REPEATS; r++) {
      sink = tree_predict(f);
    }
    unsigned long dt = (micros() - t0) / REPEATS;

    unsigned long t1 = micros();
    for (uint8_t r = 0; r < REPEATS; r++) {
      sink = (uint8_t)(log10(fabs(f[0] + f[1] + f[2]) + 0.001f) > 0.0f);
    }
    unsigned long dt_feat = (micros() - t1) / REPEATS;
    dt += dt_feat;

    uint8_t t = pgm_read_byte(&TEST_Y[s]);
    uint8_t p = pgm_read_byte(&PY_PRED[s]);

    if (pred == t) ok_true++;
    if (pred == p) ok_py++;
    total_us += dt;
    if (dt > max_us) max_us = dt;

    Serial.print(s);
    Serial.print(F(" | "));
    Serial.print(CLASS_NAMES[t]);
    Serial.print(F(" | "));
    Serial.print(CLASS_NAMES[p]);
    Serial.print(F(" | "));
    Serial.print(CLASS_NAMES[pred]);
    Serial.print(F(" | "));
    Serial.println(dt);
  }

  Serial.println();
  Serial.print(F("Matches Python: "));
  Serial.print(ok_py);
  Serial.print(F("/"));
  Serial.println(N_SAMPLES);
  Serial.print(F("Correct vs true label: "));
  Serial.print(ok_true);
  Serial.print(F("/"));
  Serial.println(N_SAMPLES);
  Serial.print(F("Average time incl. log10 feature (us): "));
  Serial.println(total_us / N_SAMPLES);
  Serial.print(F("Max time (us): "));
  Serial.println(max_us);
}

void loop() {
}
