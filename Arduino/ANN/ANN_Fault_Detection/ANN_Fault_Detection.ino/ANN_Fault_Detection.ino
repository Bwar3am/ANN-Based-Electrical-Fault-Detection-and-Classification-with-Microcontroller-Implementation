#include <math.h>
#include "weights.h"

static float h1[N_H1];
static float h2[N_H2];
static float logits[N_OUT];

static void dense(const float *x, const float *W, const float *b,
                  float *y, uint8_t n_in, uint8_t n_out) {
  for (uint8_t j = 0; j < n_out; j++) {
    float s = pgm_read_float(&b[j]);
    for (uint8_t i = 0; i < n_in; i++) {
      s += x[i] * pgm_read_float(&W[(uint16_t)i * n_out + j]);
    }
    y[j] = s;
  }
}

static void relu(float *y, uint8_t n) {
  for (uint8_t i = 0; i < n; i++) {
    if (y[i] < 0.0f) y[i] = 0.0f;
  }
}

static uint8_t predict(const float *raw, float *probs) {
  float f[N_IN];
  for (uint8_t i = 0; i < N_RAW; i++) {
    f[i] = raw[i];
  }
  f[N_RAW] = log10(fabs(raw[0] + raw[1] + raw[2]) + 0.001f);

  float x[N_IN];
  for (uint8_t i = 0; i < N_IN; i++) {
    x[i] = (f[i] - pgm_read_float(&MEAN[i])) / pgm_read_float(&SCALE[i]);
  }

  dense(x, W1, BIAS1, h1, N_IN, N_H1);
  relu(h1, N_H1);
  dense(h1, W2, BIAS2, h2, N_H1, N_H2);
  relu(h2, N_H2);
  dense(h2, W3, BIAS3, logits, N_H2, N_OUT);

  float m = logits[0];
  for (uint8_t k = 1; k < N_OUT; k++) {
    if (logits[k] > m) m = logits[k];
  }
  float sum = 0.0f;
  for (uint8_t k = 0; k < N_OUT; k++) {
    probs[k] = exp(logits[k] - m);
    sum += probs[k];
  }
  uint8_t best = 0;
  for (uint8_t k = 0; k < N_OUT; k++) {
    probs[k] /= sum;
    if (probs[k] > probs[best]) best = k;
  }
  return best;
}

void setup() {
  Serial.begin(115200);
  Serial.println(F("ANN fault classifier on Arduino (7 inputs)"));
  Serial.println(F("idx | true | python | arduino | time_us | max_prob_err"));

  uint8_t ok_true = 0;
  uint8_t ok_py = 0;
  float worst_err = 0.0f;
  unsigned long total_us = 0;
  unsigned long max_us = 0;

  for (uint8_t s = 0; s < N_SAMPLES; s++) {
    float raw[N_RAW];
    float probs[N_OUT];
    for (uint8_t i = 0; i < N_RAW; i++) {
      raw[i] = pgm_read_float(&TEST_X[(uint16_t)s * N_RAW + i]);
    }

    unsigned long t0 = micros();
    uint8_t pred = predict(raw, probs);
    unsigned long dt = micros() - t0;

    uint8_t t = pgm_read_byte(&TEST_Y[s]);
    uint8_t p = pgm_read_byte(&PY_PRED[s]);

    float err = 0.0f;
    for (uint8_t k = 0; k < N_OUT; k++) {
      float d = fabs(probs[k] - pgm_read_float(&PY_PROBS[(uint16_t)s * N_OUT + k]));
      if (d > err) err = d;
    }

    if (pred == t) ok_true++;
    if (pred == p) ok_py++;
    if (err > worst_err) worst_err = err;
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
    Serial.print(dt);
    Serial.print(F(" | "));
    Serial.println(err, 6);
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
  Serial.print(F("Worst probability difference: "));
  Serial.println(worst_err, 8);
  Serial.print(F("Average inference time (us): "));
  Serial.println(total_us / N_SAMPLES);
  Serial.print(F("Max inference time (us): "));
  Serial.println(max_us);
}

void loop() {
}
