#ifndef ARDUINO
#include "../hydro_node/detector.h"

#include <stdio.h>

/* 400 samples, dim 1. Same recurrence as tests/parity_series in Python. */
static float series[400];

static void fill(void) {
    int i;
    uint32_t s = 1u;
    for (i = 0; i < 400; i++) {
        s = s * 1664525u + 1013904223u;
        series[i] = 7.0f + ((int)(s >> 16) % 200 - 100) / 5000.0f;
    }
    for (i = 320; i < 400; i++) {
        series[i] += 1.5f;
    }
}

static void dump(const char *name, int *alarms) {
    int i, count = 0;
    printf("%s", name);
    for (i = 0; i < 400; i++) {
        printf(" %d", alarms[i]);
        count += alarms[i];
    }
    printf("\n# %s alarms %d\n", name, count);
}

int main(void) {
    int i;
    int alarms[400];
    float x[1];
    DetZScore z;
    DetEWMA e;
    DetCUSUM c;
    DetMahalanobis m;
    DetStuck s;
    DetCombo combo;
    fill();
    det_z_init(&z, 1);
    det_ewma_init(&e, 1);
    det_cusum_init(&c, 1);
    det_maha_init(&m, 1);
    det_stuck_init(&s, 1);
    det_combo_init(&combo, 1, 1, 1, 1, 0, 0);
    for (i = 0; i < 400; i++) {
        x[0] = series[i];
        alarms[i] = det_z_step(&z, x);
    }
    dump("zscore", alarms);
    for (i = 0; i < 400; i++) {
        x[0] = series[i];
        alarms[i] = det_ewma_step(&e, x);
    }
    dump("ewma", alarms);
    for (i = 0; i < 400; i++) {
        x[0] = series[i];
        alarms[i] = det_cusum_step(&c, x);
    }
    dump("cusum", alarms);
    for (i = 0; i < 400; i++) {
        x[0] = series[i];
        alarms[i] = det_maha_step(&m, x);
    }
    dump("mahalanobis", alarms);
    for (i = 0; i < 400; i++) {
        x[0] = series[i];
        alarms[i] = det_stuck_step(&s, x);
    }
    dump("stuck", alarms);
    for (i = 0; i < 400; i++) {
        x[0] = series[i];
        alarms[i] = det_combo_step(&combo, x);
    }
    dump("or_z_cusum_stuck", alarms);
    return 0;
}
#endif
