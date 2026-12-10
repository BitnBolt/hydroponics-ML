#ifndef HYDRO_DETECTOR_H
#define HYDRO_DETECTOR_H

/* Online anomaly detectors for an ESP32-class node.
   Float32 recurrences match tinyml_anomaly/online_detectors.py.
   No heap allocation. Channel count is passed at init, up to 8. */

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

#define DET_RING 256
#define DET_READY_MIN 32
#define DET_EWMA_ALPHA 0.05f
#define DET_CUSUM_K 0.5f

typedef struct {
    float buf[DET_RING];
    int count;
    int i;
} DetRing;

void det_ring_init(DetRing *r);
void det_ring_push(DetRing *r, float score);
int det_ring_ready(const DetRing *r);
float det_ring_threshold(const DetRing *r);

typedef struct {
    int dim;
    float n;
    float mean[8];
    float m2[8];
    DetRing ring;
} DetZScore;

typedef struct {
    int dim;
    int n;
    float mean[8];
    float var[8];
    DetRing ring;
} DetEWMA;

typedef struct {
    int dim;
    float n;
    float mean[8];
    float m2[8];
    float gp[8];
    float gn[8];
    DetRing ring;
} DetCUSUM;

typedef struct {
    int dim;
    float n;
    float mean[8];
    float m2[8][8];
    DetRing ring;
} DetMahalanobis;

typedef struct {
    int dim;
    int n;
    float last[8];
    int run[8];
    DetRing ring;
} DetStuck;

void det_z_init(DetZScore *d, int dim);
void det_ewma_init(DetEWMA *d, int dim);
void det_cusum_init(DetCUSUM *d, int dim);
void det_maha_init(DetMahalanobis *d, int dim);
void det_stuck_init(DetStuck *d, int dim);

/* Return 1 if this sample is an alarm, else 0. */
int det_z_step(DetZScore *d, const float *x);
int det_ewma_step(DetEWMA *d, const float *x);
int det_cusum_step(DetCUSUM *d, const float *x);
int det_maha_step(DetMahalanobis *d, const float *x);
int det_stuck_step(DetStuck *d, const float *x);

/* Groups. Each member keeps its own ring. `rule` is 0 for OR, 1 for 2-of-3. */
typedef struct {
    DetZScore z;
    DetCUSUM c;
    DetStuck s;
    DetMahalanobis m;
    int use_z, use_c, use_s, use_m;
    int rule;
} DetCombo;

void det_combo_init(DetCombo *d, int dim, int use_z, int use_c, int use_s, int use_m, int rule);
int det_combo_step(DetCombo *d, const float *x);

int det_solve(float *a, float *b, int dim);

#ifdef __cplusplus
}
#endif

#endif
