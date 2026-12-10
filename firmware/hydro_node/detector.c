#include "detector.h"

#include <string.h>

/* Declared here so the file does not depend on a host math.h. */
extern double sqrt(double);
extern double fabs(double);

static float det_sqrt(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    return (float)sqrt((double)x);
}

static float det_fabs(float x) {
    return (float)fabs((double)x);
}

void det_ring_init(DetRing *r) {
    memset(r, 0, sizeof(*r));
}

void det_ring_push(DetRing *r, float score) {
    r->buf[r->i] = score;
    r->i = (r->i + 1) % DET_RING;
    if (r->count < DET_RING) {
        r->count += 1;
    }
}

int det_ring_ready(const DetRing *r) {
    return r->count >= DET_RING;
}

float det_ring_threshold(const DetRing *r) {
    float tmp[DET_RING];
    int i, j;
    if (r->count < DET_RING) {
        return 1e30f;
    }
    memcpy(tmp, r->buf, sizeof(tmp));
    for (i = 1; i < DET_RING; i++) {
        float v = tmp[i];
        j = i;
        while (j > 0 && tmp[j - 1] > v) {
            tmp[j] = tmp[j - 1];
            j -= 1;
        }
        tmp[j] = v;
    }
    return tmp[DET_RING - 2];
}

static int finish_step(DetRing *ring, int ready, float score, int (*learn)(void *, const float *), void *ctx, const float *x) {
    int alarm = 0;
    if (!ready) {
        learn(ctx, x);
        return 0;
    }
    if (det_ring_ready(ring)) {
        alarm = score > det_ring_threshold(ring);
    }
    learn(ctx, x);
    det_ring_push(ring, score);
    return alarm;
}

void det_z_init(DetZScore *d, int dim) {
    memset(d, 0, sizeof(*d));
    d->dim = dim;
}

static int z_learn(void *ctx, const float *x) {
    DetZScore *d = ctx;
    int i;
    float n;
    d->n += 1.0f;
    n = d->n;
    for (i = 0; i < d->dim; i++) {
        float delta = x[i] - d->mean[i];
        d->mean[i] += delta / n;
        d->m2[i] += delta * (x[i] - d->mean[i]);
    }
    return 0;
}

static float z_score(DetZScore *d, const float *x) {
    int i;
    float best = 0.0f;
    if (d->n < 2.0f) {
        return 0.0f;
    }
    for (i = 0; i < d->dim; i++) {
        float var = d->m2[i] / d->n;
        float sigma = det_sqrt(var > 1e-8f ? var : 1e-8f);
        float z = det_fabs(x[i] - d->mean[i]) / sigma;
        if (z > best) {
            best = z;
        }
    }
    return best;
}

int det_z_step(DetZScore *d, const float *x) {
    int ready = d->n >= (float)DET_READY_MIN;
    float score = 0.0f;
    if (ready) {
        score = z_score(d, x);
    }
    return finish_step(&d->ring, ready, score, z_learn, d, x);
}

void det_ewma_init(DetEWMA *d, int dim) {
    memset(d, 0, sizeof(*d));
    d->dim = dim;
}

static int ewma_learn(void *ctx, const float *x) {
    DetEWMA *d = ctx;
    int i;
    if (d->n == 0) {
        for (i = 0; i < d->dim; i++) {
            d->mean[i] = x[i];
            d->var[i] = 0.0f;
        }
        d->n = 1;
        return 0;
    }
    for (i = 0; i < d->dim; i++) {
        float diff = x[i] - d->mean[i];
        d->mean[i] = (1.0f - DET_EWMA_ALPHA) * d->mean[i] + DET_EWMA_ALPHA * x[i];
        d->var[i] = (1.0f - DET_EWMA_ALPHA) * (d->var[i] + DET_EWMA_ALPHA * diff * diff);
    }
    d->n += 1;
    return 0;
}

static float ewma_score(DetEWMA *d, const float *x) {
    int i;
    float best = 0.0f;
    if (d->n < 2) {
        return 0.0f;
    }
    for (i = 0; i < d->dim; i++) {
        float var = d->var[i] > 1e-8f ? d->var[i] : 1e-8f;
        float z = det_fabs(x[i] - d->mean[i]) / det_sqrt(var);
        if (z > best) {
            best = z;
        }
    }
    return best;
}

int det_ewma_step(DetEWMA *d, const float *x) {
    int ready = d->n >= DET_READY_MIN;
    float score = 0.0f;
    if (ready) {
        score = ewma_score(d, x);
    }
    return finish_step(&d->ring, ready, score, ewma_learn, d, x);
}

void det_cusum_init(DetCUSUM *d, int dim) {
    memset(d, 0, sizeof(*d));
    d->dim = dim;
}

static int cusum_learn(void *ctx, const float *x) {
    DetCUSUM *d = ctx;
    int i;
    float n;
    d->n += 1.0f;
    n = d->n;
    for (i = 0; i < d->dim; i++) {
        float delta = x[i] - d->mean[i];
        d->mean[i] += delta / n;
        d->m2[i] += delta * (x[i] - d->mean[i]);
    }
    return 0;
}

static float cusum_score(DetCUSUM *d, const float *x) {
    int i;
    float best = 0.0f;
    if (d->n < 2.0f) {
        return 0.0f;
    }
    for (i = 0; i < d->dim; i++) {
        float var = d->m2[i] / d->n;
        float sigma = det_sqrt(var > 1e-8f ? var : 1e-8f);
        float z = (x[i] - d->mean[i]) / sigma;
        float gp = d->gp[i] + z - DET_CUSUM_K;
        float gn = d->gn[i] - z - DET_CUSUM_K;
        if (gp < 0.0f) {
            gp = 0.0f;
        }
        if (gn < 0.0f) {
            gn = 0.0f;
        }
        d->gp[i] = gp;
        d->gn[i] = gn;
        if (gp > best) {
            best = gp;
        }
        if (gn > best) {
            best = gn;
        }
    }
    return best;
}

int det_cusum_step(DetCUSUM *d, const float *x) {
    int ready = d->n >= (float)DET_READY_MIN;
    float score = 0.0f;
    if (ready) {
        score = cusum_score(d, x);
    }
    return finish_step(&d->ring, ready, score, cusum_learn, d, x);
}

int det_solve(float *a, float *b, int dim) {
    float m[8][9];
    int col, row, piv, k;
    for (row = 0; row < dim; row++) {
        for (col = 0; col < dim; col++) {
            m[row][col] = a[row * dim + col];
        }
        m[row][dim] = b[row];
    }
    for (col = 0; col < dim; col++) {
        float best = det_fabs(m[col][col]);
        piv = col;
        for (row = col + 1; row < dim; row++) {
            float v = det_fabs(m[row][col]);
            if (v > best) {
                best = v;
                piv = row;
            }
        }
        if (best < 1e-12f) {
            return -1;
        }
        if (piv != col) {
            for (k = col; k <= dim; k++) {
                float tmp = m[col][k];
                m[col][k] = m[piv][k];
                m[piv][k] = tmp;
            }
        }
        {
            float pivot = m[col][col];
            for (k = col; k <= dim; k++) {
                m[col][k] /= pivot;
            }
        }
        for (row = 0; row < dim; row++) {
            float factor;
            if (row == col) {
                continue;
            }
            factor = m[row][col];
            for (k = col; k <= dim; k++) {
                m[row][k] -= m[col][k] * factor;
            }
        }
    }
    for (row = 0; row < dim; row++) {
        b[row] = m[row][dim];
    }
    return 0;
}

void det_maha_init(DetMahalanobis *d, int dim) {
    memset(d, 0, sizeof(*d));
    d->dim = dim;
}

static int maha_learn(void *ctx, const float *x) {
    DetMahalanobis *d = ctx;
    int i, j;
    float n;
    float delta[8];
    float delta2[8];
    d->n += 1.0f;
    n = d->n;
    for (i = 0; i < d->dim; i++) {
        delta[i] = x[i] - d->mean[i];
        d->mean[i] += delta[i] / n;
    }
    for (i = 0; i < d->dim; i++) {
        delta2[i] = x[i] - d->mean[i];
    }
    for (i = 0; i < d->dim; i++) {
        for (j = 0; j < d->dim; j++) {
            d->m2[i][j] += delta[i] * delta2[j];
        }
    }
    return 0;
}

static float maha_score(DetMahalanobis *d, const float *x) {
    int i, j;
    float n = d->n;
    float delta[8];
    float cov[64];
    float solved[8];
    float trace = 0.0f;
    float ridge, dist2;
    if (n < (float)(d->dim + 1)) {
        return 0.0f;
    }
    for (i = 0; i < d->dim; i++) {
        delta[i] = x[i] - d->mean[i];
        for (j = 0; j < d->dim; j++) {
            cov[i * d->dim + j] = d->m2[i][j] / n;
        }
        trace += cov[i * d->dim + i];
    }
    ridge = 1e-4f * (trace / (float)d->dim) + 1e-5f;
    for (i = 0; i < d->dim; i++) {
        cov[i * d->dim + i] += ridge;
        solved[i] = delta[i];
    }
    if (det_solve(cov, solved, d->dim) != 0) {
        return 0.0f;
    }
    dist2 = 0.0f;
    for (i = 0; i < d->dim; i++) {
        dist2 += delta[i] * solved[i];
    }
    if (dist2 < 0.0f) {
        return 0.0f;
    }
    return det_sqrt(dist2);
}

int det_maha_step(DetMahalanobis *d, const float *x) {
    int ready = d->n >= (float)DET_READY_MIN && d->n >= (float)(d->dim + 2);
    float score = 0.0f;
    if (ready) {
        score = maha_score(d, x);
    }
    return finish_step(&d->ring, ready, score, maha_learn, d, x);
}

void det_stuck_init(DetStuck *d, int dim) {
    memset(d, 0, sizeof(*d));
    d->dim = dim;
}

static float stuck_consume(DetStuck *d, const float *x) {
    int i;
    int best = 0;
    if (d->n == 0) {
        for (i = 0; i < d->dim; i++) {
            d->last[i] = x[i];
            d->run[i] = 1;
        }
        d->n = 1;
        return 1.0f;
    }
    for (i = 0; i < d->dim; i++) {
        float tol = 1e-3f + 1e-4f * det_fabs(d->last[i]);
        if (det_fabs(x[i] - d->last[i]) <= tol) {
            d->run[i] += 1;
        } else {
            d->run[i] = 1;
        }
        d->last[i] = x[i];
        if (d->run[i] > best) {
            best = d->run[i];
        }
    }
    d->n += 1;
    return (float)best;
}

int det_stuck_step(DetStuck *d, const float *x) {
    float score;
    int alarm = 0;
    if (d->n < DET_READY_MIN) {
        stuck_consume(d, x);
        return 0;
    }
    score = stuck_consume(d, x);
    if (det_ring_ready(&d->ring)) {
        alarm = score > det_ring_threshold(&d->ring);
    }
    det_ring_push(&d->ring, score);
    return alarm;
}

void det_combo_init(DetCombo *d, int dim, int use_z, int use_c, int use_s, int use_m, int rule) {
    memset(d, 0, sizeof(*d));
    det_z_init(&d->z, dim);
    det_cusum_init(&d->c, dim);
    det_stuck_init(&d->s, dim);
    det_maha_init(&d->m, dim);
    d->use_z = use_z;
    d->use_c = use_c;
    d->use_s = use_s;
    d->use_m = use_m;
    d->rule = rule;
}

int det_combo_step(DetCombo *d, const float *x) {
    int count = 0;
    int members = 0;
    if (d->use_z) {
        count += det_z_step(&d->z, x);
        members += 1;
    }
    if (d->use_c) {
        count += det_cusum_step(&d->c, x);
        members += 1;
    }
    if (d->use_s) {
        count += det_stuck_step(&d->s, x);
        members += 1;
    }
    if (d->use_m) {
        count += det_maha_step(&d->m, x);
        members += 1;
    }
    if (members == 0) {
        return 0;
    }
    if (d->rule == 1) {
        return count >= 2;
    }
    return count >= 1;
}
