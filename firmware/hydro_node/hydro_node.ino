#include "detector.h"
#include "winner.h"

/* Final on-device model: EWMA (winner.h).
   Nutrient node. Call hydro_step on the same sample already posted to /api/nfads.
   x[0] EC. Do not also feed TDS.
   x[1] water temperature.
   Leave pH, waterFlow, and pump on/off flags out. */
#define HYDRO_DIM 2
#define HYDRO_PERIOD_MS 60000UL

#if HYDRO_SINGLE_EWMA
static DetEWMA g_det;
#else
static DetCombo g_det;
#endif

static void hydro_begin(void) {
#if HYDRO_SINGLE_EWMA
    det_ewma_init(&g_det, HYDRO_DIM);
#else
    det_combo_init(
        &g_det,
        HYDRO_DIM,
        HYDRO_USE_Z,
        HYDRO_USE_CUSUM,
        HYDRO_USE_STUCK,
        HYDRO_USE_MAHA,
        HYDRO_VOTE2
    );
#endif
}

/* Return 1 when the selected online detector flags this sample. */
static int hydro_step(const float *x) {
#if HYDRO_SINGLE_EWMA
    return det_ewma_step(&g_det, x);
#else
    return det_combo_step(&g_det, x);
#endif
}

void setup() {
    Serial.begin(115200);
    hydro_begin();
    Serial.println("ms,alarm,ec,waterTemp");
}

void loop() {
    float x[HYDRO_DIM];
    /* Replace these two lines with the live EC and water-temperature reads. */
    x[0] = 0.0f;
    x[1] = 0.0f;

    int alarm = hydro_step(x);
    Serial.print(millis());
    Serial.print(',');
    Serial.print(alarm);
    Serial.print(',');
    Serial.print(x[0], 3);
    Serial.print(',');
    Serial.println(x[1], 3);

    delay(HYDRO_PERIOD_MS);
}
