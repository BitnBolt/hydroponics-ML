# Online TinyML anomaly detection for a hydroponic sensor node

## Claim

The result of this study is which online detector, alone or as a small group, should run on an ESP32 for these hydroponic streams. The detector keeps a running reference and raises an alarm when the score exceeds the second-largest score in a ring of the last 256 scores. The reference is updated on every sample. Stopping the update at the first alarm latches the detector when the crop or the room drifts. Fault samples are not used as labelled training rows.

## What was available

This scored run did not use the nutrient or climate exports, so EC, pump state, air temperature, humidity, oxygen, and pressure are not in the table. The SmartHydroKit archive (doi:10.17632/wwrd59md8n.1) contains manuscript figures and no sensor table, so it was not used. pH and TDS below come from a public pond dataset in which those two sensors are separate instruments. That is different from the BitnBolt nutrient node, where TDS is computed from the EC probe.

- **pond_ph_tds_temp** (118286 rows, channels water_pH, TDS, water_temp). Public aquaponic NFT pond. Independent pH, TDS, and water temperature. Siswanto et al., Mendeley Data, doi:10.17632/yd36bx6f8f.2, file pond_iot_2023.csv (filtered normal-operation table).
- **lettuce_tds** (4320 rows, channels TDS). Public hydroponic lettuce nutrient series, one TDS channel, ESP32. Lena, Mendeley Data, doi:10.17632/kjkpy2zv7m.1.
- **bitnbolt_lms** (1229 rows, channels bh1750, ldr, tsl2591). BitnBolt light node. Own log. No nutrient channels in this file. test.lms.csv recorded by the LMS node.

## Detectors

Single models: per-channel z-score (Welford), EWMA (alpha 0.05), CUSUM (allowance 0.5), full-covariance Mahalanobis, a stuck-run counter, and half-space trees (8 trees, height 5, window 128; Tan, Ting and Liu, 2011). Groups: OR of z-score and CUSUM; OR of z-score, CUSUM and stuck; OR of CUSUM and Mahalanobis; OR of z-score, CUSUM, stuck and Mahalanobis; and a 2-of-3 vote of z-score, CUSUM and Mahalanobis. State size includes the 256-score ring (1 KB per member).

## How a fault was scored

The first half of each stream is normal warm-up. On the second half, eight short episodes of 40 samples are corrupted, one channel at a time. Spreading a fault across the rest of a long record made chance alarms look like detections, so the drift now reaches its full size inside the 40-sample episode. Magnitudes follow the existing project injection: bias ±15% of the warm-up mean, drift out to 20% of that mean, extra noise of 0.25 standard deviations, two spikes of 5 standard deviations, and a reading frozen at the first sample of the episode. A persistent fault counts as detected if any sample in the episode alarms. A spike counts if the spiked sample or the next two samples alarm. Skill subtracts the fraction of those same windows that already alarm when no fault is injected. Clean false alarms are the alarm rate on the unmodified second half.

## Selection rule

eligible: clean false-alarm rate <= 0.02 and skill > 0, then highest skill.
 Ties then prefer a higher episode hit rate, a lower false-alarm rate, a shorter delay, and a smaller state.

## Results

| Model | Skill | Episode hit rate | Chance windows | Median delay (samples) | Clean false-alarm rate | State (bytes) |
|---|---:|---:|---:|---:|---:|---:|
| ewma | 0.349 | 0.474 | 0.125 | 0.0 | 0.0077 | 1060 |
| zscore | 0.212 | 0.421 | 0.208 | 2.2 | 0.0048 | 1060 |
| mahalanobis | 0.204 | 0.538 | 0.333 | 2.3 | 0.0195 | 1084 |
| vote2_z_cusum_maha | 0.190 | 0.440 | 0.250 | 2.3 | 0.0075 | 3228 |
| hst | 0.145 | 0.270 | 0.125 | 1.8 | 0.0146 | 8112 |
| or_z_cusum_stuck | 0.101 | 0.685 | 0.583 | 4.0 | 0.3555 | 3204 |
| or_z_cusum_stuck_maha | 0.095 | 0.762 | 0.667 | 1.3 | 0.3687 | 4288 |
| cusum | 0.036 | 0.327 | 0.292 | 15.0 | 0.3366 | 1084 |
| or_cusum_mahalanobis | 0.034 | 0.617 | 0.583 | 1.7 | 0.3529 | 2168 |
| or_z_cusum | 0.018 | 0.518 | 0.500 | 1.7 | 0.3398 | 2144 |
| stuck | 0.008 | 0.300 | 0.292 | 4.0 | 0.1109 | 1060 |

**Selected for the ESP32 port:** `ewma` (skill 0.349, episode hit rate 0.474, chance windows 0.125, clean false-alarm rate 0.0077, median delay 0.0 samples, state 1060 bytes).

This skill is below one half. The port is still the best candidate under the rule above, and it should not be described as a solved detector.

### Recall by fault type

| Model | bias_up | bias_down | drift_up | drift_down | precision | spike | stuck |
|---|---:|---:|---:|---:|---:|---:|---:|
| cusum | 0.38 | 0.39 | 0.38 | 0.43 | 0.38 | 0.38 | 0.38 |
| ewma | 0.57 | 0.68 | 0.43 | 0.43 | 0.45 | 0.80 | 0.12 |
| hst | 0.32 | 0.43 | 0.30 | 0.43 | 0.38 | 0.38 | 0.12 |
| mahalanobis | 0.50 | 0.57 | 0.54 | 0.62 | 0.59 | 0.77 | 0.18 |
| or_cusum_mahalanobis | 0.52 | 0.66 | 0.54 | 0.71 | 0.75 | 0.79 | 0.52 |
| or_z_cusum | 0.43 | 0.52 | 0.43 | 0.57 | 0.54 | 0.68 | 0.43 |
| or_z_cusum_stuck | 0.61 | 0.70 | 0.52 | 0.66 | 0.62 | 0.71 | 0.95 |
| or_z_cusum_stuck_maha | 0.68 | 0.80 | 0.62 | 0.79 | 0.80 | 0.82 | 0.95 |
| stuck | 0.34 | 0.32 | 0.29 | 0.29 | 0.23 | 0.14 | 0.73 |
| vote2_z_cusum_maha | 0.41 | 0.43 | 0.43 | 0.46 | 0.41 | 0.66 | 0.09 |
| zscore | 0.39 | 0.41 | 0.39 | 0.45 | 0.36 | 0.66 | 0.05 |

### Recall by dataset

| Model | bitnbolt_lms | lettuce_tds | pond_ph_tds_temp |
|---|---:|---:|---:|
| cusum | 0.00 | 0.12 | 0.86 |
| ewma | 0.40 | 0.39 | 0.63 |
| hst | 0.27 | 0.04 | 0.50 |
| mahalanobis | 0.33 | 0.54 | 0.75 |
| or_cusum_mahalanobis | 0.33 | 0.54 | 0.99 |
| or_z_cusum | 0.04 | 0.54 | 0.98 |
| or_z_cusum_stuck | 0.36 | 0.70 | 0.99 |
| or_z_cusum_stuck_maha | 0.60 | 0.70 | 0.99 |
| stuck | 0.33 | 0.18 | 0.39 |
| vote2_z_cusum_maha | 0.04 | 0.54 | 0.75 |
| zscore | 0.04 | 0.54 | 0.69 |

## What this does not show

These streams are not the BitnBolt nutrient and climate logs. Pump-aware dosing, EC, and the dead pH channel on the nutrient node are untested here. The pond file was published already restricted to a normal operating band, so the model never had to ignore raw dropouts during warm-up. The ESP32 sources implement the same recurrences in float32; the board itself was not flashed. Half-space trees are in the comparison. They are included in the C port only if they are the selected winner.
