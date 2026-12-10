# Online TinyML anomaly detection for a hydroponic sensor node

## Claim

The result of this study is which online detector, alone or as a small group, should run on an ESP32 for these hydroponic streams. The detector keeps a running reference and raises an alarm when the score exceeds the second-largest score in a ring of the last 256 scores. The reference is updated on every sample. Stopping the update at the first alarm latches the detector when the crop or the room drifts. Fault samples are not used as labelled training rows.

## What was available

The nutrient and climate exports are included as continuous stretches: a gap longer than 10 minutes starts a new stretch, and only the longest stretches with at least 600 rows are scored. TDS is not a second nutrient sensor on this node. pH, water flow, carbon dioxide, and oxygen are left out because those channels are stuck or almost empty in the export. Pump, fan, and valve flags are left out. The SmartHydroKit archive (doi:10.17632/wwrd59md8n.1) contains manuscript figures and no sensor table, so it was not used. pH and TDS on the public pond file are separate instruments. That is different from the BitnBolt nutrient node, where TDS is computed from the EC probe.

- **pond_ph_tds_temp** (118286 rows, channels water_pH, TDS, water_temp). Public aquaponic NFT pond. Independent pH, TDS, and water temperature. Siswanto et al., Mendeley Data, doi:10.17632/yd36bx6f8f.2, file pond_iot_2023.csv (filtered normal-operation table).
- **lettuce_tds** (4320 rows, channels TDS). Public hydroponic lettuce nutrient series, one TDS channel, ESP32. Lena, Mendeley Data, doi:10.17632/kjkpy2zv7m.1.
- **bitnbolt_lms** (1229 rows, channels bh1750, ldr, tsl2591). BitnBolt light node. Own log. No nutrient channels in this file. test.lms.csv recorded by the LMS node.
- **bitnbolt_nfads** (33834 rows across 4 stretches, median spacing 4.2 s, channels ec, waterTemp). BitnBolt nutrient node, longest continuous stretches of the existing export. TDS is left out because it is calculated from EC. pH is left out (1 non-zero sample). waterFlow and the pump flags are left out. Rows with water temperature at -127 or a negative EC are left out. test.nfads.csv from hydroponics.bitnbolt.in.
- **bitnbolt_ems** (8906 rows across 4 stretches, median spacing 11.7 s, channels dht22Temp, dht22Moisture, pressure). BitnBolt climate node, longest continuous stretches of the existing export. Carbon dioxide is left out (2 samples). Oxygen is left out (92% of its readings are 0). Fan and pump flags are left out. test.ems.csv from hydroponics.bitnbolt.in.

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
| ewma | 0.383 | 0.558 | 0.175 | 0.0 | 0.0075 | 1060 |
| mahalanobis | 0.346 | 0.646 | 0.300 | 1.4 | 0.0247 | 1084 |
| vote2_z_cusum_maha | 0.273 | 0.561 | 0.287 | 1.4 | 0.0172 | 3228 |
| zscore | 0.264 | 0.533 | 0.269 | 1.3 | 0.0188 | 1060 |
| hst | 0.148 | 0.280 | 0.131 | 2.1 | 0.0241 | 8112 |
| or_z_cusum_stuck_maha | 0.110 | 0.842 | 0.731 | 0.8 | 0.4665 | 4288 |
| or_cusum_mahalanobis | 0.098 | 0.742 | 0.644 | 1.0 | 0.4401 | 2168 |
| or_z_cusum_stuck | 0.094 | 0.775 | 0.681 | 2.4 | 0.4561 | 3204 |
| or_z_cusum | 0.054 | 0.660 | 0.606 | 1.0 | 0.4338 | 2144 |
| cusum | 0.023 | 0.435 | 0.412 | 7.5 | 0.4207 | 1084 |
| stuck | -0.001 | 0.280 | 0.281 | 7.2 | 0.0907 | 1060 |

**Selected for the ESP32 port:** `ewma` (skill 0.383, episode hit rate 0.558, chance windows 0.175, clean false-alarm rate 0.0075, median delay 0.0 samples, state 1060 bytes).

This skill is below one half. The port is still the best candidate under the rule above, and it should not be described as a solved detector.

### Recall by fault type

| Model | bias_up | bias_down | drift_up | drift_down | precision | spike | stuck |
|---|---:|---:|---:|---:|---:|---:|---:|
| cusum | 0.48 | 0.55 | 0.58 | 0.58 | 0.52 | 0.48 | 0.51 |
| ewma | 0.84 | 0.88 | 0.52 | 0.54 | 0.58 | 0.94 | 0.14 |
| hst | 0.32 | 0.33 | 0.32 | 0.33 | 0.24 | 0.43 | 0.11 |
| mahalanobis | 0.81 | 0.85 | 0.85 | 0.88 | 0.68 | 0.90 | 0.21 |
| or_cusum_mahalanobis | 0.83 | 0.90 | 0.87 | 0.92 | 0.86 | 0.94 | 0.65 |
| or_z_cusum | 0.74 | 0.79 | 0.77 | 0.81 | 0.74 | 0.91 | 0.63 |
| or_z_cusum_stuck | 0.81 | 0.85 | 0.81 | 0.86 | 0.78 | 0.92 | 0.88 |
| or_z_cusum_stuck_maha | 0.88 | 0.94 | 0.90 | 0.94 | 0.88 | 0.95 | 0.90 |
| stuck | 0.26 | 0.25 | 0.22 | 0.22 | 0.19 | 0.10 | 0.69 |
| vote2_z_cusum_maha | 0.69 | 0.71 | 0.74 | 0.77 | 0.56 | 0.88 | 0.22 |
| zscore | 0.66 | 0.68 | 0.68 | 0.71 | 0.48 | 0.88 | 0.21 |

### Recall by dataset

| Model | bitnbolt_ems | bitnbolt_lms | bitnbolt_nfads | lettuce_tds | pond_ph_tds_temp |
|---|---:|---:|---:|---:|---:|
| cusum | 0.50 | 0.00 | 0.69 | 0.12 | 0.86 |
| ewma | 0.68 | 0.40 | 0.68 | 0.39 | 0.63 |
| hst | 0.24 | 0.27 | 0.35 | 0.04 | 0.50 |
| mahalanobis | 0.84 | 0.33 | 0.78 | 0.54 | 0.75 |
| or_cusum_mahalanobis | 0.92 | 0.33 | 0.94 | 0.54 | 0.99 |
| or_z_cusum | 0.81 | 0.04 | 0.94 | 0.54 | 0.98 |
| or_z_cusum_stuck | 0.86 | 0.36 | 0.96 | 0.70 | 0.99 |
| or_z_cusum_stuck_maha | 0.95 | 0.60 | 0.97 | 0.70 | 0.99 |
| stuck | 0.27 | 0.33 | 0.23 | 0.18 | 0.39 |
| vote2_z_cusum_maha | 0.71 | 0.04 | 0.77 | 0.54 | 0.75 |
| zscore | 0.65 | 0.04 | 0.75 | 0.54 | 0.69 |

## What this does not show

The faults are still injected. The export has no labelled incident, so a hit is not a confirmed farm event. Multi-day gaps are not crossed, because a gap of days would look like a sudden change. The dead pH channel, the derived TDS value, the empty carbon-dioxide channel, and oxygen (mostly stuck at 0) are not in the scored channels. The pond file was published already restricted to a normal operating band. The ESP32 sources implement the same recurrences in float32; the board itself was not flashed. Half-space trees are in the comparison. They are included in the C port only if they are the selected winner.
