# ML work without the firmware

The nutrient board already stored its readings on `hydroponics.bitnbolt.in`. Scoring those exports does not need the ESP32 sketch. The chart is the same exponentially weighted moving average selected in `firmware/hydro_node/winner.h` (alpha 0.05, alarm when the score exceeds the second-largest of the last 256 scores).

This pass is the chart’s opinion of the stored logs. A `1` is not a confirmed crop fault. Nobody labelled the incidents.

## Score the exports

From the project folder:

```bash
python study/score_export.py
```

A newer download uses the same columns and the same command with paths:

```bash
python study/score_export.py --nfads path\to\nfads.csv --ems path\to\ems.csv
```

The nutrient file needs `createdAt`, `ec`, `waterTemp`. The climate file needs `createdAt`, `dht22Temp`, `dht22Moisture`, `pressure`. TDS, pH, water flow, oxygen, carbon dioxide, and the on/off flags are not inputs.

What the script does with each file:

1. Sort by time.
2. A gap longer than 10 minutes starts a new chart. That gap is a power-off, and the on-device memory would have been empty too.
3. An impossible reading is marked `anomaly = 1` and is not taught to the chart. For the nutrient node that is water temperature outside −5 °C to 60 °C (the −127 °C disconnect) or a negative EC. For climate it is a temperature, humidity, or pressure outside a physical room range.
4. Every other sample is fed to the EWMA. The first samples of a stretch stay `anomaly = 0` until the chart has 32 updates and a full ring of 256 scores, about 288 good samples.

## What the current exports show

| Export | Rows | Stretches | Warmup rows | Impossible readings | Chart alarms | Chart alarm rate on scored rows |
|---|---:|---:|---:|---:|---:|---:|
| Nutrient, Jun 2025 – Mar 2026 | 153,805 | 254 | 33,127 | 18,427 | 834 | 0.62% |
| Climate, Jun 2025 – May 2026 | 27,548 | 241 | 14,880 | 330 | 111 | 0.41% |

The nutrient impossible readings are 12,119 disconnected temperature samples and 6,760 negative EC samples. Some rows are both. The chart-alarm rate on the remaining rows matches the false-alarm rate from the comparison (about 0.7%).

Outputs:

- `results/scored/nfads_ewma.csv` — `createdAt`, `ec`, `waterTemp`, `anomaly`, `score`, `reason`, `stretch`
- `results/scored/ems_ewma.csv` — the climate columns plus the same alarm columns
- `results/scored/summary.csv`
- `results/scored/fig_export_alarms.png` — daily counts

`reason` is one of:

- `warmup` — the stretch is still filling memory, so the row cannot alarm
- `clear` — scored, and below the threshold
- `chart` — the EWMA raised the alarm
- `bad_reading` — impossible sample, excluded from learning

On the longest nutrient night (19–20 Sep 2025, 10,555 posts) the chart fired 80 times and 244 rows were impossible readings. Those 80 are places to inspect EC and water temperature. They are still not labelled faults.

## When a new day of site data arrives

Export the raw NFADS rows from the site, not the chart view. The chart view collapses a day to 50 averaged points. The raw file must include `createdAt`, `ec`, and `waterTemp`. Run `score_export.py` on that file. The early rows of a continuous day should be `warmup`, then `clear`, with `chart` only where the score crosses the ring threshold.

## Later, when the board is available

Copy `firmware/hydro_node/detector.c`, `detector.h`, and `winner.h` into the existing nutrient sketch. Call `det_ewma_step` on the same `ec` and `waterTemp` already posted to `/api/nfads`, and add `anomaly` as `0` or `1` on that JSON. Leave the board powered for the whole day, because a reset clears the chart. Until that sketch is flashed, the CSV from this script is the scored result.
