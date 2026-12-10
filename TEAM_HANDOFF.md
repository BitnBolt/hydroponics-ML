# Task: anomaly chart on the nutrient node

The existing exports are already scored without the board. That result is in `IMPLEMENTATION.md` and `results/scored/`. The steps below are for when the firmware is available.

The model is already chosen. It is one exponentially weighted moving average. The code is in `firmware/hydro_node/` (`hydro_node.ino`, `detector.c`, `detector.h`, `winner.h`). Do not swap in another algorithm.

The boards already post to `hydroponics.bitnbolt.in`. Do not build a new logger. Score the same reading the node already sends.

## Firmware team — nutrient node first

1. On each sample already posted to `/api/nfads`, run the chart on two numbers only:
   - `ec`
   - `waterTemp`
2. Do not feed these fields into the chart:
   - `tds` — it is calculated from EC
   - `ph` — it is stuck at 0 in the current data
   - `waterFlow` — it is only on/off, and it has been off in the stored data
   - pump, valve, peltier, and compressor flags
3. Add one field to that same JSON body: `anomaly` as `0` or `1`.
4. Keep the node powered and posting for one full day without a reset. The chart learns on the device. It cannot alarm for about the first 288 samples, because it fills its memory first. Do not restart the board during the day, or that memory clears.
5. Call the chart inside the existing post loop. Do not add a second timer.

## Web team — hydroponics.bitnbolt.in

1. Accept `anomaly` on `POST /api/nfads` and store it on the NFADS document.
2. When `anomaly` changes from `0` to `1`, create a notification through the existing `POST /api/notification` path with `module: "NFADS"`. The messages on the nutrient page are still fixed sample text. Replace those with the stored notifications.
3. After the one-day run, export that day’s NFADS rows: `createdAt`, `ec`, `waterTemp`, `anomaly`. Send that file back. That file is the check. A serial log is not required.

## Later — climate and light

Climate (`/api/ems`) and light (`/api/lms`) use the same chart later, each on its own node.

- Climate inputs: air temperature, humidity, pressure. Leave oxygen and carbon dioxide out until those sensors actually move. In the current export, oxygen is mostly 0 and carbon dioxide has two samples.
- Light inputs: BH1750, LDR, TSL2591.

On/off flags stay out of the chart on those nodes too.

## Done

The nutrient node posts `ec`, `waterTemp`, and `anomaly` for one continuous day, the site stores that alarm, and the day’s export is sent back.
