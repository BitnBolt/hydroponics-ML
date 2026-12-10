# Hydroponics anomaly detection

Online detectors small enough for an ESP32. The comparison, the selected chart, and the firmware live in this folder.

## Layout

| Path | What it is |
|---|---|
| `anomaly_detection.ipynb` | Rerun the comparison and read the table |
| `study/` | Detector code and the comparison script |
| `firmware/hydro_node/` | ESP32 sketch. `winner.h` names the selected chart |
| `firmware/host/` | Check that the C sketch and the Python detectors raise the same alarms |
| `results/` | Scores, figure, and the paper text |
| `data/public/` | Pond pH–TDS–temperature series and the lettuce TDS series |
| `data/own/test.lms.csv` | Light-node log used in the scored run |
| `data/own/test.nfads.csv` | Nutrient-node export. EC and water temperature, continuous stretches |
| `data/own/test.ems.csv` | Climate-node export. Air temperature, humidity, and pressure |
| `data/own/sessions/` | Short side-by-side calibration logs |

## Run

```bash
pip install -r requirements.txt
python study/run_study.py
```

The selected chart is an exponentially weighted moving average. Details and the comparison table are in `results/paper_results.md`.
