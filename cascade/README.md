# Final cascade codebase

Two-stage anomaly detection for **NFADS**, **EMS**, and **LMS**, matching the framework slide’s shape, with better models where our measurements say so.

```
sensors → validity + median filter → EWMA (alarm?) → Random Forest (type) → alert
```

## What matches the slide

| Slide | This code |
|---|---|
| Three subsystem nodes | `NFADS`, `EMS`, `LMS` in `config.py` |
| Edge pre-processing | `preprocess.py` (validity, median filter, stretch gaps) |
| Primary → anomaly? → secondary | `pipeline.py` |
| Five fault types | bias, drift, precision, spike, stuck |
| Offline: log → inject → train | `train.py` + `faults.py` |

## What we changed (and why)

| Slide | Choice here | Why |
|---|---|---|
| Primary = Isolation Forest | **EWMA** | Won the TinyML comparison under a ≤2% false-alarm rule; IF is still measured in `evaluate.py` |
| Secondary = XGBoost (NFADS) / RF (others) | **One Random Forest** for all nodes | Same features; RF is enough and simpler to ship; beats hand rules |
| Safe actuator holds | Not executed | Physical setup destroyed; cascade writes `anomaly` + `fault_type` only |

## Run

From the project root:

```bash
pip install -r requirements.txt
python -m cascade.run_all
```

Or step by step:

```bash
python -m cascade.train
python -m cascade.evaluate
```

## Outputs

| Path | Content |
|---|---|
| `models/cascade/stage2_rf.joblib` | Trained stage-2 Random Forest |
| `results/cascade_final/REPORT.md` | Evaluation write-up |
| `results/cascade_final/fig_stage1_ewma_vs_iforest.png` | EWMA vs Isolation Forest |
| `results/cascade_final/fig_confusion_rf.png` | Type confusion (RF) |
| `results/cascade_final/nfads_cascade.csv` (and ems/lms) | Scored exports |

## Use in code

```python
from cascade.nodes import load_node
from cascade.pipeline import score_dataframe
from cascade.stage2 import Stage2

df = load_node("NFADS")
out = score_dataframe(df, "NFADS", stage2=Stage2.from_disk())
# columns: anomaly (0/1), fault_type (normal|bias|drift|precision|spike|stuck|bad_reading)
```

Firmware for stage 1 remains in `firmware/hydro_node/` (EWMA). Stage 2 RF can be exported later with `emlearn` / `m2cgen` when a board is available; until then use the Python scorer on stored logs.
