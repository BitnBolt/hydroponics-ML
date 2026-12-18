# Hydroponics anomaly detection

Two-stage cascade for NFADS, EMS, and LMS: **EWMA alarms**, then a **Random Forest** names the fault type. TinyML comparison and ESP32 EWMA firmware live alongside.

## Final cascade (start here)

```bash
pip install -r requirements.txt
python -m cascade.run_all
```

Details: [`cascade/README.md`](cascade/README.md). Report: [`results/cascade_final/REPORT.md`](results/cascade_final/REPORT.md).

| Stage | Model | Role |
|---|---|---|
| 1 | EWMA | Is this sample anomalous? |
| 2 | Random Forest | bias / drift / precision / spike / stuck |

Isolation Forest (from the framework slide) was measured and loses on false alarms here (~22% vs EWMA ~0.8%).

## Layout

| Path | What it is |
|---|---|
| `cascade/` | **Final codebase** — preprocess, train, evaluate, score |
| `models/cascade/` | Trained stage-2 Random Forest |
| `results/cascade_final/` | Evaluation + scored NFADS/EMS/LMS CSVs |
| `study/` | TinyML comparison that selected EWMA |
| `firmware/hydro_node/` | ESP32 EWMA sketch |
| `results/show/` | Meeting figures |
| `data/` | Own node exports + public check sets |
