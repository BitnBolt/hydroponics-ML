# Final cascade evaluation

## Framework mapping

| Slide block | This codebase |
|---|---|
| Primary model (Isolation Forest on slide) | **EWMA** — better false-alarm behaviour here |
| Secondary (XGB / RF on slide) | **Random Forest** on window features |
| Three nodes | NFADS, EMS, LMS |
| Inject 5 fault types | bias, drift, precision, spike, stuck |

## Stage 1

- EWMA planted-fault hit rate: **0.637**, clean FAR **0.0076**
- Isolation Forest hit rate: **0.477**, clean FAR **0.2159**

## Stage 2 (only when EWMA alarms)

- Random Forest type accuracy: **0.959**
- Rule fallback type accuracy: **0.703**

Keep EWMA as stage 1 (lower false alarms than Isolation Forest on this protocol). Keep Random Forest as stage 2 (higher type accuracy than hand rules).
