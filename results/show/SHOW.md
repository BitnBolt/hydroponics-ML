# Meeting pack

## Final combo (what we chose)

| Stage | Model | Job |
|---|---|---|
| **1 — Alarm** | **EWMA** | Is this reading odd? Yes/no. |
| **2 — Classify** | **Random Forest** | If yes: bias, drift, precision, spike, or stuck? |

Same cascade on **NFADS**, **EMS**, and **LMS**.

Run: `python -m cascade.run_all`  
Full report: `results/cascade_final/REPORT.md`

---

## Why this combo

We need two jobs, not one.

1. **Catch odd readings without crying wolf** on a small MCU (or on stored logs the same way).
2. **Name the fault** after an alarm, so the paper/system can say *what* went wrong.

**Stage 1 = EWMA** because, among charts small enough for an ESP32, it gave the best **skill under a 2% false-alarm cap**. Skill 0.38, clean false alarms **0.75%**, about **1 KB** of memory. It keeps learning online (no big offline “normal” bank required to raise the alarm).

**Stage 2 = Random Forest** because once EWMA fires, a short window of features can tell fault *types* apart. On those alarms, RF typed the fault correctly about **96%** of the time. Hand-written rules only reached about **70%**. One RF for all three nodes is enough (we do not need a separate XGBoost only for NFADS).

**Why both together:** EWMA alone cannot name the fault. RF alone is not our online TinyML alarm. Alarm first, then classify — same shape as the framework slide.

---

## Why we rejected the others

### Stage 1 candidates we rejected

| Rejected | Why |
|---|---|
| **Isolation Forest** (slide primary) | On the same planted-fault protocol it hit fewer faults (**0.48** vs EWMA **0.64**) and false-alarmed far more (**~22%** vs EWMA **~0.8%**). Too noisy as the live alarm. See `9_ewma_vs_iforest.png`. |
| **OR combinations** (z-score + CUSUM + …) | Catch more planted faults on paper, but clean false alarms jump to **~40–47%**. Fail the 2% rule. |
| **CUSUM alone** | Clean false alarms **~42%**. Unusable as a quiet alarm. |
| **Stuck counter alone** | Skill ≈ **0** — almost no better than chance. |
| **Half-space trees (HST)** | Heavier (**~8 KB**), weaker skill than EWMA, false alarms just over 2%. |
| **Mahalanobis alone** | Strong hits, but clean false alarms **~2.5%** — just outside our cap. |
| **Z-score / 2-of-3 vote** | Under 2% FAR, but **lower skill** than EWMA (0.26 / 0.27 vs **0.38**). |

Rule we fixed before picking a favourite: **false alarms ≤ 2%, then highest skill.** Only EWMA, vote2, and z-score passed; **EWMA won**.

### Stage 2 candidates we rejected

| Rejected | Why |
|---|---|
| **Hand rules only** | Same features, but type accuracy **~70%** vs RF **~96%**. Kept only as a tiny fallback idea, not the chosen classifier. |
| **Separate XGBoost for NFADS + RF for others** (slide) | Extra complexity for no measured gain here. One RF on the same seven features works for all three nodes. |
| **Skipping stage 2** | An alarm without a type does not answer “what failed?” |

---

## Figures in this folder

| File | What to say |
|---|---|
| `1_model_choice.png` | Quiet TinyML charts: EWMA is the stage-1 winner. |
| `2_what_ewma_catches.png` | Stage 1: spikes/bias strong; stuck still weak. |
| `4_results_all_nodes.png` | Same EWMA on all three nodes. |
| `5_nfads.png` / `6_ems.png` / `7_lms.png` | Example traces. |
| `9_ewma_vs_iforest.png` | Why not Isolation Forest as primary. |
| `10_classify_rf.png` | Stage-2 confusion: RF names the type. |

---

## Plain words for the table fields

| Field | Means |
|---|---|
| Hit rate | Of planted fake faults, what share did the alarm catch? |
| Skill | Hit rate minus lucky alarms. |
| Clean false alarms | How often it cries wolf on normal data. |
| fault_type | After an alarm: which kind of fault. |
