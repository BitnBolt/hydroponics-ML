"""Node channel maps and cascade settings.

Primary detector is EWMA (not Isolation Forest): it won the TinyML comparison
under a 2% false-alarm cap. Secondary is a Random Forest on window features
(same role as XGBoost/RF in the framework slide).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_OWN = ROOT / "data" / "own"
DATA_PUBLIC = ROOT / "data" / "public"
MODEL_DIR = ROOT / "models" / "cascade"
RESULT_DIR = ROOT / "results" / "cascade_final"

GAP_S = 600
FAULT_LEN = 40
N_ONSETS = 8
WINDOW = 40
EWMA_ALPHA = 0.05
RING = 256
READY_MIN = 32

# Coarse labels for stage 2 (framework slide fault types).
FINE_TO_COARSE = {
    "bias_up": "bias",
    "bias_down": "bias",
    "drift_up": "drift",
    "drift_down": "drift",
    "precision": "precision",
    "spike": "spike",
    "stuck": "stuck",
}
CLASSES = ["bias", "drift", "precision", "spike", "stuck"]
FAULTS = list(FINE_TO_COARSE.keys())

NODES = {
    "NFADS": {
        "file": DATA_OWN / "test.nfads.csv",
        "channels": ["ec", "waterTemp"],
        "time": "createdAt",
        # TDS is derived from EC on this board. pH is dead. Flow is boolean/off.
        "skip": ["tds", "ph", "waterFlow"],
    },
    "EMS": {
        "file": DATA_OWN / "test.ems.csv",
        "channels": ["dht22Temp", "dht22Moisture", "pressure"],
        "time": "createdAt",
        # O2 mostly stuck at 0; CO2 almost empty in the export.
        "skip": ["oxygen", "carbonDioxide"],
    },
    "LMS": {
        "file": DATA_OWN / "test.lms.csv",
        "channels": ["bh1750", "ldr", "tsl2591"],
        "time": "createdAt",
        "skip": [],
    },
}
