"""Train, evaluate, and score NFADS / EMS / LMS with the final cascade."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cascade.config import NODES, RESULT_DIR  # noqa: E402
from cascade.evaluate import main as evaluate_main  # noqa: E402
from cascade.nodes import load_node  # noqa: E402
from cascade.pipeline import score_dataframe  # noqa: E402
from cascade.stage2 import Stage2  # noqa: E402
from cascade.train import main as train_main  # noqa: E402


def score_nodes() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    stage2 = Stage2.from_disk()
    for node in NODES:
        print(f"score {node}", flush=True)
        df = load_node(node)
        out = score_dataframe(df, node, stage2=stage2)
        path = RESULT_DIR / f"{node.lower()}_cascade.csv"
        out.to_csv(path, index=False)
        alarms = out[out["anomaly"] == 1]
        print(
            f"  rows {len(out)}  alarms {len(alarms)}  "
            f"types {alarms['fault_type'].value_counts().to_dict()}",
            flush=True,
        )


def main() -> None:
    train_main()
    evaluate_main()
    score_nodes()
    print("done →", RESULT_DIR, flush=True)


if __name__ == "__main__":
    main()
