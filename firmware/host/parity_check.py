"""Print alarm bits for the same series encoded in test_parity.c."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "study"))

from online_detectors import CUSUM, EWMA, Mahalanobis, StuckRun, ZScore, combo_alarm, Combo, clone

series = np.zeros(400, dtype=np.float32)
s = np.uint32(1)
for i in range(400):
    s = np.uint32((int(s) * 1664525 + 1013904223) & 0xFFFFFFFF)
    series[i] = np.float32(7.0 + ((int(s) >> 16) % 200 - 100) / 5000.0)
series[320:] += np.float32(1.5)


def dump(name, det):
    alarms = []
    x = series.reshape(-1, 1)
    for i in range(len(series)):
        if isinstance(det, Combo):
            alarms.append(int(combo_alarm(det, x[i])))
        else:
            from online_detectors import step

            alarms.append(int(step(det, x[i])))
    print(name, " ".join(str(a) for a in alarms))
    print("#", name, "alarms", sum(alarms))


if __name__ == "__main__":
    dump("zscore", ZScore(1))
    dump("ewma", EWMA(1))
    dump("cusum", CUSUM(1))
    dump("mahalanobis", Mahalanobis(1))
    dump("stuck", StuckRun(1))
    members = [ZScore(1), CUSUM(1), StuckRun(1)]
    dump("or_z_cusum_stuck", Combo("or_z_cusum_stuck", members, "or"))
