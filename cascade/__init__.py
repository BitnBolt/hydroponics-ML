"""Two-stage TinyML cascade for hydroponic sensor nodes.

Stage 1: EWMA alarm (selected over Isolation Forest for this system).
Stage 2: Random Forest fault type (bias, drift, precision, spike, stuck).
"""

from cascade.pipeline import Cascade, score_dataframe
from cascade.stage1 import EWMAAlarm
from cascade.stage2 import Stage2

__all__ = ["Cascade", "EWMAAlarm", "Stage2", "score_dataframe"]
