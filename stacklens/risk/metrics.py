"""다이 위험 평가 지표.

정의는 scripts/train_risk.py(v1)와 같다. v1 결과 파일을 다시 만들지 않도록 v1 스크립트는
그대로 두고, 운영 계층(stacklens/ops)과 이후 실험은 이 모듈을 쓴다.
tests/test_risk_metrics.py가 작은 예제로 정의를 고정한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def within_wafer_auc(score, y, wid) -> tuple[float, int]:
    """두 클래스가 모두 있는 웨이퍼마다 AUC를 구해 평균한다 (웨이퍼 간 차이를 제거한 순위 능력)."""
    df = pd.DataFrame({"s": score, "y": y, "w": wid})
    aucs = [roc_auc_score(g.y, g.s) for _, g in df.groupby("w") if 0 < g.y.sum() < len(g)]
    if not aucs:
        return float("nan"), 0
    return float(np.mean(aucs)), len(aucs)


def capture_at_top(score, y, wid, frac: float = 0.05) -> float:
    """웨이퍼마다 위험 상위 frac 다이가 그 웨이퍼 불량의 몇 %를 담는가 (평균, 불량이 있는 웨이퍼만)."""
    df = pd.DataFrame({"s": score, "y": y, "w": wid})
    caps = []
    for _, g in df.groupby("w"):
        nf = g.y.sum()
        if nf == 0 or nf == len(g):
            continue
        k = max(1, int(round(len(g) * frac)))
        caps.append(g.nlargest(k, "s").y.sum() / nf)
    return float(np.mean(caps)) if caps else float("nan")
