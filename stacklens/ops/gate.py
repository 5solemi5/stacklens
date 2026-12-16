"""교체 게이트 — 재학습을 자동화하는 것이 아니라 재학습을 통제한다.

후보(challenger)는 챔피언과 같은 배치를 그림자로 채점한다. 판정 로그에는 챔피언 결과만 남고,
게이트는 그 그림자 결과로 다섯 조건을 본다. 모두 통과해야 승격한다.

G1 미래 성능   후보가 아직 학습에 쓰지 않은 배치에서 웨이퍼 내 AUC가 챔피언보다 +δ 이상
G2 회귀 없음   고정 기준셋에서 챔피언 대비 −ε 넘게 떨어지지 않음 (전체, 그리고 제품 크기별)
G3 누수 없음   가린 다이 값을 뒤집어도 후보 예측이 그대로 (v1 불변식)
G4 현장 혼란   같은 웨이퍼의 판정이 바뀌는 비율 ≤ κ. 넘으면 기각이 아니라 "사람 승인 필요"
G5 돈          REAL-proxy 16단 양품 스택당 비용이 챔피언보다 나빠지지 않음

임계값은 가정값이다. 근거와 민감도는 docs/design/0001-ops-loop.md.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from stacklens.risk.features import K_FOLDS, fold_assignment


@dataclass(frozen=True)
class GateThresholds:
    delta: float = 0.005  # G1
    eps: float = 0.01  # G2
    min_wafers_per_size: int = 30  # G2 제품별 비교에 필요한 최소 웨이퍼 수
    leak_tol: float = 1e-9  # G3
    kappa: float = 0.10  # G4
    cost_tol: float = 0.0  # G5 허용 악화율


DEFAULT_GATE = GateThresholds()


@dataclass
class Check:
    name: str
    passed: bool
    value: float
    threshold: float
    detail: str = ""


@dataclass
class GateResult:
    decision: str  # PROMOTE | REJECT | NEEDS_HUMAN
    checks: list[Check] = field(default_factory=list)

    @property
    def failed(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {"decision": self.decision, "checks": [asdict(c) for c in self.checks]}


def leak_delta(
    predict: Callable[[np.ndarray], np.ndarray],
    feature_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    maps: Sequence[np.ndarray],
    n: int = 30,
    seed: int = 3,
) -> float:
    """가린 다이의 결과를 모두 뒤집었을 때 그 다이들의 예측이 바뀌는 최대폭. 0이어야 한다."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for k in rng.choice(len(maps), min(n, len(maps)), replace=False):
        m = maps[k]
        masked = fold_assignment(m) == int(rng.integers(0, K_FOLDS))
        if not masked.any():
            continue
        m2 = m.copy()
        m2[masked] = np.where(m2[masked] == 2, 1, 2)
        d = np.abs(np.asarray(predict(feature_fn(m, masked))) - np.asarray(predict(feature_fn(m2, masked))))
        worst = max(worst, float(d.max()))
    return worst


def flip_rate(champion_actions: Sequence[str], candidate_actions: Sequence[str]) -> float:
    a, b = np.asarray(champion_actions), np.asarray(candidate_actions)
    if a.shape != b.shape:
        raise ValueError("같은 웨이퍼 목록이어야 한다")
    return float((a != b).mean()) if a.size else 0.0


def evaluate_gate(
    future_auc: tuple[float, float],
    reference_auc: tuple[float, float],
    reference_by_size: tuple[dict, dict],
    leak: float,
    flips: float,
    cost: tuple[float, float],
    th: GateThresholds = DEFAULT_GATE,
) -> GateResult:
    """각 튜플은 (챔피언, 후보). by_size는 {크기등급: {"within_wafer_auc", "n_wafers"}}."""
    checks = []
    gain = future_auc[1] - future_auc[0]
    checks.append(Check("G1_future_gain", bool(gain >= th.delta), gain, th.delta, "다음 배치(그림자)"))

    drop = reference_auc[0] - reference_auc[1]
    worst_size, worst_drop = "", -np.inf
    for size, c in reference_by_size[0].items():
        k = reference_by_size[1].get(size)
        if k and min(c["n_wafers"], k["n_wafers"]) >= th.min_wafers_per_size:
            d = c["within_wafer_auc"] - k["within_wafer_auc"]
            if d > worst_drop:
                worst_size, worst_drop = size, d
    g2_ok = drop <= th.eps and (worst_drop <= th.eps if np.isfinite(worst_drop) else True)
    detail = f"전체 하락 {drop:+.4f}" + (f", 최악 제품 {worst_size} {worst_drop:+.4f}" if worst_size else "")
    checks.append(Check("G2_no_regression", bool(g2_ok), float(max(drop, worst_drop)), th.eps, detail))

    checks.append(Check("G3_no_leak", bool(leak < th.leak_tol), leak, th.leak_tol))

    g5 = cost[1] <= cost[0] * (1 + th.cost_tol) if np.isfinite(cost[0]) and np.isfinite(cost[1]) else False
    checks.append(
        Check(
            "G5_cost", bool(g5), cost[1] / cost[0] - 1 if cost[0] else float("nan"), th.cost_tol, "REAL-proxy"
        )
    )

    g4 = flips <= th.kappa
    checks.append(Check("G4_decision_flips", bool(g4), flips, th.kappa, "넘으면 사람 승인"))

    hard = [c for c in checks if c.name != "G4_decision_flips"]
    if not all(c.passed for c in hard):
        return GateResult("REJECT", checks)
    if not g4:
        return GateResult("NEEDS_HUMAN", checks)
    return GateResult("PROMOTE", checks)
