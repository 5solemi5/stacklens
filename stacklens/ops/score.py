"""배치 점수와 판정 (운영 O2).

한 웨이퍼가 들어오면: 계약 검사 → 교차 마스킹 특징 → 위험 점수 → 규칙 엔진 판정.
판정은 v1의 `advisor.report.decide`를 그대로 쓴다(ADR-0003). 바뀐 것은 입력 두 가지다.

- 위험 모델: 공간 특징만 쓰는 운영용 모델(v0~). v1 B4는 패턴 확률을 쓰는데, 패턴 분류기가
  전 구간 lot으로 학습돼 재생 관점에서 시간 누수가 있다. v1에서 패턴 확률을 더해도 웨이퍼 내
  AUC가 같았으므로(0.628) 공간 특징만으로 간다.
- 예측 패턴: 같은 이유로 쓰지 않고 "unknown"으로 둔다. 규칙 1(투입 부적합 후보)은 불량률 50%
  기준만으로 작동한다. 이 차이는 결정 로그의 rules_version에 남긴다.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from stacklens.advisor.report import DEFAULT_RULES, DecisionRules, WaferCase, decide
from stacklens.pipeline.contracts import map_stats
from stacklens.risk.features import cross_masked_features

FEATURE_VERSION = "spatial-crossmask-k10"
PATTERN_UNKNOWN = "unknown"


def rules_version(rules: DecisionRules) -> str:
    """규칙 값이 바뀌면 버전도 바뀐다. 패턴 미사용 운영 모드를 표시한다."""
    key = f"{rules.scrap_fail_rate}|{rules.scrap_patterns}|{rules.hold_high_risk_share}|pattern=off"
    return "adr0003-" + hashlib.md5(key.encode()).hexdigest()[:8]


@dataclass(frozen=True)
class ModelBundle:
    """판정에 필요한 모델 한 벌. 임계값은 모델과 함께 고정한다(모델이 바뀌면 점수 척도도 바뀐다)."""

    version: str
    predict: Callable[[np.ndarray], np.ndarray]  # 특징 행렬 → 다이별 불량 확률
    risk_threshold: float
    feature_version: str = FEATURE_VERSION


def validate_map(m: np.ndarray) -> str | None:
    """점수를 매기기 전에 막아야 하는 맵이면 위반한 계약 이름, 아니면 None (v1 C1~C3과 같은 기준)."""
    if m.ndim != 2 or m.shape[0] == 0 or m.shape[1] == 0:
        return "C2_map_shape_positive"
    ok, n_dies, _, _ = map_stats(np.ascontiguousarray(m, dtype=np.uint8).tobytes(), *m.shape)
    if not ok:
        return "C1_map_value_domain"
    if n_dies == 0:
        return "C3_has_dies"
    return None


def inputs_hash(m: np.ndarray) -> str:
    a = np.ascontiguousarray(m, dtype=np.uint8)
    return hashlib.md5(f"{a.shape}".encode() + a.tobytes()).hexdigest()


@dataclass
class WaferResult:
    wafer_id: int
    lot_name: str
    status: str  # DECIDED | BLOCKED
    block_reason: str | None
    action: str | None
    n_dies: int
    fail_rate: float
    n_pass: int
    n_high_risk: int
    high_risk_share: float
    inputs_hash: str
    # 아래는 모니터용으로 메모리에만 둔다 (결정 로그에는 쓰지 않는다)
    die_y: np.ndarray | None = None
    die_score: np.ndarray | None = None
    die_X: np.ndarray | None = None
    die_xy: np.ndarray | None = None  # 다이 좌표 (행, 열), die_y·die_score와 같은 순서


def score_wafer(
    wafer_id: int, lot_name: str, m: np.ndarray, bundle: ModelBundle, rules: DecisionRules = DEFAULT_RULES
) -> WaferResult:
    h = inputs_hash(m)
    reason = validate_map(m)
    if reason is not None:
        return WaferResult(wafer_id, lot_name, "BLOCKED", reason, None, 0, float("nan"), 0, 0, 0.0, h)

    X, y, xy = cross_masked_features(m, None)
    s = np.asarray(bundle.predict(X), dtype=np.float64)
    n_dies = int(len(y))
    passing = y == 0
    n_pass = int(passing.sum())
    n_hi = int((s[passing] >= bundle.risk_threshold).sum())
    fail_rate = float(y.mean())
    case = WaferCase(
        ref="-",
        wafer_id=int(wafer_id),
        pattern_pred=PATTERN_UNKNOWN,
        pattern_prob=0.0,
        fail_rate=fail_rate,
        n_pass=n_pass,
        n_high_risk=n_hi,
        high_risk_share=n_hi / max(n_pass, 1),
    )
    action = decide(case, rules).value
    return WaferResult(
        int(wafer_id),
        lot_name,
        "DECIDED",
        None,
        action,
        n_dies,
        fail_rate,
        n_pass,
        n_hi,
        case.high_risk_share,
        h,
        die_y=y,
        die_score=s,
        die_X=X,
        die_xy=xy,
    )
