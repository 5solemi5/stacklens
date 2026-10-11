"""운영 모니터 — 조용히 틀리지 않게.

AI 서비스는 에러 없이 틀린다. 점수가 전부 같은 값으로 붙어도 판정은 계속 나온다.
그래서 배치마다 네 가지를 기준(챔피언이 학습한 시기의 프로파일)과 비교한다.

1. 입력 분포 — 제품(맵 크기) 구성, 웨이퍼 불량률, 가장자리 불량 비중. 학습 없는 물리적 지표만 쓴다.
   E1에서 늦은 구간 성능 하락의 원인이 제품 구성 비중 변화였으므로 제품 구성이 1순위다.
2. 판정 분포 — 네 가지 조치의 비중.
3. 즉시 성능 — 가린 다이 예측은 배치가 오는 순간 정답이 있으므로 웨이퍼 내 AUC를 바로 잰다.
4. 조용한 실패 — 특징 NaN·상수화, 점수 분포 붕괴, 계약 위반률 급증.

임계값은 가정값이다(MonitorThresholds). 값과 근거는 docs/design/0001-ops-loop.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from stacklens.ops.score import WaferResult
from stacklens.risk.features import DIE_FEATURE_NAMES
from stacklens.risk.metrics import capture_at_top, within_wafer_auc
from stacklens.wafer.features import polar_coords

SIZE_EDGES = (500, 1000, 2000)  # 웨이퍼당 다이 수 → 제품 크기 등급 4개
SIZE_LABELS = ("<500", "500-999", "1000-1999", ">=2000")
FAIL_RATE_EDGES = (0.02, 0.05, 0.1, 0.2, 0.5)
EDGE_FRAC_EDGES = (0.2, 0.4, 0.6, 0.8)
EDGE_RADIUS = 0.85
ACTIONS = ("RELEASE", "SCREEN_HIGH_RISK", "HOLD_REVIEW", "SCRAP_CANDIDATE")
CONSTANT_OK = ("wafer_n_dies_log",)


@dataclass(frozen=True)
class MonitorThresholds:
    psi: float = 0.2
    auc_drop: float = 0.02
    action_ratio: float = 2.0  # 보류·부적합 비중이 기준의 몇 배면 경보
    block_rate: float = 0.05
    score_std_min: float = 1e-4
    min_wafers_per_size: int = 30  # 제품 크기별 비교에 필요한 최소 웨이퍼 수(배치·기준 모두)


DEFAULT_THRESHOLDS = MonitorThresholds()


@dataclass
class Alert:
    name: str
    severity: str  # warn | critical
    value: float
    threshold: float
    detail: str = ""


@dataclass
class Profile:
    n_wafers: int
    n_blocked: int
    size_mix: list[float]
    fail_rate_mix: list[float]
    edge_frac_mix: list[float]
    action_mix: list[float]
    within_wafer_auc: float
    capture_top5pct: float
    score_std: float
    by_size_within_auc: dict = field(default_factory=dict)
    by_size_input: dict = field(default_factory=dict)  # 크기등급 → {n, fail_rate_mix, edge_frac_mix}

    def to_dict(self) -> dict:
        return asdict(self)


def size_class(n_dies: int | np.ndarray) -> np.ndarray:
    return np.searchsorted(SIZE_EDGES, np.asarray(n_dies), side="right")


def edge_fail_frac(m: np.ndarray) -> float:
    """불량 다이 중 가장자리(정규화 반경 ≥ 0.85)에 있는 비중. 불량이 없으면 0.
    Edge-Ring·Edge-Loc 계열이 늘면 이 값의 분포가 오른쪽으로 옮겨 간다. 학습이 필요 없다."""
    valid = m > 0
    fail = m == 2
    if not fail.any():
        return 0.0
    r, _ = polar_coords(valid)
    return float((fail & (r >= EDGE_RADIUS)).sum() / fail.sum())


def _mix(values: np.ndarray, edges: Sequence[float], n_bins: int) -> list[float]:
    if len(values) == 0:
        return [0.0] * n_bins
    idx = np.searchsorted(edges, values, side="right")
    return (np.bincount(idx, minlength=n_bins) / len(values)).tolist()


def psi(p: Sequence[float], q: Sequence[float], eps: float = 1e-4) -> float:
    """Population Stability Index. p = 배치, q = 기준."""
    a = np.clip(np.asarray(p, dtype=float), eps, None)
    b = np.clip(np.asarray(q, dtype=float), eps, None)
    a, b = a / a.sum(), b / b.sum()
    return float(np.sum((a - b) * np.log(a / b)))


def build_profile(results: list[WaferResult], edge_fracs: Sequence[float]) -> Profile:
    """배치(또는 기준 기간)의 프로파일. edge_fracs는 DECIDED 웨이퍼 순서대로."""
    done = [r for r in results if r.status == "DECIDED"]
    n_dies = np.array([r.n_dies for r in done])
    sizes = size_class(n_dies) if len(done) else np.array([], dtype=int)
    actions = np.array([ACTIONS.index(r.action) for r in done], dtype=int)

    y = np.concatenate([r.die_y for r in done]) if done else np.array([])
    s = np.concatenate([r.die_score for r in done]) if done else np.array([])
    w = np.concatenate([np.full(len(r.die_y), r.wafer_id) for r in done]) if done else np.array([])
    wa, _ = within_wafer_auc(s, y, w) if done else (float("nan"), 0)
    cap = capture_at_top(s, y, w, 0.05) if done else float("nan")

    fr = np.array([r.fail_rate for r in done])
    ef = np.asarray(edge_fracs, dtype=float)
    by_size, by_size_input = {}, {}
    for k, label in enumerate(SIZE_LABELS):
        sel = sizes == k
        if not sel.any():
            continue
        sel_w = {r.wafer_id for r, c in zip(done, sizes, strict=True) if c == k}
        mask = np.isin(w, list(sel_w))
        auc, n = within_wafer_auc(s[mask], y[mask], w[mask])
        by_size[label] = {"within_wafer_auc": auc, "n_wafers": n}
        by_size_input[label] = {
            "n": int(sel.sum()),
            "fail_rate_mix": _mix(fr[sel], FAIL_RATE_EDGES, len(FAIL_RATE_EDGES) + 1),
            "edge_frac_mix": _mix(ef[sel], EDGE_FRAC_EDGES, len(EDGE_FRAC_EDGES) + 1),
        }

    return Profile(
        n_wafers=len(results),
        n_blocked=len(results) - len(done),
        size_mix=(np.bincount(sizes, minlength=len(SIZE_LABELS)) / max(len(done), 1)).tolist(),
        fail_rate_mix=_mix(np.array([r.fail_rate for r in done]), FAIL_RATE_EDGES, len(FAIL_RATE_EDGES) + 1),
        edge_frac_mix=_mix(np.asarray(edge_fracs, dtype=float), EDGE_FRAC_EDGES, len(EDGE_FRAC_EDGES) + 1),
        action_mix=(np.bincount(actions, minlength=len(ACTIONS)) / max(len(done), 1)).tolist(),
        within_wafer_auc=wa,
        capture_top5pct=cap,
        score_std=float(np.std(s)) if len(s) else float("nan"),
        by_size_within_auc=by_size,
        by_size_input=by_size_input,
    )


def expected_auc_for_mix(batch: Profile, ref: Profile) -> float:
    """배치의 제품 구성이 그대로일 때 기준 시기 모델이라면 기대되는 웨이퍼 내 AUC (제품 크기별 가중 평균).

    작은 맵은 원래 순위 매기기가 어렵다(E1·O2). 배치가 작은 맵 위주면 전체 AUC는 떨어져 보이지만
    모델이 나빠진 것은 아니다. 성능 경보는 이 기대값과 비교해 제품 구성 효과를 걷어낸다.
    """
    num = den = 0.0
    for label, b in batch.by_size_within_auc.items():
        r = ref.by_size_within_auc.get(label)
        if r and np.isfinite(r["within_wafer_auc"]) and b["n_wafers"]:
            num += b["n_wafers"] * r["within_wafer_auc"]
            den += b["n_wafers"]
    return num / den if den else float("nan")


def drift_alerts(batch: Profile, ref: Profile, th: MonitorThresholds = DEFAULT_THRESHOLDS) -> list[Alert]:
    """O2 재생에서 배치가 거의 한 제품으로 채워져(연속 lot = 같은 제품) 전체 분포 PSI가 14/14 배치에서
    울렸다. 그래서 제품 구성 변화는 정보(info)로만 남기고, 입력·성능은 같은 제품 크기끼리 비교한다."""
    alerts = []
    v = psi(batch.size_mix, ref.size_mix)
    if v >= th.psi:
        alerts.append(Alert("input_product_mix_psi", "info", v, th.psi, "생산 계획 변화일 수 있음"))

    compared = 0
    for name, key in [("input_fail_rate_psi", "fail_rate_mix"), ("input_edge_fail_psi", "edge_frac_mix")]:
        worst, where = 0.0, ""
        for label, b in batch.by_size_input.items():
            r = ref.by_size_input.get(label)
            if r and min(b["n"], r["n"]) >= th.min_wafers_per_size:
                compared += 1
                d = psi(b[key], r[key])
                if d > worst:
                    worst, where = d, label
        if worst >= th.psi:
            alerts.append(Alert(name, "warn", worst, th.psi, f"제품 크기 {where}"))
    if compared == 0 and batch.by_size_input:
        alerts.append(
            Alert("input_no_reference_for_product", "info", 0.0, 0.0, "기준에 같은 크기 제품이 부족")
        )

    heavy_b = batch.action_mix[2] + batch.action_mix[3]
    heavy_r = ref.action_mix[2] + ref.action_mix[3]
    if heavy_r > 0 and heavy_b / heavy_r >= th.action_ratio:
        alerts.append(Alert("output_hold_scrap_ratio", "warn", heavy_b / heavy_r, th.action_ratio))

    expected = expected_auc_for_mix(batch, ref)
    drop = expected - batch.within_wafer_auc
    if np.isfinite(drop) and drop >= th.auc_drop:
        alerts.append(
            Alert(
                "perf_within_auc_drop", "critical", drop, th.auc_drop, f"제품 구성 보정 기대값 {expected:.4f}"
            )
        )
    raw = ref.within_wafer_auc - batch.within_wafer_auc
    if np.isfinite(raw) and raw >= th.auc_drop:
        alerts.append(Alert("perf_raw_auc_gap", "info", raw, th.auc_drop, "제품 구성 효과 포함"))
    return alerts


def silent_failure_alerts(
    results: list[WaferResult], th: MonitorThresholds = DEFAULT_THRESHOLDS
) -> list[Alert]:
    """에러 없이 틀리는 신호. 모델·특징 버그는 판정을 멈추지 않으므로 여기서 잡아야 한다."""
    alerts = []
    n = len(results)
    done = [r for r in results if r.status == "DECIDED"]
    if n and (n - len(done)) / n >= th.block_rate:
        alerts.append(Alert("silent_contract_block_rate", "critical", (n - len(done)) / n, th.block_rate))
    if not done:
        return alerts
    X = np.vstack([r.die_X for r in done])
    s = np.concatenate([r.die_score for r in done])
    if not np.isfinite(X).all():
        alerts.append(Alert("silent_feature_nan", "critical", float((~np.isfinite(X)).mean()), 0.0))
    if len(done) >= 2:
        # 제품이 하나뿐인 배치에서는 웨이퍼 다이 수가 정상적으로 상수이므로 검사에서 뺀다
        cols = [i for i, n in enumerate(DIE_FEATURE_NAMES) if n not in CONSTANT_OK]
        const_cols = int((np.nanstd(X[:, cols], axis=0) == 0).sum())
        if const_cols:
            alerts.append(Alert("silent_feature_constant", "critical", float(const_cols), 0.0, "열 수"))
    if not np.isfinite(s).all() or float(np.std(s)) < th.score_std_min:
        alerts.append(Alert("silent_score_collapse", "critical", float(np.nanstd(s)), th.score_std_min))
    return alerts
