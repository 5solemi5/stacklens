"""운영 O2 — 일부러 깨뜨리는 테스트 (T1 드리프트, T5 계약 위반, T6 조용한 실패) + 결정 로그.

원본 데이터 없이 합성 웨이퍼로 돈다.
"""

import numpy as np
import pytest

from stacklens.advisor.report import DEFAULT_RULES
from stacklens.ops.decision_log import decision_digest, to_frame, write_batch
from stacklens.ops.monitor import (
    MonitorThresholds,
    build_profile,
    drift_alerts,
    edge_fail_frac,
    psi,
    silent_failure_alerts,
)
from stacklens.ops.score import ModelBundle, rules_version, score_wafer, validate_map
from stacklens.risk.features import DIE_FEATURE_NAMES

N8 = DIE_FEATURE_NAMES.index("n8_fail")
RADIUS = DIE_FEATURE_NAMES.index("radius")


def _disk(size=36):
    yy, xx = np.indices((size, size))
    d2 = (yy - size / 2) ** 2 + (xx - size / 2) ** 2
    return d2, d2 < (size / 2 - 1) ** 2


def random_wafer(seed, rate=0.06, size=36):
    rng = np.random.default_rng(seed)
    d2, disk = _disk(size)
    m = np.where(disk, 1, 0).astype(np.uint8)
    m[disk & (rng.random(m.shape) < rate)] = 2
    return m


def edge_ring_wafer(seed, size=36):
    m = random_wafer(seed, rate=0.02, size=size)
    d2, disk = _disk(size)
    m[disk & (d2 > (size / 2 - 4) ** 2)] = 2
    return m


def fake_bundle(predict=None, thr=0.3):
    def default(X):
        return np.clip(X[:, N8] / 8 + 0.05 * X[:, RADIUS], 0, 1)

    return ModelBundle("test-v0", predict or default, thr)


def score_all(maps, bundle, start=0):
    return [score_wafer(start + i, f"lot{start + i}", m, bundle) for i, m in enumerate(maps)]


# ---------------------------------------------------------------- 계약 위반 (T5)


def test_t5_contract_violation_is_blocked_before_scoring(tmp_path):
    bad = random_wafer(0)
    bad[5, 5] = 3  # 허용되지 않는 맵 값
    assert validate_map(bad) == "C1_map_value_domain"

    called = []

    def spy(X):
        called.append(len(X))
        return np.zeros(len(X))

    r = score_wafer(1, "lot1", bad, fake_bundle(spy))
    assert r.status == "BLOCKED" and r.action is None and r.block_reason == "C1_map_value_domain"
    assert called == []  # 모델에 도달하지 않았다

    df = to_frame([r], "t5", 0, fake_bundle(), rules_version(DEFAULT_RULES))
    assert df.status.tolist() == ["BLOCKED"]
    write_batch(df, tmp_path)


def test_blocked_share_raises_alert():
    maps = [random_wafer(i) for i in range(10)]
    for m in maps[:2]:
        m[0, 0] = 7
    alerts = silent_failure_alerts(score_all(maps, fake_bundle()))
    assert "silent_contract_block_rate" in {a.name for a in alerts}


# ---------------------------------------------------------------- 드리프트 (T1)


def _profile(maps, bundle, start=0):
    res = score_all(maps, bundle, start)
    return build_profile(res, [edge_fail_frac(m) for m in maps])


def test_t1_edge_ring_surge_raises_input_alert_and_same_mix_does_not():
    b = fake_bundle()
    ref_maps = [random_wafer(i) for i in range(30)] + [edge_ring_wafer(100 + i) for i in range(3)]
    same = [random_wafer(200 + i) for i in range(30)] + [edge_ring_wafer(300 + i) for i in range(3)]
    surge = [random_wafer(400 + i) for i in range(21)] + [edge_ring_wafer(500 + i) for i in range(12)]

    ref = _profile(ref_maps, b)
    no_alarm = {a.name for a in drift_alerts(_profile(same, b, 1000), ref)}
    alarm = {a.name for a in drift_alerts(_profile(surge, b, 2000), ref)}
    assert "input_edge_fail_psi" not in no_alarm  # 같은 분포에서는 울리지 않는다
    assert "input_edge_fail_psi" in alarm  # Edge-Ring 비중이 약 4배가 되면 울린다


def test_product_mix_shift_raises_alert():
    b = fake_bundle()
    ref = _profile([random_wafer(i, size=36) for i in range(20)], b)
    small = _profile([random_wafer(100 + i, size=20) for i in range(20)], b, 500)
    assert "input_product_mix_psi" in {a.name for a in drift_alerts(small, ref)}


def test_psi_is_zero_for_identical_and_positive_for_shift():
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert psi([0.9, 0.1], [0.5, 0.5]) > 0.2


# ---------------------------------------------------------------- 조용한 실패 (T6)


def test_t6_constant_scores_are_flagged_even_though_decisions_keep_flowing():
    maps = [random_wafer(i) for i in range(8)]
    res = score_all(maps, fake_bundle(lambda X: np.full(len(X), 0.42)))
    assert all(r.status == "DECIDED" and r.action for r in res)  # 판정은 멈추지 않는다
    assert "silent_score_collapse" in {a.name for a in silent_failure_alerts(res)}


def test_t6_constant_feature_column_is_flagged():
    res = score_all([random_wafer(i) for i in range(6)], fake_bundle())
    for r in res:
        r.die_X = r.die_X.copy()
        r.die_X[:, N8] = 0.0  # 특징 계산 버그로 이웃 불량 수가 0에 붙었다
    assert "silent_feature_constant" in {a.name for a in silent_failure_alerts(res)}


def test_t6_nan_feature_is_flagged():
    res = score_all([random_wafer(i) for i in range(4)], fake_bundle())
    res[0].die_X = res[0].die_X.copy()
    res[0].die_X[0, 0] = np.nan
    assert "silent_feature_nan" in {a.name for a in silent_failure_alerts(res)}


def test_healthy_batch_has_no_silent_alerts():
    res = score_all([random_wafer(i) for i in range(8)] + [edge_ring_wafer(9)], fake_bundle())
    assert silent_failure_alerts(res, MonitorThresholds()) == []


# ---------------------------------------------------------------- 결정 로그


def test_decision_log_is_append_only_and_deterministic(tmp_path):
    maps = [random_wafer(i) for i in range(5)] + [edge_ring_wafer(9)]
    b = fake_bundle()
    rv = rules_version(DEFAULT_RULES)
    df1 = to_frame(score_all(maps, b), "r1", 0, b, rv)
    df2 = to_frame(score_all(maps, b), "r2", 0, b, rv)
    assert decision_digest(df1) == decision_digest(df2)  # 실행이 달라도 같은 입력·모델이면 같은 판정
    write_batch(df1, tmp_path)
    with pytest.raises(FileExistsError):
        write_batch(df1, tmp_path)
    assert set(df1.model_version) == {"test-v0"} and df1.rules_version.iat[0].startswith("adr0003-")


def _prof(by_auc, auc, n_by_size):
    from stacklens.ops.monitor import Profile

    return Profile(
        n_wafers=sum(n_by_size.values()),
        n_blocked=0,
        size_mix=[0.25] * 4,
        fail_rate_mix=[1 / 6] * 6,
        edge_frac_mix=[0.2] * 5,
        action_mix=[0.2, 0.7, 0.05, 0.05],
        within_wafer_auc=auc,
        capture_top5pct=0.1,
        score_std=0.1,
        by_size_within_auc={k: {"within_wafer_auc": v, "n_wafers": n_by_size[k]} for k, v in by_auc.items()},
    )


def test_product_mix_shift_alone_does_not_fire_performance_alert():
    # 기준: 큰 맵(쉬움) 위주로 전체 0.66. 배치: 작은 맵(어려움)만, 그러나 제품별 성능은 그대로.
    ref = _prof({"500-999": 0.60, ">=2000": 0.69}, 0.66, {"500-999": 100, ">=2000": 200})
    batch = _prof({"500-999": 0.60}, 0.60, {"500-999": 150})
    names = {a.name: a.severity for a in drift_alerts(batch, ref)}
    assert "perf_within_auc_drop" not in names  # 모델은 나빠지지 않았다
    assert names.get("perf_raw_auc_gap") == "info"  # 겉보기 차이는 정보로만

    worse = _prof({"500-999": 0.55}, 0.55, {"500-999": 150})  # 같은 제품 안에서 실제로 나빠짐
    assert "perf_within_auc_drop" in {a.name for a in drift_alerts(worse, ref)}
