"""운영 O3 — 게이트·레지스트리·롤백. 일부러 깨뜨리는 테스트 T2·T3·T4.

원본 데이터 없이 합성 웨이퍼로 돈다. 합성 웨이퍼는 불량이 덩어리로 뭉쳐 있어 이웃 특징이 실제로 쓸모가 있다.
"""

import lightgbm as lgb
import numpy as np
import pytest

from stacklens.advisor.report import DEFAULT_RULES
from stacklens.ops.decision_log import decision_digest, to_frame
from stacklens.ops.gate import DEFAULT_GATE, evaluate_gate, flip_rate, leak_delta
from stacklens.ops.registry import Registry
from stacklens.ops.score import ModelBundle, rules_version, score_wafer
from stacklens.risk.features import DIE_FEATURE_NAMES, cross_masked_features, masked_die_features
from stacklens.risk.metrics import within_wafer_auc

WAFER_RATE = DIE_FEATURE_NAMES.index("wafer_fail_obs")


def clustered_wafer(seed, size=32):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size))
    disk = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size / 2 - 1) ** 2
    m = np.where(disk, 1, 0).astype(np.uint8)
    for _ in range(rng.integers(1, 4)):  # 불량 덩어리 1~3개
        cy, cx = rng.integers(6, size - 6, 2)
        blob = (yy - cy) ** 2 + (xx - cx) ** 2 < rng.integers(4, 16)
        m[disk & blob & (rng.random(m.shape) < 0.7)] = 2
    m[disk & (rng.random(m.shape) < 0.02)] = 2
    return m


MAPS = [clustered_wafer(i) for i in range(60)]
TRAIN, FUTURE, REF = MAPS[:30], MAPS[30:45], MAPS[45:]


def features(maps):
    Xs, ys, ws = [], [], []
    for i, m in enumerate(maps):
        X, y, _ = cross_masked_features(m, None)
        Xs.append(X)
        ys.append(y)
        ws.append(np.full(len(y), i))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)


def train(maps, shuffle=False):
    X, y, _ = features(maps)
    if shuffle:  # T2: 라벨이 섞인 학습 데이터 (정렬·조인 버그를 흉내)
        y = np.random.default_rng(0).permutation(y)
    clf = lgb.LGBMClassifier(n_estimators=60, num_leaves=15, min_child_samples=20, verbose=-1, random_state=0)
    clf.fit(X, y)
    return lambda Z: clf.predict_proba(Z)[:, 1]


def auc(predict, maps):
    X, y, w = features(maps)
    return within_wafer_auc(predict(X), y, w)[0]


def honest_features(m, masked):
    return masked_die_features(m, masked)[0]


def leaky_features(m, masked):
    """v1에서 실제로 있었던 종류의 버그: 웨이퍼 불량률을 가린 다이까지 포함한 전체 맵에서 계산한다."""
    X = masked_die_features(m, masked)[0].copy()
    X[:, WAFER_RATE] = (m == 2).sum() / (m > 0).sum()
    return X


@pytest.fixture(scope="module")
def champion():
    return train(TRAIN)


def gate_for(champ, cand, feature_fn=honest_features, flips=0.0, cost=(1.0, 0.99)):
    return evaluate_gate(
        future_auc=(auc(champ, FUTURE), auc(cand, FUTURE)),
        reference_auc=(auc(champ, REF), auc(cand, REF)),
        reference_by_size=({}, {}),
        leak=leak_delta(cand, feature_fn, MAPS, n=15),
        flips=flips,
        cost=cost,
    )


# ---------------------------------------------------------------- T2 · 나쁜 후보


def test_t2_candidate_trained_on_shuffled_labels_is_rejected(champion):
    bad = train(TRAIN, shuffle=True)
    assert auc(champion, FUTURE) > 0.6  # 합성 데이터에서 정직한 모델은 실제로 쓸모가 있다
    g = gate_for(champion, bad)
    assert g.decision == "REJECT"
    assert {"G1_future_gain", "G2_no_regression"} <= set(g.failed)


def test_candidate_without_real_gain_is_rejected(champion):
    g = gate_for(champion, champion)  # 같은 모델은 개선이 0이다
    assert g.decision == "REJECT" and g.failed == ["G1_future_gain"]


# ---------------------------------------------------------------- T3 · 누수 후보


def test_t3_leaky_features_are_caught_by_flip_test():
    def predict(X):
        return X[:, WAFER_RATE]

    assert leak_delta(predict, honest_features, MAPS, n=15) == 0.0
    assert leak_delta(predict, leaky_features, MAPS, n=15) > 1e-6


def test_t3_leaky_candidate_is_rejected_even_if_it_looks_better(champion):
    g = evaluate_gate(
        future_auc=(0.60, 0.80),  # 누수 모델은 겉보기 성능이 좋다
        reference_auc=(0.60, 0.80),
        reference_by_size=({}, {}),
        leak=leak_delta(lambda X: X[:, WAFER_RATE], leaky_features, MAPS, n=15),
        flips=0.0,
        cost=(1.0, 0.9),
    )
    assert g.decision == "REJECT" and g.failed == ["G3_no_leak"]


# ---------------------------------------------------------------- G2·G4·G5


def test_regression_on_one_product_blocks_promotion():
    g = evaluate_gate(
        future_auc=(0.60, 0.62),
        reference_auc=(0.60, 0.60),
        reference_by_size=(
            {
                "<500": {"within_wafer_auc": 0.62, "n_wafers": 50},
                ">=2000": {"within_wafer_auc": 0.60, "n_wafers": 50},
            },
            {
                "<500": {"within_wafer_auc": 0.55, "n_wafers": 50},
                ">=2000": {"within_wafer_auc": 0.65, "n_wafers": 50},
            },
        ),
        leak=0.0,
        flips=0.0,
        cost=(1.0, 0.99),
    )
    assert g.decision == "REJECT" and g.failed == ["G2_no_regression"]  # 평균은 같아도 한 제품이 나빠졌다


def test_many_decision_flips_need_human_not_auto_promotion():
    g = evaluate_gate(
        (0.60, 0.62), (0.60, 0.60), ({}, {}), 0.0, flips=DEFAULT_GATE.kappa + 0.05, cost=(1.0, 0.99)
    )
    assert g.decision == "NEEDS_HUMAN"


def test_better_auc_but_higher_cost_is_rejected():
    g = evaluate_gate((0.60, 0.62), (0.60, 0.60), ({}, {}), 0.0, flips=0.0, cost=(1.0, 1.02))
    assert g.decision == "REJECT" and g.failed == ["G5_cost"]


def test_good_candidate_is_promoted():
    g = evaluate_gate((0.60, 0.62), (0.60, 0.605), ({}, {}), 0.0, flips=0.02, cost=(1.0, 0.99))
    assert g.decision == "PROMOTE" and g.failed == []


def test_flip_rate():
    assert flip_rate(["A", "B", "C", "D"], ["A", "B", "X", "D"]) == 0.25
    with pytest.raises(ValueError):
        flip_rate(["A"], ["A", "B"])


# ---------------------------------------------------------------- T4 · 롤백 재현 + 레지스트리


def test_t4_rollback_reproduces_past_decisions_exactly(tmp_path, champion):
    rv = rules_version(DEFAULT_RULES)
    bundles = {
        "v0": ModelBundle("v0", champion, 0.5),
        "v1": ModelBundle("v1", train(TRAIN[:15] + FUTURE), 0.5),
    }
    batch = FUTURE[:8]

    def run(version, run_id):
        b = bundles[version]
        res = [score_wafer(i, f"lot{i}", m, b) for i, m in enumerate(batch)]
        return to_frame(res, run_id, 0, b, rv)

    reg = Registry(tmp_path / "registry.json")
    reg.register("v0", {"threshold": 0.5})
    reg.promote("v0", None, "초기 챔피언")
    original = run(reg.champion, "before")

    reg.register("v1", {"threshold": 0.5}, at_batch=3)
    reg.promote("v1", 3, "게이트 통과")
    after_promote = run(reg.champion, "promoted")

    reg.rollback("v0", 5, "현장 이슈로 되돌림")
    reg.save()
    reloaded = Registry(tmp_path / "registry.json")
    replayed = run(reloaded.champion, "after-rollback")

    assert reloaded.champion == "v0"
    assert decision_digest(replayed) == decision_digest(original)  # 롤백 후 과거 판정이 그대로
    assert set(after_promote.model_version) == {"v1"}
    assert [e["event"] for e in reloaded.history()] == [
        "register",
        "promote",
        "register",
        "promote",
        "rollback",
    ]
    assert reloaded.meta("v1")["status"] == "retired"


def test_registry_refuses_rejected_versions(tmp_path):
    reg = Registry(tmp_path / "r.json")
    reg.register("v0", {})
    reg.promote("v0", None, "초기")
    reg.register("v1", {})
    reg.reject("v1", 2, "G3 누수")
    with pytest.raises(ValueError):
        reg.promote("v1", 3, "다시 시도")
    with pytest.raises(ValueError):
        reg.rollback("v1", 3, "되돌림")
    with pytest.raises(ValueError):
        reg.register("v0", {})
