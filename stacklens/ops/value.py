"""배치 단위 가치 지표 — "그래서 돈으로는?" (REAL-proxy 위의 SIM).

v1 ADR-0002와 같은 방식이다. 배치의 실제 불량 다이 일부를 "테스트를 통과한 척하는 잠재불량"으로
섞고, 모델 점수로 정책을 적용해 16단 양품 스택당 비용을 계산한다. 정답(잠재불량 위치)이 모델 점수에서
나오지 않으므로 두 모델을 순환 없이 비교할 수 있다. 비용·잠재불량 비율은 가정값(StackParams)이다.

두 가지를 함께 낸다(O3에서 확인한 사실: 이득 대부분은 위험 매칭 조립에서 나온다).
- policy_gain: 위험 매칭 조립 + 위험 상위 q 선별 vs 무작위 조립·선별 없음. v1 README의 "−5.3%"와 같은 정의.
- screen_increment: 위험 매칭 조립 위에 선별을 더했을 때의 추가 이득.
- cost: 정책(매칭 + q 선별)의 양품 스택당 비용. 게이트 G5가 챔피언·후보를 이 값으로 비교한다.
"""

from __future__ import annotations

import numpy as np

from stacklens.stack.sim import StackParams, fast_sweep

NAN = float("nan")


def realproxy_cost(
    score: np.ndarray,
    y: np.ndarray,
    screen_frac: float,
    n_high: int = 16,
    escape_rate: float = 0.01,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict:
    score, y = np.asarray(score, float), np.asarray(y)
    pass_idx, fail_idx = np.nonzero(y == 0)[0], np.nonzero(y == 1)[0]
    n_esc = int(round(escape_rate / (1 - escape_rate) * len(pass_idx)))
    if len(pass_idx) < n_high or n_esc == 0 or len(fail_idx) < n_esc:
        return {"cost": NAN, "policy_gain": NAN, "screen_increment": NAN}
    params = StackParams(n_high=n_high, escape_rate=escape_rate)
    cost, base, matched0 = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(100 + seed)
        esc = rng.choice(fail_idx, n_esc, replace=False)
        pool = np.concatenate([pass_idx, esc])
        latent = np.r_[np.zeros(len(pass_idx)), np.ones(n_esc)]
        sc = score[pool] + rng.random(len(pool)) * 1e-6  # 동점은 무작위로 푼다
        m = fast_sweep(sc, latent, params, "matched", np.array([0.0, screen_frac]), rng)
        r0 = fast_sweep(sc, latent, params, "random", np.array([0.0]), rng)[0]["cost"]
        matched0.append(m[0]["cost"])
        cost.append(m[1]["cost"])
        base.append(r0)
    c, b, m0 = float(np.mean(cost)), float(np.mean(base)), float(np.mean(matched0))
    return {"cost": c, "policy_gain": 1 - c / b, "screen_increment": 1 - c / m0}
