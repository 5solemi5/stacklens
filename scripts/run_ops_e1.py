"""운영 E1 · 랜덤(lot 해시) 분할 성능이 시간 순서에서도 유지되나 (REAL 데이터, ORDER-ASSUMED 순서).

lot 번호를 도착 순서로 가정하고 silver를 웨이퍼 수 기준 5개 구간으로 나눈다.
같은 "늦은 구간" 평가셋을 두 모델로 잰다.

- M_early: 앞 구간(0~2)의 valid lot으로만 학습 → 라인에서 실제로 가능한 모델
- M_all  : 전 구간의 valid lot으로 학습(v1과 같은 방식) → 늦은 구간의 다른 lot을 이미 본 모델

두 모델의 차이 = "미래 구간을 본 덕분에 얻은 성능". 이 차이가 크면 v1의 lot 해시 분할 수치는
운영 관점에서 낙관적이다. 같은 평가셋에서 GDBN 규칙(학습 없음)도 함께 재서, 구간 간 차이가
모델 노후화인지 데이터 난이도 변화인지 구분한다.

특징은 공간 특징만 쓴다(v1 B3). 패턴 분류기는 전 구간 train lot으로 학습돼 시간 누수가 있고,
v1에서 패턴 확률을 더해도 웨이퍼 내 AUC가 0.628로 같았기 때문이다.

산출물: artifacts/results/ops_e1.json
"""

from __future__ import annotations

import json
import time

import duckdb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from stacklens import paths
from stacklens.ops.data import lot_edges
from stacklens.ops.data import sample_wafers as sample
from stacklens.ops.stream import N_SEGMENTS, assert_no_time_leak
from stacklens.ops.train import TRAIN_FOLDS
from stacklens.ops.train import build_features as build
from stacklens.ops.train import fit_model as fit
from stacklens.risk.features import DIE_FEATURE_NAMES, K_FOLDS, fold_assignment, masked_die_features
from stacklens.risk.metrics import capture_at_top, within_wafer_auc

N_TRAIN_WAFERS = 8000
N_EVAL_WAFERS = 3000
EARLY_SEGMENTS = [0, 1, 2]
LATE_SEGMENTS = [3, 4]


def metrics(score, y, w) -> dict:
    wa, nw = within_wafer_auc(score, y, w)
    return {
        "within_wafer_auc": wa,
        "n_wafers_within_auc": nw,
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "capture_top5pct": capture_at_top(score, y, w, 0.05),
    }


def leak_check(model, maps, n=50, seed=3) -> float:
    rng = np.random.default_rng(seed)
    worst = 0.0
    for k in rng.choice(len(maps), min(n, len(maps)), replace=False):
        m = maps[k]
        masked = fold_assignment(m) == int(rng.integers(0, K_FOLDS))
        X1, _ = masked_die_features(m, masked)
        m2 = m.copy()
        m2[masked] = np.where(m2[masked] == 2, 1, 2)
        X2, _ = masked_die_features(m2, masked)
        worst = max(worst, float(np.abs(model.predict_proba(X1)[:, 1] - model.predict_proba(X2)[:, 1]).max()))
    return worst


def main() -> None:
    t0 = time.time()
    con = duckdb.connect()
    edges = lot_edges(con)
    print(f"구간 경계(lot 번호): {edges.tolist()}")

    sets = {
        "train_early": sample(con, edges, "valid", EARLY_SEGMENTS, N_TRAIN_WAFERS, seed=11),
        "train_all": sample(con, edges, "valid", list(range(N_SEGMENTS)), N_TRAIN_WAFERS, seed=12),
        "eval_early": sample(con, edges, "test", EARLY_SEGMENTS, N_EVAL_WAFERS, seed=13),
        "eval_late": sample(con, edges, "test", LATE_SEGMENTS, N_EVAL_WAFERS, seed=14),
    }
    assert_no_time_leak(sets["train_early"].lot_no, sets["eval_late"].lot_no)
    assert not set(sets["train_all"].lot_name) & set(
        sets["eval_late"].lot_name
    )  # 역할 분할로 lot은 안 겹친다

    built = {}
    for name, df in sets.items():
        folds = TRAIN_FOLDS if name.startswith("train") else None
        built[name] = build(df, folds)
        X, y, _, _ = built[name]
        print(
            f"  {name:11s} 웨이퍼 {len(df):,} · 다이 {len(y):,} · 불량률 {y.mean():.3%} ({time.time() - t0:.0f}s)"
        )

    models = {k: fit(*built[k][:3]) for k in ("train_early", "train_all")}
    print(f"학습 완료 ({time.time() - t0:.0f}s)")

    gdbn = DIE_FEATURE_NAMES.index("n8_fail")
    res = {
        "label": "REAL data, ORDER-ASSUMED (lot 번호 = 도착 순서 가정)",
        "segment_edges_lot_no": edges.tolist(),
        "early_segments": EARLY_SEGMENTS,
        "late_segments": LATE_SEGMENTS,
        "sets": {
            k: {
                "role": "valid" if k.startswith("train") else "test",
                "n_wafers": int(len(df)),
                "n_lots": int(df.lot_name.nunique()),
                "lot_no_range": [int(df.lot_no.min()), int(df.lot_no.max())],
                "wafer_fail_rate_mean": float(df.fail_rate.mean()),
                "n_dies": int(len(built[k][1])),
            }
            for k, df in sets.items()
        },
        "eval": {},
    }
    for ev in ("eval_early", "eval_late"):
        X, y, w, _ = built[ev]
        res["eval"][ev] = {
            "B1_gdbn_n8": metrics(X[:, gdbn], y, w),
            "M_early": metrics(models["train_early"].predict_proba(X)[:, 1], y, w),
            "M_all": metrics(models["train_all"].predict_proba(X)[:, 1], y, w),
        }
        for k, v in res["eval"][ev].items():
            print(
                f"  [{ev}] {k:11s} 웨이퍼내AUC {v['within_wafer_auc']:.4f}  상위5%포착 {v['capture_top5pct']:.3f}"
            )

    late = res["eval"]["eval_late"]
    res["finding"] = {
        "future_advantage_within_auc": late["M_all"]["within_wafer_auc"]
        - late["M_early"]["within_wafer_auc"],
        "early_model_late_minus_early_within_auc": late["M_early"]["within_wafer_auc"]
        - res["eval"]["eval_early"]["M_early"]["within_wafer_auc"],
        "gdbn_late_minus_early_within_auc": late["B1_gdbn_n8"]["within_wafer_auc"]
        - res["eval"]["eval_early"]["B1_gdbn_n8"]["within_wafer_auc"],
    }
    res["leak_check_max_abs_pred_delta"] = {
        k: leak_check(models[k], built["eval_late"][3]) for k in ("train_early", "train_all")
    }
    assert max(res["leak_check_max_abs_pred_delta"].values()) < 1e-9, "누수: 가린 다이 결과가 특징에 들어갔다"

    res["elapsed_s"] = round(time.time() - t0, 1)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    (paths.RESULTS / "ops_e1.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res["finding"], ensure_ascii=False, indent=2))
    print(f"완료 {res['elapsed_s']}s → artifacts/results/ops_e1.json")


if __name__ == "__main__":
    main()
