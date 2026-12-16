"""운영 O2 · 재생: 앞 구간으로 학습한 챔피언 v0가 늦은 구간 lot을 배치로 받는다 (REAL 데이터, ORDER-ASSUMED 순서).

1. 챔피언 v0: 앞 구간(0~2) valid lot 8,000장으로 학습 (E1의 M_early와 같은 표본·설정)
2. 임계값: 앞 구간 test lot 보정 표본의 통과 다이 점수에서, v1 16단 정책의 선별 비율(상위 q)로 정한다.
   점수 척도는 모델마다 다르므로 임계값은 모델과 함께 고정한다.
3. 기준 프로파일: 앞 구간 test lot의 다른 표본 (챔피언이 학습한 시기의 모습)
4. 재생: 늦은 구간(3~4) test lot을 번호 순으로 250개씩 묶은 배치, 배치마다 웨이퍼 150장.
   배치마다 계약 검사 → 점수 → 판정 → 결정 로그 → 모니터.

질문: E1의 성능 하락이 배치 단위로 어떻게 나타나고, 모니터가 이를 잡는가?
      하락이 작은 맵(제품)에 몰려 있는가?

산출물: artifacts/results/ops_replay.json, artifacts/ops/models/v0.{txt,json},
        data/ops/decisions/run=<run_id>/batch=*.parquet (커밋 안 함)
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict

import duckdb
import numpy as np

from stacklens import paths
from stacklens.advisor.report import DEFAULT_RULES
from stacklens.ops.data import lot_edges, replay_batches, sample_wafers
from stacklens.ops.decision_log import decision_digest, to_frame, write_batch
from stacklens.ops.monitor import build_profile, drift_alerts, edge_fail_frac, silent_failure_alerts
from stacklens.ops.score import FEATURE_VERSION, ModelBundle, rules_version, score_wafer
from stacklens.ops.stream import assert_no_time_leak
from stacklens.ops.train import TRAIN_FOLDS, build_features, fit_model
from stacklens.ops.value import realproxy_cost
from stacklens.pipeline.ingest import decode_map

WARMUP_SEGMENTS = [0, 1, 2]
N_TRAIN, N_CALIB, N_REF = 8000, 600, 600
LOTS_PER_BATCH, PER_BATCH = 250, 150
MODEL_DIR = paths.ARTIFACTS / "ops" / "models"
LOG_ROOT = paths.DATA / "ops" / "decisions"


def screen_fraction() -> float:
    s = json.loads((paths.RESULTS / "summary.json").read_text())
    return float(s["headline"]["stack_16_e1_B4_matched"]["best_q"])


def score_frame(df, bundle):
    res, edge = [], []
    for k in range(len(df)):
        m = decode_map(df.map_bytes.iat[k], df.rows.iat[k], df.cols.iat[k])
        r = score_wafer(int(df.wafer_id.iat[k]), df.lot_name.iat[k], m, bundle, DEFAULT_RULES)
        res.append(r)
        if r.status == "DECIDED":
            edge.append(edge_fail_frac(m))
    return res, edge


def main() -> None:
    t0 = time.time()
    con = duckdb.connect()
    edges = lot_edges(con)

    # 1. 챔피언 v0
    tr = sample_wafers(con, edges, "valid", WARMUP_SEGMENTS, N_TRAIN, seed=11)
    X, y, w, _ = build_features(tr, TRAIN_FOLDS)
    clf = fit_model(X, y, w)
    booster = clf.booster_
    print(f"v0 학습: 웨이퍼 {len(tr):,} · 다이 {len(y):,} ({time.time() - t0:.0f}s)")

    # 2. 임계값 보정
    calib = sample_wafers(con, edges, "test", WARMUP_SEGMENTS, N_CALIB, seed=21)
    Xc, yc, _, _ = build_features(calib)
    q = screen_fraction()
    thr = float(np.quantile(booster.predict(Xc)[yc == 0], 1 - q))
    bundle = ModelBundle("v0", booster.predict, thr, FEATURE_VERSION)
    rv = rules_version(DEFAULT_RULES)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(MODEL_DIR / "v0.txt"))
    meta = {
        "version": "v0",
        "parent": None,
        "feature_version": FEATURE_VERSION,
        "rules_version": rv,
        "train_role": "valid",
        "train_segments": WARMUP_SEGMENTS,
        "train_lot_no_range": [int(tr.lot_no.min()), int(tr.lot_no.max())],
        "n_train_wafers": int(len(tr)),
        "train_sample_hash": hashlib.md5(",".join(map(str, tr.wafer_id)).encode()).hexdigest(),
        "screen_fraction_q": q,
        "risk_threshold": thr,
        "calibration": {"role": "test", "segments": WARMUP_SEGMENTS, "n_wafers": int(len(calib))},
    }
    (MODEL_DIR / "v0.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    # 3. 기준 프로파일
    ref_df = sample_wafers(con, edges, "test", WARMUP_SEGMENTS, N_REF, seed=22)
    ref_res, ref_edge = score_frame(ref_df, bundle)
    ref = build_profile(ref_res, ref_edge)
    ref_done = [r for r in ref_res if r.status == "DECIDED"]
    ref_value = realproxy_cost(
        np.concatenate([r.die_score for r in ref_done]), np.concatenate([r.die_y for r in ref_done]), q
    )
    print(
        f"기준: 웨이퍼내AUC {ref.within_wafer_auc:.4f} · 판정 {np.round(ref.action_mix, 3)} ({time.time() - t0:.0f}s)"
    )

    # 4. 재생
    batches = replay_batches(con, edges, WARMUP_SEGMENTS[-1], LOTS_PER_BATCH, PER_BATCH, seed=31)
    assert_no_time_leak(tr.lot_no, [b.first_lot_no for b, _ in batches])
    run_id = f"replay-v0-L{LOTS_PER_BATCH}-W{PER_BATCH}"
    shutil.rmtree(LOG_ROOT / f"run={run_id}", ignore_errors=True)  # 같은 설정의 재실행은 새 실행으로 본다

    rows, all_res, all_edge = [], [], []
    for b, df in batches:
        res, edge = score_frame(df, bundle)
        prof = build_profile(res, edge)
        alerts = drift_alerts(prof, ref) + silent_failure_alerts(res)
        log = to_frame(res, run_id, b.batch_id, bundle, rv)
        write_batch(log, LOG_ROOT)
        all_res += res
        all_edge += edge
        done = [r for r in res if r.status == "DECIDED"]
        value = realproxy_cost(
            np.concatenate([r.die_score for r in done]), np.concatenate([r.die_y for r in done]), q
        )
        rows.append(
            {
                "batch_id": b.batch_id,
                "lot_no_range": [b.first_lot_no, b.last_lot_no],
                "n_lots": len(b.lot_names),
                "profile": prof.to_dict(),
                "alerts": [asdict(a) for a in alerts],
                "decision_digest": decision_digest(log),
                "value_realproxy": value,
            }
        )
        names = ",".join(a.name.split("_", 1)[1] for a in alerts) or "-"
        print(
            f"  배치 {b.batch_id:2d} lot {b.first_lot_no}-{b.last_lot_no} 웨이퍼 {prof.n_wafers} "
            f"AUC {prof.within_wafer_auc:.3f} 작은맵비중 {prof.size_mix[0] + prof.size_mix[1]:.2f} 경보 {names}"
        )

    late = build_profile(all_res, all_edge)
    out = {
        "label": "REAL data, ORDER-ASSUMED (lot 번호 = 도착 순서 가정)",
        "run_id": run_id,
        "model": meta,
        "segment_edges_lot_no": edges.tolist(),
        "reference": ref.to_dict(),
        "reference_value_realproxy": ref_value,
        "late_overall": late.to_dict(),
        "batches": rows,
        "summary": {
            "n_batches": len(rows),
            "batches_with_alert": sum(bool(r["alerts"]) for r in rows),
            "alert_counts": {
                n: sum(any(a["name"] == n for a in r["alerts"]) for r in rows)
                for n in sorted({a["name"] for r in rows for a in r["alerts"]})
            },
            "within_auc_drop_overall": ref.within_wafer_auc - late.within_wafer_auc,
            "within_auc_by_size_ref": ref.by_size_within_auc,
            "within_auc_by_size_late": late.by_size_within_auc,
            "value_policy_gain_reference": ref_value["policy_gain"],
            "value_policy_gain_late_mean": float(
                np.nanmean([r["value_realproxy"]["policy_gain"] for r in rows])
            ),
            "value_screen_increment_reference": ref_value["screen_increment"],
            "value_screen_increment_late_mean": float(
                np.nanmean([r["value_realproxy"]["screen_increment"] for r in rows])
            ),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (paths.RESULTS / "ops_replay.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
    print(f"완료 {out['elapsed_s']}s → artifacts/results/ops_replay.json")


if __name__ == "__main__":
    main()
