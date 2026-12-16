"""운영 O3 · 통제된 재학습 재생 (REAL 데이터, ORDER-ASSUMED 순서).

O2와 같은 배치(같은 표본)를 흘려보내되, 이번에는 모델을 바꿀 수 있다.

- 재학습 트리거: 제품 구성 보정 성능 경보(critical)가 뜨거나, 마지막 학습 후 RETRAIN_EVERY 배치가 지나면
- 후보 학습: 최근 WINDOW 배치의 웨이퍼 + v0 학습 표본 일부(ANCHOR, 앞 시기를 잊지 않게)
  가린 다이 예측은 배치가 오는 순간 정답이 있으므로, 방금 지나간 배치로 바로 학습할 수 있다.
- 그림자 채점: 후보는 다음 배치를 챔피언과 함께 채점한다. 판정 로그에는 챔피언 결과만 남는다.
- 게이트 G1~G5 → 승격 / 기각 / 사람 승인 필요. 모든 사건은 레지스트리 history에 남는다.

실험
- E2: 고정 챔피언(O2) vs 통제된 재학습, 배치별 웨이퍼 내 AUC
- E3: 입력 경보(제품별 비교)가 실제 성능 하락을 얼마나 맞히나
- 롤백 재현: 끝난 뒤 v0로 롤백하고 첫 배치를 다시 채점해, O2에서 v0가 낸 결정 지문과 같은지 확인

산출물: artifacts/results/ops_retrain.json, artifacts/ops/registry.json, artifacts/ops/models/v*.txt
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from stacklens import paths
from stacklens.advisor.report import DEFAULT_RULES
from stacklens.ops.data import lot_edges, replay_batches, sample_wafers
from stacklens.ops.decision_log import decision_digest, to_frame, write_batch
from stacklens.ops.gate import evaluate_gate, flip_rate, leak_delta
from stacklens.ops.monitor import build_profile, drift_alerts, edge_fail_frac, silent_failure_alerts
from stacklens.ops.registry import Registry
from stacklens.ops.score import FEATURE_VERSION, ModelBundle, rules_version, score_wafer
from stacklens.ops.train import TRAIN_FOLDS, build_features, fit_model
from stacklens.ops.value import realproxy_cost
from stacklens.pipeline.ingest import decode_map
from stacklens.risk.features import masked_die_features
from stacklens.risk.metrics import within_wafer_auc

WARMUP_SEGMENTS = [0, 1, 2]
LOTS_PER_BATCH, PER_BATCH, REPLAY_SEED = 250, 150, 31  # O2와 같은 배치·표본
WINDOW, ANCHOR, RETRAIN_EVERY = 4, 2000, 4
N_REF = 600
MODEL_DIR = paths.ARTIFACTS / "ops" / "models"
REGISTRY = paths.ARTIFACTS / "ops" / "registry.json"
LOG_ROOT = paths.DATA / "ops" / "decisions"


def honest_features(m, masked):
    return masked_die_features(m, masked)[0]


def load_bundle(version: str) -> ModelBundle:
    meta = json.loads((MODEL_DIR / f"{version}.json").read_text())
    booster = lgb.Booster(model_file=str(MODEL_DIR / f"{version}.txt"))
    return ModelBundle(version, booster.predict, float(meta["risk_threshold"]), meta["feature_version"])


def score_df(df: pd.DataFrame, bundle: ModelBundle):
    res, edge, maps = [], [], []
    for k in range(len(df)):
        m = decode_map(df.map_bytes.iat[k], df.rows.iat[k], df.cols.iat[k])
        r = score_wafer(int(df.wafer_id.iat[k]), df.lot_name.iat[k], m, bundle, DEFAULT_RULES)
        res.append(r)
        maps.append(m)
        if r.status == "DECIDED":
            edge.append(edge_fail_frac(m))
    return res, edge, maps


def die_arrays(res):
    done = [r for r in res if r.status == "DECIDED"]
    return (
        np.concatenate([r.die_y for r in done]),
        np.concatenate([np.full(len(r.die_y), r.wafer_id) for r in done]),
    )


def main() -> None:
    t0 = time.time()
    con = duckdb.connect()
    edges = lot_edges(con)
    q = json.loads((paths.RESULTS / "summary.json").read_text())["headline"]["stack_16_e1_B4_matched"][
        "best_q"
    ]
    rv = rules_version(DEFAULT_RULES)
    o2 = json.loads((paths.RESULTS / "ops_replay.json").read_text())

    # 레지스트리: 이 실험의 상태를 처음부터 만든다. v0는 O2에서 저장한 모델.
    for f in MODEL_DIR.glob("v[1-9]*"):
        f.unlink()
    REGISTRY.unlink(missing_ok=True)
    reg = Registry(REGISTRY)
    reg.register("v0", json.loads((MODEL_DIR / "v0.json").read_text()))
    reg.promote("v0", None, "워밍업 구간으로 학습한 초기 챔피언")
    bundles = {"v0": load_bundle("v0")}

    # 고정 기준셋(G2) — O2 기준 프로파일과 같은 표본
    ref_df = sample_wafers(con, edges, "test", WARMUP_SEGMENTS, N_REF, seed=22)
    ref_res, ref_edge, _ = score_df(ref_df, bundles["v0"])
    ref_profile = build_profile(ref_res, ref_edge)
    ref_X = np.vstack([r.die_X for r in ref_res if r.status == "DECIDED"])
    ref_y, ref_w = die_arrays(ref_res)

    def ref_eval(bundle):
        s = bundle.predict(ref_X)
        res = [r for r in ref_res if r.status == "DECIDED"]
        off, prof_res = 0, []
        for r in res:
            n = len(r.die_y)
            r2 = type(r)(**{**r.__dict__, "die_score": s[off : off + n]})
            prof_res.append(r2)
            off += n
        p = build_profile(prof_res, ref_edge)
        return p.within_wafer_auc, p.by_size_within_auc

    anchor_full = sample_wafers(con, edges, "valid", WARMUP_SEGMENTS, 8000, seed=11)
    anchor_df = anchor_full.sample(n=ANCHOR, random_state=0).sort_values("wafer_id").reset_index(drop=True)
    Xa, ya, wa, _ = build_features(anchor_df, TRAIN_FOLDS)
    print(f"준비 완료 ({time.time() - t0:.0f}s)")

    batches = replay_batches(con, edges, WARMUP_SEGMENTS[-1], LOTS_PER_BATCH, PER_BATCH, REPLAY_SEED)
    run_id = f"retrain-W{WINDOW}-A{ANCHOR}-E{RETRAIN_EVERY}"
    shutil.rmtree(LOG_ROOT / f"run={run_id}", ignore_errors=True)

    seen: list[pd.DataFrame] = []
    challenger: str | None = None
    last_train_batch = -1
    next_v = 1
    rows = []
    for b, df in batches:
        champ = reg.champion
        res, edge, maps = score_df(df, bundles[champ])
        log = to_frame(res, run_id, b.batch_id, bundles[champ], rv)
        write_batch(log, LOG_ROOT)
        prof = build_profile(res, edge)
        alerts = drift_alerts(prof, ref_profile) + silent_failure_alerts(res)
        y, w = die_arrays(res)
        champ_scores = np.concatenate([r.die_score for r in res if r.status == "DECIDED"])
        row = {
            "batch_id": b.batch_id,
            "lot_no_range": [b.first_lot_no, b.last_lot_no],
            "champion": champ,
            "within_wafer_auc": prof.within_wafer_auc,
            "alerts": [{"name": a.name, "severity": a.severity, "value": a.value} for a in alerts],
            "value_realproxy": realproxy_cost(champ_scores, y, q),
            "gate": None,
        }

        # 그림자 채점과 게이트
        if challenger is not None:
            cand = bundles[challenger]
            c_res, _, _ = score_df(df, cand)
            cand_scores = np.concatenate([r.die_score for r in c_res if r.status == "DECIDED"])
            fut = (within_wafer_auc(champ_scores, y, w)[0], within_wafer_auc(cand_scores, y, w)[0])
            ref_c, ref_k = ref_eval(bundles[champ]), ref_eval(cand)
            g = evaluate_gate(
                future_auc=fut,
                reference_auc=(ref_c[0], ref_k[0]),
                reference_by_size=(ref_c[1], ref_k[1]),
                leak=leak_delta(cand.predict, honest_features, maps, n=20),
                flips=flip_rate(
                    [r.action for r in res if r.status == "DECIDED"],
                    [r.action for r in c_res if r.status == "DECIDED"],
                ),
                cost=(realproxy_cost(champ_scores, y, q)["cost"], realproxy_cost(cand_scores, y, q)["cost"]),
            )
            gd = g.to_dict()
            if g.decision == "PROMOTE":
                reg.promote(challenger, b.batch_id, "게이트 통과", gate=gd)
            elif g.decision == "REJECT":
                reg.reject(challenger, b.batch_id, "게이트 기각: " + ",".join(g.failed), gate=gd)
            else:  # 사람 승인이 없으므로 이 재생에서는 보류 = 승격하지 않음
                reg.reject(
                    challenger, b.batch_id, "판정 변화가 커서 사람 승인 필요 — 재생에서는 보류", gate=gd
                )
            row["gate"] = {"challenger": challenger, **gd}
            print(f"    게이트 {challenger}: {g.decision} {g.failed or ''}")
            challenger = None

        # 재학습 트리거
        seen.append(df)
        critical = any(a.severity == "critical" and a.name.startswith("perf") for a in alerts)
        due = b.batch_id - last_train_batch >= RETRAIN_EVERY
        if challenger is None and (critical or due) and b.batch_id < len(batches) - 1:
            win = pd.concat(seen[-WINDOW:], ignore_index=True)
            Xw, yw, ww, _ = build_features(win, TRAIN_FOLDS)
            X = np.vstack([Xa, Xw])
            yy = np.concatenate([ya, yw])
            ww_all = np.concatenate([wa, ww])
            clf = fit_model(X, yy, ww_all)
            booster = clf.booster_
            Xc, yc, _, _ = build_features(win)  # 임계값 보정: 최근 창의 통과 다이
            thr = float(np.quantile(booster.predict(Xc)[yc == 0], 1 - q))
            v = f"v{next_v}"
            next_v += 1
            booster.save_model(str(MODEL_DIR / f"{v}.txt"))
            meta = {
                "version": v,
                "parent": champ,
                "feature_version": FEATURE_VERSION,
                "rules_version": rv,
                "trained_after_batch": b.batch_id,
                "window_batches": [int(x.batch_id.iat[0]) for x in seen[-WINDOW:]],
                "n_window_wafers": int(len(win)),
                "n_anchor_wafers": ANCHOR,
                "train_sample_hash": hashlib.md5(
                    ",".join(map(str, sorted(win.wafer_id.tolist() + anchor_df.wafer_id.tolist()))).encode()
                ).hexdigest(),
                "screen_fraction_q": q,
                "risk_threshold": thr,
                "trigger": "critical_perf_alert" if critical else "schedule",
            }
            (MODEL_DIR / f"{v}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
            reg.register(v, meta, at_batch=b.batch_id)
            bundles[v] = load_bundle(v)
            challenger, last_train_batch = v, b.batch_id
            row["trained"] = {"version": v, "trigger": meta["trigger"]}

        rows.append(row)
        print(
            f"  배치 {b.batch_id:2d} 챔피언 {champ} AUC {prof.within_wafer_auc:.3f} "
            f"경보 {','.join(a.name for a in alerts if a.severity != 'info') or '-'}"
            + (f" → 후보 {row['trained']['version']} 학습" if "trained" in row else "")
        )

    # 롤백 재현
    final_champ = reg.champion
    reg.rollback("v0", len(batches), "재현성 확인을 위한 롤백")
    b0, df0 = batches[0]
    res0, _, _ = score_df(df0, bundles[reg.champion])
    digest = decision_digest(to_frame(res0, "rollback-check", 0, bundles["v0"], rv))
    o2_digest = o2["batches"][0]["decision_digest"]
    reg.save()

    # E2·E3
    static = {r["batch_id"]: r["profile"]["within_wafer_auc"] for r in o2["batches"]}
    e2 = [
        {
            "batch_id": r["batch_id"],
            "champion": r["champion"],
            "static_v0": static[r["batch_id"]],
            "managed": r["within_wafer_auc"],
        }
        for r in rows
    ]
    drop_batches = {
        r["batch_id"] for r in rows if any(a["name"] == "perf_within_auc_drop" for a in r["alerts"])
    }
    input_batches = {
        r["batch_id"]
        for r in rows
        if any(a["name"] in ("input_fail_rate_psi", "input_edge_fail_psi") for a in r["alerts"])
    }
    out = {
        "label": "REAL data, ORDER-ASSUMED (lot 번호 = 도착 순서 가정)",
        "run_id": run_id,
        "settings": {
            "window": WINDOW,
            "anchor": ANCHOR,
            "retrain_every": RETRAIN_EVERY,
            "lots_per_batch": LOTS_PER_BATCH,
            "per_batch": PER_BATCH,
        },
        "batches": rows,
        "registry_history": reg.history(),
        "final_champion_before_rollback": final_champ,
        "rollback_reproduction": {
            "o2_v0_batch0_digest": o2_digest,
            "after_rollback_digest": digest,
            "identical": digest == o2_digest,
        },
        "e2": {
            "per_batch": e2,
            "mean_static_v0": float(np.mean([x["static_v0"] for x in e2])),
            "mean_managed": float(np.mean([x["managed"] for x in e2])),
        },
        "e3": {
            "batches_input_alert": sorted(input_batches),
            "batches_perf_alert": sorted(drop_batches),
            "input_alert_precision": len(input_batches & drop_batches) / len(input_batches)
            if input_batches
            else None,
            "input_alert_recall": len(input_batches & drop_batches) / len(drop_batches)
            if drop_batches
            else None,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (paths.RESULTS / "ops_retrain.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {k: out[k] for k in ("final_champion_before_rollback", "rollback_reproduction", "e3")},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(
        f"E2 평균 웨이퍼내AUC: 고정 v0 {out['e2']['mean_static_v0']:.4f} vs 통제된 재학습 {out['e2']['mean_managed']:.4f}"
    )
    print(f"완료 {out['elapsed_s']}s → artifacts/results/ops_retrain.json")


if __name__ == "__main__":
    main()
