"""결정 로그 — "누가, 어떤 모델·규칙으로, 이 웨이퍼를 어떻게 처분했나"를 언제든 답한다.

배치 하나 = parquet 파일 하나, 덮어쓰지 않고 추가만 한다. 시각은 벽시계가 아니라 배치 번호다
(같은 입력을 다시 재생하면 같은 로그가 나와야 롤백 재현을 검증할 수 있다).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from stacklens.ops.score import ModelBundle, WaferResult

COLUMNS = [
    "run_id",
    "batch_id",
    "lot_name",
    "wafer_id",
    "model_version",
    "rules_version",
    "feature_version",
    "status",
    "block_reason",
    "action",
    "n_dies",
    "fail_rate",
    "n_pass",
    "n_high_risk",
    "high_risk_share",
    "inputs_hash",
]


def to_frame(
    results: list[WaferResult], run_id: str, batch_id: int, bundle: ModelBundle, rules_ver: str
) -> pd.DataFrame:
    rows = [
        {
            "run_id": run_id,
            "batch_id": batch_id,
            "lot_name": r.lot_name,
            "wafer_id": r.wafer_id,
            "model_version": bundle.version,
            "rules_version": rules_ver,
            "feature_version": bundle.feature_version,
            "status": r.status,
            "block_reason": r.block_reason,
            "action": r.action,
            "n_dies": r.n_dies,
            "fail_rate": r.fail_rate,
            "n_pass": r.n_pass,
            "n_high_risk": r.n_high_risk,
            "high_risk_share": r.high_risk_share,
            "inputs_hash": r.inputs_hash,
        }
        for r in results
    ]
    return pd.DataFrame(rows, columns=COLUMNS).sort_values("wafer_id").reset_index(drop=True)


def write_batch(df: pd.DataFrame, root: Path) -> Path:
    """root/run=<id>/batch=<n>.parquet. 이미 있으면 실패한다(추가만, 덮어쓰기 없음)."""
    run_id, batch_id = df.run_id.iat[0], int(df.batch_id.iat[0])
    out = Path(root) / f"run={run_id}" / f"batch={batch_id:04d}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"결정 로그는 덮어쓰지 않는다: {out}")
    df.to_parquet(out, index=False)
    return out


def decision_digest(df: pd.DataFrame) -> str:
    """입력과 판정만으로 만든 지문. 같은 입력·같은 모델이면 실행이 달라도 같아야 한다."""
    key = df.sort_values("wafer_id")[["wafer_id", "inputs_hash", "status", "action", "n_high_risk"]]
    return hashlib.md5(key.to_csv(index=False).encode()).hexdigest()
