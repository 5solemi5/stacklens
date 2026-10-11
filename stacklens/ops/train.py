"""운영 모델 학습 — 공간 특징만 쓰는 다이 위험 모델 (v1 B3와 같은 특징·하이퍼파라미터)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from stacklens.pipeline.ingest import decode_map
from stacklens.risk.features import cross_masked_features

TRAIN_FOLDS = [0, 1, 2]  # v1과 같게: 학습은 웨이퍼당 3/10 폴드만(비용), 평가는 10폴드 전부
# v1 scripts/train_risk.py와 같은 하이퍼파라미터
LGBM_PARAMS = dict(
    n_estimators=800,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=200,
    subsample=0.5,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
    random_state=0,
)


def build_features(df: pd.DataFrame, folds=None):
    """웨이퍼 표본 → (X, y, wafer_id, maps). folds=None이면 모든 다이."""
    Xs, ys, ws, maps = [], [], [], []
    for k in range(len(df)):
        m = decode_map(df.map_bytes.iat[k], df.rows.iat[k], df.cols.iat[k])
        X, y, _ = cross_masked_features(m, None, folds_to_use=folds)
        Xs.append(X)
        ys.append(y)
        ws.append(np.full(len(y), df.wafer_id.iat[k], dtype=np.int64))
        maps.append(m)
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws), maps


def fit_model(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> lgb.LGBMClassifier:
    """학습 웨이퍼의 10%를 웨이퍼 단위로 떼어 early stopping에 쓴다(v1과 같음)."""
    uw = np.unique(w)
    es_w = np.random.default_rng(0).choice(uw, len(uw) // 10, replace=False)
    es = np.isin(w, es_w)
    m = lgb.LGBMClassifier(**LGBM_PARAMS)
    m.fit(X[~es], y[~es], eval_set=[(X[es], y[es])], callbacks=[lgb.early_stopping(50, verbose=False)])
    return m
