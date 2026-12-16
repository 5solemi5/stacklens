"""재생 스트림 불변식 — 순서 가정과 시간 누수 방지."""

import importlib.util

import numpy as np
import pytest

from stacklens import paths
from stacklens.ops.stream import (
    assert_no_time_leak,
    assign_segment,
    lot_number,
    make_batches,
    segment_edges,
)
from stacklens.risk.metrics import capture_at_top, within_wafer_auc


def test_lot_number_parses_suffix_and_rejects_missing():
    assert lot_number("lot1") == 1
    assert lot_number("lot47543") == 47543
    with pytest.raises(ValueError):
        lot_number("lotA")


def test_segments_never_split_a_lot_and_are_ordered():
    rng = np.random.default_rng(0)
    lots = np.repeat(np.arange(1, 501), rng.integers(1, 26, 500))  # lot마다 웨이퍼 1~25장
    edges = segment_edges(lots, 5)
    seg = assign_segment(lots, edges)
    assert len(edges) == 4 and np.all(np.diff(edges) >= 0)
    for lot in np.unique(lots):
        assert len(np.unique(seg[lots == lot])) == 1  # 한 lot은 한 구간
    first_seg_by_lot = np.array([seg[lots == lot][0] for lot in np.unique(lots)])
    assert np.all(np.diff(first_seg_by_lot) >= 0)  # 번호가 늘면 구간도 단조 증가


def test_batches_follow_lot_order_and_skip_warmup():
    names = [f"lot{n}" for n in [10, 2, 7, 3, 3, 15, 1, 12]]
    b = make_batches(names, lots_per_batch=2, start_after=2)
    assert [x.lot_names for x in b] == [("lot3", "lot7"), ("lot10", "lot12"), ("lot15",)]
    assert all(x.first_lot_no > 2 for x in b)
    assert make_batches(names, 2, 2) == b  # 결정적


def test_time_leak_guard():
    assert_no_time_leak([1, 5, 9], [10, 11])
    with pytest.raises(AssertionError):
        assert_no_time_leak([1, 5, 10], [10, 11])


def _load_v1_train_risk():
    spec = importlib.util.spec_from_file_location("train_risk_v1", paths.ROOT / "scripts" / "train_risk.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_metrics_match_v1_definitions():
    v1 = _load_v1_train_risk()
    rng = np.random.default_rng(1)
    wid = np.repeat(np.arange(30), 40)
    y = (rng.random(wid.size) < 0.15).astype(int)
    s = y * 0.3 + rng.random(wid.size)
    assert within_wafer_auc(s, y, wid) == v1.within_wafer_auc(s, y, wid)
    assert capture_at_top(s, y, wid, 0.05) == v1.capture_at_top(s, y, wid, 0.05)
