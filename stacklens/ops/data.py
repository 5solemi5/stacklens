"""운영 실험용 silver 접근 (ORDER-ASSUMED 구간·배치).

맵 바이트 전체를 메모리에 올리지 않도록 표본은 SQL에서 고른다. 표본은 `hash(wafer_id, seed)` 순서로
뽑아 DuckDB 병렬 스캔 순서와 무관하게 결정적이다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stacklens import paths
from stacklens.ops.stream import N_SEGMENTS, Batch, assign_segment, make_batches, segment_edges

GLOB = str(paths.SILVER / "wafers" / "part-*.parquet")
LOT_NO_SQL = "cast(regexp_extract(lot_name, '(\\d+)$') as bigint)"
COLS = f"wafer_id, lot_name, {LOT_NO_SQL} as lot_no, rows, cols, map_bytes, fail_rate"


def lot_edges(con) -> np.ndarray:
    lot_nos = con.execute(f"select {LOT_NO_SQL} from read_parquet('{GLOB}')").fetchnumpy()
    return segment_edges(next(iter(lot_nos.values())), N_SEGMENTS)


def _range_cond(edges: np.ndarray, segments: list[int]) -> list[str]:
    lo, hi = min(segments), max(segments)
    assert segments == list(range(lo, hi + 1)), "구간은 연속이어야 한다"
    cond = []
    if lo > 0:
        cond.append(f"{LOT_NO_SQL} > {int(edges[lo - 1])}")
    if hi < len(edges):
        cond.append(f"{LOT_NO_SQL} <= {int(edges[hi])}")
    return cond


def sample_wafers(con, edges: np.ndarray, role: str, segments: list[int], n: int, seed: int) -> pd.DataFrame:
    """연속된 구간의 lot 번호 범위에서 웨이퍼 n장을 고정 시드로 뽑는다."""
    cond = [f"role = '{role}'", *_range_cond(edges, segments)]
    df = con.execute(
        f"select {COLS} from read_parquet('{GLOB}') where {' and '.join(cond)} "
        f"order by hash(wafer_id, {int(seed)}) limit {int(n)}"
    ).df()
    assert np.isin(assign_segment(df.lot_no.to_numpy(), edges), segments).all(), "SQL 범위와 구간 정의 불일치"
    return df.sort_values("wafer_id").reset_index(drop=True)


def replay_batches(
    con, edges: np.ndarray, after_segment: int, lots_per_batch: int, per_batch: int, seed: int
) -> list[tuple[Batch, pd.DataFrame]]:
    """after_segment 이후 구간의 test lot을 번호 순 배치로 묶고, 배치마다 웨이퍼 per_batch장을 뽑는다."""
    start_after = int(edges[after_segment])
    meta = con.execute(
        f"select wafer_id, lot_name from read_parquet('{GLOB}') "
        f"where role = 'test' and {LOT_NO_SQL} > {start_after}"
    ).df()
    batches = make_batches(meta.lot_name.unique(), lots_per_batch, start_after=start_after)
    lot_to_batch = {lot: b.batch_id for b in batches for lot in b.lot_names}
    meta["batch_id"] = meta.lot_name.map(lot_to_batch)
    chosen = (
        con.execute(
            f"select wafer_id, hash(wafer_id, {int(seed)}) as h from read_parquet('{GLOB}') "
            f"where role = 'test' and {LOT_NO_SQL} > {start_after}"
        )
        .df()
        .merge(meta, on="wafer_id")
        .sort_values(["batch_id", "h"])
        .groupby("batch_id")
        .head(per_batch)
    )
    ids = ",".join(map(str, chosen.wafer_id))
    maps = con.execute(f"select {COLS} from read_parquet('{GLOB}') where wafer_id in ({ids})").df()
    maps["batch_id"] = maps.lot_name.map(lot_to_batch)
    return [
        (b, maps[maps.batch_id == b.batch_id].sort_values("wafer_id").reset_index(drop=True)) for b in batches
    ]
