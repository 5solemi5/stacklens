"""운영 재생 스트림 (ORDER-ASSUMED).

WM-811K에는 시각 정보가 없다. lot 이름의 번호(lot1, lot2, …)를 **도착 순서로 가정**하고,
그 순서대로 lot을 배치로 묶어 "라인에 매일 들어오는 웨이퍼"를 재생한다. 데이터는 실제이고
순서만 가정이다. 이 가정 위의 결과에는 ORDER-ASSUMED 라벨을 붙인다.

시간 누수 규칙: 재생에 쓰는 모델은 재생 구간보다 **앞선** lot으로만 학습해야 한다.
v1 위험 모델은 모든 구간의 valid lot으로 학습했으므로 재생 관점에서는 미래를 본 모델이다.
`assert_no_time_leak`이 이 규칙을 강제한다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

N_SEGMENTS = 5
_LOT_NO = re.compile(r"(\d+)$")


def lot_number(lot_name: str) -> int:
    """'lot123' → 123. 번호가 없으면 순서를 정할 수 없으므로 실패한다."""
    m = _LOT_NO.search(lot_name)
    if m is None:
        raise ValueError(f"lot 번호를 읽을 수 없다: {lot_name!r}")
    return int(m.group(1))


def segment_edges(wafer_lot_numbers: Sequence[int], n_segments: int = N_SEGMENTS) -> np.ndarray:
    """웨이퍼 수가 비슷하도록 구간 경계(lot 번호)를 정한다.

    경계는 lot 번호이므로 한 lot이 두 구간에 걸치지 않는다. 반환 길이는 n_segments - 1.
    구간 s에는 edges[s-1] < lot 번호 <= edges[s] 인 lot이 들어간다.
    """
    a = np.asarray(wafer_lot_numbers)
    if a.size == 0:
        raise ValueError("빈 입력으로는 구간을 나눌 수 없다")
    q = np.quantile(a, np.linspace(0, 1, n_segments + 1)[1:-1])
    return np.floor(q).astype(np.int64)


def assign_segment(lot_numbers: Sequence[int] | np.ndarray, edges: np.ndarray) -> np.ndarray:
    """lot 번호 → 구간 번호(0..len(edges))."""
    return np.searchsorted(edges, np.asarray(lot_numbers), side="left")


@dataclass(frozen=True)
class Batch:
    batch_id: int
    lot_names: tuple[str, ...]
    first_lot_no: int
    last_lot_no: int


def make_batches(lot_names: Iterable[str], lots_per_batch: int, start_after: int = 0) -> list[Batch]:
    """lot을 번호 순으로 정렬해 연속된 lots_per_batch개씩 묶는다.

    start_after 이하 번호의 lot은 재생에서 뺀다(워밍업 구간). 같은 입력이면 항상 같은 배치가 나온다.
    마지막 배치는 lots_per_batch보다 작을 수 있다.
    """
    if lots_per_batch < 1:
        raise ValueError("lots_per_batch는 1 이상")
    uniq = sorted({(lot_number(n), n) for n in lot_names if lot_number(n) > start_after})
    out = []
    for b, i in enumerate(range(0, len(uniq), lots_per_batch)):
        chunk = uniq[i : i + lots_per_batch]
        out.append(Batch(b, tuple(n for _, n in chunk), chunk[0][0], chunk[-1][0]))
    return out


def assert_no_time_leak(train_lot_numbers: Iterable[int], eval_lot_numbers: Iterable[int]) -> None:
    """학습에 쓴 가장 늦은 lot이 평가·재생의 가장 이른 lot보다 앞서야 한다."""
    tr, ev = list(train_lot_numbers), list(eval_lot_numbers)
    if not tr or not ev:
        raise ValueError("학습·평가 lot이 비어 있다")
    if max(tr) >= min(ev):
        raise AssertionError(f"시간 누수: 학습 lot 최대 {max(tr)} ≥ 평가 lot 최소 {min(ev)}")
