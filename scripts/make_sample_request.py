"""API 실습용 요청 JSON 만들기 — silver에서 늦은 구간 test lot 하나를 골라 계약 0002 형식으로 저장한다.

사용: .venv/bin/python scripts/make_sample_request.py [lot_name] [--out 파일]
lot을 주지 않으면 SCREEN_HIGH_RISK가 나오기 쉬운 늦은 구간 lot 중 하나를 고른다.
다이 ID(ECID)는 공개 데이터에 없으므로 "<lot>-<wafer>-<순번>" 형식으로 만든다(DESIGN).
"""

from __future__ import annotations

import argparse
import json

import duckdb

from stacklens import paths
from stacklens.ops.data import GLOB, LOT_NO_SQL
from stacklens.pipeline.ingest import decode_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lot", nargs="?", default=None)
    ap.add_argument("--out", default=str(paths.ARTIFACTS / "ops" / "sample_request.json"))
    a = ap.parse_args()

    con = duckdb.connect()
    lot = (
        a.lot
        or con.execute(
            f"select lot_name from read_parquet('{GLOB}') where role='test' and {LOT_NO_SQL} > 40718 "
            "group by 1 having count(*) >= 5 order by hash(lot_name, 7) limit 1"
        ).fetchone()[0]
    )
    df = con.execute(
        f"select wafer_index, rows, cols, map_bytes from read_parquet('{GLOB}') where lot_name = ? order by wafer_index",
        [lot],
    ).df()
    if df.empty:
        raise SystemExit(f"lot을 찾지 못했다: {lot}")

    wafers = []
    for r in df.itertuples():
        m = decode_map(r.map_bytes, r.rows, r.cols)
        wid = f"W{int(r.wafer_index):02d}"
        n_dies = int((m > 0).sum())
        wafers.append(
            {
                "wafer_id": wid,
                "map_rows": ["".join(map(str, row)) for row in m],
                "die_ids": [f"{lot}-{wid}-{k:04d}" for k in range(n_dies)],
            }
        )
    req = {
        "request_id": f"demo-{lot}",
        "lot_id": lot,
        "product": f"{df.rows.iat[0]}x{df.cols.iat[0]}",
        "test_step": "EDS",
        "wafers": wafers,
    }
    from pathlib import Path

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(req, ensure_ascii=False))
    print(f"{a.out} ← lot {lot}, 웨이퍼 {len(wafers)}장, 제품 {req['product']}")


if __name__ == "__main__":
    main()
