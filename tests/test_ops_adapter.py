"""운영 O4 — 현장 연동 모의 어댑터 계약 (docs/design/0002-mes-contract.md)."""

import numpy as np

from stacklens.ops.adapter import Adapter
from stacklens.ops.score import ModelBundle
from stacklens.risk.features import DIE_FEATURE_NAMES

N8 = DIE_FEATURE_NAMES.index("n8_fail")


def wafer_rows(seed, size=24, rate=0.05, blob=True):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size))
    disk = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size / 2 - 1) ** 2
    m = np.where(disk, 1, 0).astype(np.uint8)
    m[disk & (rng.random(m.shape) < rate)] = 2
    if blob:
        m[disk & ((yy - 8) ** 2 + (xx - 8) ** 2 < 10)] = 2
    return ["".join(map(str, r)) for r in m], int(disk.sum())


def adapter(thr=0.25):
    return Adapter(ModelBundle("v-test", lambda X: np.clip(X[:, N8] / 8, 0, 1), thr))


def request(n=3, **over):
    wafers = []
    for i in range(n):
        rows, n_dies = wafer_rows(i)
        wafers.append(
            {"wafer_id": f"W{i:02d}", "map_rows": rows, "die_ids": [f"E{i}-{k}" for k in range(n_dies)]}
        )
    return {
        "request_id": "req-1",
        "lot_id": "LOT-A",
        "product": "P24",
        "test_step": "EDS",
        "wafers": wafers,
        **over,
    }


def test_valid_request_returns_actions_versions_and_exclusions():
    resp = adapter().handle(request())
    assert resp["status"] == "OK" and resp["errors"] == []
    assert resp["model_version"] == "v-test" and resp["rules_version"].startswith("adr0003-")
    for w in resp["wafers"]:
        assert w["status"] == "DECIDED" and w["action"] in {
            "RELEASE",
            "SCREEN_HIGH_RISK",
            "HOLD_REVIEW",
            "SCRAP_CANDIDATE",
        }
        if w["action"] == "SCREEN_HIGH_RISK":
            assert len(w["exclude_dies"]) == w["facts"]["n_high_risk"] > 0
            assert all(
                d["risk"] >= w["facts"]["risk_threshold"] and d["ecid"].startswith("E")
                for d in w["exclude_dies"]
            )
        else:
            assert w["exclude_dies"] == []
    assert any(w["action"] == "SCREEN_HIGH_RISK" for w in resp["wafers"])


def test_exclusions_point_at_passing_dies_only():
    req = request(1)
    resp = adapter().handle(req)
    rows = req["wafers"][0]["map_rows"]
    for d in resp["wafers"][0]["exclude_dies"]:
        assert rows[d["row"]][d["col"]] == "1"  # 이미 불량인 다이는 제외 목록에 넣지 않는다


def test_retry_is_idempotent():
    a = adapter()
    first = a.handle(request())
    again = a.handle(request(request_id="req-2"))  # MES 재시도: 요청 ID만 다르다
    assert again["replayed"] is True and again["request_id"] == "req-2"
    assert again["idempotency_key"] == first["idempotency_key"] and again["wafers"] == first["wafers"]


def test_different_model_version_gets_a_new_key():
    k1 = adapter().handle(request())["idempotency_key"]
    other = Adapter(ModelBundle("v-other", lambda X: np.clip(X[:, N8] / 8, 0, 1), 0.25))
    assert other.handle(request())["idempotency_key"] != k1


def test_malformed_request_is_rejected_with_field_level_errors():
    req = request(2)
    del req["product"]
    req["wafers"][1]["map_rows"] = ["0110", "01"]  # 행 길이가 다르다
    req["wafers"][0]["die_ids"] = ["only-one"]
    resp = adapter().handle(req)
    assert resp["status"] == "REJECTED" and resp["wafers"] == []
    got = {(e["code"], e["field"]) for e in resp["errors"]}
    assert ("MISSING_FIELD", "product") in got
    assert ("BAD_MAP_SHAPE", "wafers[1].map_rows") in got
    assert ("DIE_ID_COUNT", "wafers[0].die_ids") in got


def test_unknown_map_value_is_blocked_not_crashed():
    req = request(2)
    row = req["wafers"][1]["map_rows"][5]
    req["wafers"][1]["map_rows"][5] = row[:10] + "7" + row[11:]
    req["wafers"][1].pop("die_ids")
    resp = adapter().handle(req)
    statuses = {w["wafer_id"]: w["status"] for w in resp["wafers"]}
    assert statuses == {"W00": "DECIDED", "W01": "BLOCKED"}
    assert resp["wafers"][1]["block_reason"] == "C1_map_value_domain"


def test_http_api_contract():
    fastapi = __import__("pytest").importorskip("fastapi")  # noqa: F841 — 선택 의존성
    from fastapi.testclient import TestClient

    from stacklens.ops.api import create_app

    c = TestClient(create_app(adapter().bundle))
    assert c.get("/health/live").json() == {"status": "live"}
    assert c.get("/health/ready").json()["model_version"] == "v-test"
    ok = c.post("/v1/lots/LOT-A/disposition", json=request())
    assert ok.status_code == 200 and ok.json()["status"] == "OK"
    bad = request()
    del bad["wafers"]
    r = c.post("/v1/lots/LOT-A/disposition", json=bad)
    assert r.status_code == 422 and r.json()["status"] == "REJECTED"
    assert c.post("/v1/lots/LOT-B/disposition", json=request()).status_code == 422  # 경로·본문 lot 불일치


def test_http_ready_is_503_when_model_missing(tmp_path, monkeypatch):
    __import__("pytest").importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("STACKLENS_REGISTRY", str(tmp_path / "none.json"))
    from stacklens.ops.api import create_app

    c = TestClient(create_app())
    assert c.get("/health/live").status_code == 200  # 살아 있지만
    assert c.get("/health/ready").status_code == 503  # 판정할 준비는 안 됐다
