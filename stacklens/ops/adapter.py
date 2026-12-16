"""현장 연동 모의 어댑터 (DESIGN) — 계약은 docs/design/0002-mes-contract.md.

실제 MES·수율 시스템과 연동하지 않는다. "끼울 수 있다"를 보이기 위한 JSON 입출력 경계다.

- 입력 검증: 형식이 틀린 요청은 판정 전에 오류 목록으로 돌려준다(어느 필드가 왜 틀렸는지).
- 판정: score_wafer + 규칙 엔진 그대로. 계약 위반 웨이퍼는 BLOCKED.
- 제외 다이: SCREEN_HIGH_RISK인 웨이퍼의 고위험 통과 다이 좌표와 (있으면) 다이 ID(ECID).
- 멱등성: 같은 lot·같은 맵·같은 모델/규칙 버전이면 같은 키 → 저장된 응답을 그대로 돌려준다.
  MES가 타임아웃 뒤 재시도해도 판정이 두 번 나가지 않는다.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from stacklens.advisor.report import ACTION_KO, DEFAULT_RULES, DecisionRules
from stacklens.ops.score import ModelBundle, inputs_hash, rules_version, score_wafer

CONTRACT_VERSION = "0.1"
MAX_WAFERS = 25  # WM-811K lot당 최대 웨이퍼 수
MAP_CHARS = {"0", "1", "2"}


@dataclass
class ContractError:
    code: str
    field: str
    message: str


@dataclass
class Adapter:
    bundle: ModelBundle
    rules: DecisionRules = DEFAULT_RULES
    store: dict = field(default_factory=dict)  # 멱등성 키 → 응답 (운영이라면 DB)

    # ---------------------------------------------------------------- 검증
    def validate(self, req: dict) -> tuple[list[ContractError], list[tuple[str, np.ndarray, list | None]]]:
        errs: list[ContractError] = []
        for f in ("request_id", "lot_id", "product", "wafers"):
            if f not in req:
                errs.append(ContractError("MISSING_FIELD", f, "필수 필드가 없다"))
        wafers = req.get("wafers", [])
        if not isinstance(wafers, list) or not wafers:
            errs.append(ContractError("EMPTY_LOT", "wafers", "웨이퍼가 1장 이상이어야 한다"))
            return errs, []
        if len(wafers) > MAX_WAFERS:
            errs.append(ContractError("TOO_MANY_WAFERS", "wafers", f"lot당 최대 {MAX_WAFERS}장"))
        parsed, ids = [], set()
        for i, w in enumerate(wafers):
            path = f"wafers[{i}]"
            wid = w.get("wafer_id")
            if not wid:
                errs.append(ContractError("MISSING_FIELD", f"{path}.wafer_id", "웨이퍼 ID가 없다"))
                continue
            if wid in ids:
                errs.append(ContractError("DUPLICATE_WAFER", f"{path}.wafer_id", f"중복: {wid}"))
            ids.add(wid)
            rows = w.get("map_rows")
            if not isinstance(rows, list) or not rows or len({len(r) for r in rows}) != 1:
                errs.append(
                    ContractError(
                        "BAD_MAP_SHAPE", f"{path}.map_rows", "같은 길이의 문자열 행 목록이어야 한다"
                    )
                )
                continue
            # 0/1/2 이외 문자는 형식 오류가 아니라 계약 C1 위반으로 넘겨 BLOCKED로 기록한다(값 9 = 판독 불가)
            m = np.array([[int(c) if c.isdigit() else 9 for c in r] for r in rows], dtype=np.uint8)
            die_ids = w.get("die_ids")
            if die_ids is not None and len(die_ids) != int((m > 0).sum()):
                errs.append(
                    ContractError("DIE_ID_COUNT", f"{path}.die_ids", "다이 셀 수와 다이 ID 수가 다르다")
                )
            parsed.append((wid, m, die_ids))
        return errs, parsed

    # ---------------------------------------------------------------- 판정
    def idempotency_key(self, req: dict, parsed) -> str:
        key = {
            "lot_id": req.get("lot_id"),
            "product": req.get("product"),
            "maps": [(wid, inputs_hash(m)) for wid, m, _ in parsed],
            "model": self.bundle.version,
            "rules": rules_version(self.rules),
            "contract": CONTRACT_VERSION,
        }
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:32]

    def handle(self, req: dict) -> dict:
        errs, parsed = self.validate(req)
        base = {
            "contract_version": CONTRACT_VERSION,
            "request_id": req.get("request_id"),
            "lot_id": req.get("lot_id"),
        }
        if errs:
            return {**base, "status": "REJECTED", "errors": [e.__dict__ for e in errs], "wafers": []}

        key = self.idempotency_key(req, parsed)
        if key in self.store:
            return {**self.store[key], "request_id": req.get("request_id"), "replayed": True}

        out_wafers = []
        for wid, m, die_ids in parsed:
            r = score_wafer(0, str(req["lot_id"]), m, self.bundle, self.rules)
            w = {"wafer_id": wid, "status": r.status, "inputs_hash": r.inputs_hash}
            if r.status == "BLOCKED":
                w["block_reason"] = r.block_reason
            else:
                w["action"] = r.action
                w["action_ko"] = ACTION_KO[r.action]
                w["facts"] = {
                    "fail_rate": round(r.fail_rate, 6),
                    "n_pass": r.n_pass,
                    "n_high_risk": r.n_high_risk,
                    "high_risk_share": round(r.high_risk_share, 6),
                    "risk_threshold": round(self.bundle.risk_threshold, 6),
                }
                w["exclude_dies"] = self._exclusions(r, m, die_ids) if r.action == "SCREEN_HIGH_RISK" else []
            out_wafers.append(w)

        resp = {
            **base,
            "status": "OK",
            "idempotency_key": key,
            "model_version": self.bundle.version,
            "rules_version": rules_version(self.rules),
            "feature_version": self.bundle.feature_version,
            "label": "DESIGN — 모의 어댑터, 실제 MES와 연동하지 않음",
            "wafers": out_wafers,
            "errors": [],
            "replayed": False,
        }
        self.store[key] = resp
        return resp

    def _exclusions(self, r, m: np.ndarray, die_ids) -> list[dict]:
        passing = r.die_y == 0
        hi = passing & (r.die_score >= self.bundle.risk_threshold)
        order = np.argsort(-r.die_score[hi], kind="stable")
        coords = r.die_xy[hi][order]
        scores = r.die_score[hi][order]
        index = None
        if die_ids is not None:  # 다이 ID는 다이 셀의 행 우선 순서로 매긴다(계약 문서 3절)
            ii, jj = np.nonzero(m > 0)
            index = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(ii, jj, strict=True))}
        out = []
        for (i, j), s in zip(coords, scores, strict=True):
            d = {"row": int(i), "col": int(j), "risk": round(float(s), 6)}
            if index is not None:
                d["ecid"] = die_ids[index[(int(i), int(j))]]
            out.append(d)
        return out
