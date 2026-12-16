"""모델 레지스트리 — 파일 기반 (ADR-0006).

- 버전마다 메타데이터(부모, 학습 창, 데이터 해시, 임계값, 게이트 결과)와 상태를 남긴다.
- champion 포인터 하나가 "지금 판정에 쓰는 모델"이다. 승격·롤백은 포인터만 바꾼다.
- 모델 파일은 지우지 않는다. 롤백한 버전으로 과거 배치를 다시 돌리면 같은 판정이 나와야 한다.
- 모든 변경은 history에 사건으로 쌓는다(승격·기각·롤백, 언제 = 배치 번호, 왜).

구조는 MLflow Model Registry의 alias(champion/challenger)와 같게 둬서 옮기기 쉽게 했다.
"""

from __future__ import annotations

import json
from pathlib import Path

STATUSES = ("candidate", "champion", "retired", "rejected")


class Registry:
    def __init__(self, path: Path):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        else:
            self.data = {"champion": None, "versions": {}, "history": []}

    # ---------------------------------------------------------------- 조회
    @property
    def champion(self) -> str | None:
        return self.data["champion"]

    def meta(self, version: str) -> dict:
        return self.data["versions"][version]

    def history(self) -> list[dict]:
        return list(self.data["history"])

    # ---------------------------------------------------------------- 변경
    def _event(self, kind: str, version: str, at_batch: int | None, reason: str, **extra) -> None:
        self.data["history"].append(
            {"event": kind, "version": version, "at_batch": at_batch, "reason": reason, **extra}
        )

    def register(self, version: str, meta: dict, at_batch: int | None = None) -> None:
        if version in self.data["versions"]:
            raise ValueError(f"이미 있는 버전: {version}")
        self.data["versions"][version] = {**meta, "status": "candidate"}
        self._event("register", version, at_batch, "학습 완료")

    def promote(self, version: str, at_batch: int | None, reason: str, gate: dict | None = None) -> None:
        if self.meta(version)["status"] == "rejected":
            raise ValueError(f"기각된 버전은 승격할 수 없다: {version}")
        prev = self.champion
        if prev is not None:
            self.data["versions"][prev]["status"] = "retired"
        self.data["versions"][version]["status"] = "champion"
        if gate is not None:
            self.data["versions"][version]["gate"] = gate
        self.data["champion"] = version
        self._event("promote", version, at_batch, reason, previous=prev)

    def reject(self, version: str, at_batch: int | None, reason: str, gate: dict | None = None) -> None:
        self.data["versions"][version]["status"] = "rejected"
        if gate is not None:
            self.data["versions"][version]["gate"] = gate
        self._event("reject", version, at_batch, reason)

    def rollback(self, to_version: str, at_batch: int | None, reason: str) -> None:
        """기각되지 않은 과거 버전으로 champion을 되돌린다. 현재 champion은 retired."""
        st = self.meta(to_version)["status"]
        if st == "rejected":
            raise ValueError(f"기각된 버전으로는 롤백할 수 없다: {to_version}")
        prev = self.champion
        if prev is not None and prev != to_version:
            self.data["versions"][prev]["status"] = "retired"
        self.data["versions"][to_version]["status"] = "champion"
        self.data["champion"] = to_version
        self._event("rollback", to_version, at_batch, reason, previous=prev)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2))
