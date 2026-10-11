# 설계 0002 · 현장 연동 계약 (DESIGN)

- 상태: 초안 v0.1 (2026-10-11)
- 구현: `stacklens/ops/adapter.py`(계약 경계), `stacklens/ops/api.py`(HTTP, 선택), `tests/test_ops_adapter.py`
- **실제 MES·수율 시스템(YMS)과 연동하지 않는다.** 이 문서와 모의 어댑터는 "현장 시스템에 끼울 수 있는
  모양"을 정의하고 검증한다. 필드 이름과 흐름은 가정이며, 실제 고객사 시스템의 명세가 아니다.

## 1. 어디에 끼우나

```
EDS 테스터 ─▶ 웨이퍼 테스트 맵 ─▶ MES/YMS ──(요청: lot 1개)──▶ StackLens 판정 API
                                           ◀─(응답: 웨이퍼별 조치·제외 다이)─┘
                                   │
                                   ▼
                       적층 전 선별 / 보류 큐 / 엔지니어 검토
```

- 단위는 lot 하나다. WM-811K에서 lot은 최대 25장이고, 같은 lot은 같은 제품·같은 공정 이력을 가진다.
- StackLens는 **판정만** 한다. 실제 다이를 빼거나 웨이퍼를 보류하는 것은 MES의 일이다.
  그래서 응답은 "명령"이 아니라 "근거가 붙은 권고"이고, 무엇으로 판정했는지(버전)를 항상 함께 준다.

## 2. 요청

`POST /v1/lots/{lot_id}/disposition`

| 필드 | 형식 | 필수 | 설명 |
|---|---|---|---|
| request_id | 문자열 | ○ | 호출자 추적용. 멱등성 키에는 쓰지 않는다 |
| lot_id | 문자열 | ○ | 경로의 lot_id와 같아야 한다 |
| product | 문자열 | ○ | 제품 코드. 모니터가 제품별로 기준을 잡는 데 쓴다 |
| test_step | 문자열 | | 테스트 공정 단계 (예: EDS) |
| wafers | 목록 | ○ | 1~25장 |
| wafers[].wafer_id | 문자열 | ○ | lot 안에서 유일 |
| wafers[].map_rows | 문자열 목록 | ○ | 행마다 같은 길이. 0 = 웨이퍼 밖, 1 = 양품, 2 = 불량 |
| wafers[].die_ids | 문자열 목록 | | 다이 ID(ECID). 다이 셀(값 1·2)을 **행 우선 순서**로 나열. 개수 = 다이 셀 수 |

`map_rows`를 사람이 읽을 수 있는 문자열로 둔 이유: 장애 분석 때 로그에서 맵을 바로 볼 수 있다.
운영 규모에서는 바이너리 인코딩(예: base64)으로 바꿀 수 있고, 그때는 계약 버전을 올린다.

## 3. 응답

| 필드 | 설명 |
|---|---|
| contract_version | 이 계약의 버전 (지금 0.1) |
| status | OK / REJECTED(형식 오류) |
| idempotency_key | 같은 lot·같은 맵·같은 모델·같은 규칙이면 같은 값 |
| model_version, rules_version, feature_version | 무엇으로 판정했나. 결정 로그와 같은 값 |
| wafers[].status | DECIDED / BLOCKED |
| wafers[].action | RELEASE / SCREEN_HIGH_RISK / HOLD_REVIEW / SCRAP_CANDIDATE (규칙: ADR-0003) |
| wafers[].facts | 불량률, 통과 다이 수, 고위험 다이 수·비중, 사용한 위험 임계값 |
| wafers[].exclude_dies | SCREEN_HIGH_RISK일 때만. 위험 높은 순 `{row, col, risk, ecid?}` |
| wafers[].block_reason | BLOCKED일 때 위반한 계약 (예: C1_map_value_domain) |
| errors | REJECTED일 때 `{code, field, message}` 목록 |
| replayed | 저장된 응답을 다시 돌려준 것이면 true |

- 이미 불량인 다이(값 2)는 제외 목록에 넣지 않는다. 제외 대상은 **테스트를 통과한 고위험 다이**뿐이다.
- 다이 ID를 주면 제외 목록에 ECID가 붙는다. README 한계의 "위험 매칭 조립은 다이마다 ID 추적이
  필요하다"를 계약으로 옮긴 것이다. ID가 없으면 좌표만 준다.

## 4. 오류와 차단을 나누는 기준

| 상황 | 처리 | 이유 |
|---|---|---|
| 필수 필드 없음, 행 길이 다름, 다이 ID 수 불일치, 웨이퍼 ID 중복, 26장 이상 | 요청 전체 REJECTED (HTTP 422), 판정 없음 | 호출자가 고쳐서 다시 보내야 하는 형식 문제 |
| 맵에 0·1·2가 아닌 값, 다이 없음 | 그 웨이퍼만 BLOCKED, 나머지는 판정 | 데이터 품질 문제. 한 장 때문에 lot 전체를 멈추지 않는다. 결정 로그에 남고 모니터가 차단률을 본다 |
| 모델을 불러오지 못함 | `/health/ready` 503, 판정 요청 503 | 프로세스는 살아 있지만(`/health/live` 200) 판정할 수 없다 — 둘을 나눠야 재시작과 트래픽 차단을 따로 판단한다 |

## 5. 멱등성

MES가 타임아웃 뒤 같은 요청을 다시 보내도 판정이 두 번 나가면 안 된다.

- 키 = sha256(lot_id, product, 웨이퍼별 맵 해시, model_version, rules_version, contract_version)
- 같은 키면 저장된 응답을 그대로 돌려준다(`replayed: true`, request_id만 새 값).
- 모델이 승격·롤백되면 키가 바뀐다. 같은 lot이라도 다른 모델의 판정은 다른 판정이다.
- 모의 어댑터는 메모리에 저장한다. 운영이라면 결정 로그와 같은 저장소에 둔다.

## 6. 버전과 감사

- 응답의 세 버전은 결정 로그(`data/ops/decisions/`)에 그대로 남는다.
- 레지스트리 history에서 "그 시점의 champion"을 찾으면, 롤백 후에도 같은 판정을 재현할 수 있다
  (O3 롤백 재현 검증: 재생 첫 배치의 결정 지문이 v0 원본과 일치).

## 7. 하지 않은 것

- 실제 MES·YMS 메시지 규격(SECS/GEM, 사내 API 등)과의 매핑
- 인증·권한, 전송 암호화, 요청 크기 제한, 처리량·지연 목표 (측정한 적 없음)
- 제품 코드별 다른 모델·임계값 선택 (지금은 champion 하나)
