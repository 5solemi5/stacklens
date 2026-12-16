# 따라 하기 가이드 · StackLens 운영 계층 (O1~O5)

이 문서만 보고 처음부터 끝까지 다시 실행할 수 있게 썼다. 명령은 **그대로 복사해서 붙여 넣으면 된다.**
각 단계마다 "이렇게 나오면 정상"인 예시 출력과 "확인할 것"을 적었다.

- 작성: 2026-10-11 · 기준 커밋: d18d4c1 위에 운영 계층 추가(아직 커밋 전)
- 걸리는 시간: 원본 데이터가 이미 있으면 **약 20분**, 없으면 다운로드·파이프라인 포함 **약 1시간**
- 설계 배경: `docs/design/0001-ops-loop.md`, `docs/design/0002-mes-contract.md`, `docs/adr/0006-file-registry-and-gate.md`

---

## 0. 한눈에 보기

v1은 "위험한 다이를 얼마나 잘 가려내나"를 답했다. 운영 계층은 이 질문에 답한다.

> 이 모델을 라인에서 **내일부터 매일** 돌린다면, 무엇이 더 있어야 하나?

| 단계 | 하는 일 | 스크립트 / 코드 | 결과 파일 |
|---|---|---|---|
| O1 | lot 번호를 도착 순서로 가정하고, 시간 순서로 보면 성능이 유지되는지 잰다 (E1) | `scripts/run_ops_e1.py` | `artifacts/results/ops_e1.json` |
| O2 | 앞 구간으로 학습한 모델(v0)이 늦은 구간 lot을 배치로 받아 판정하고, 결정 로그를 남기고, 모니터가 감시한다 | `scripts/run_ops_replay.py` | `artifacts/results/ops_replay.json`, `artifacts/ops/models/v0.*`, `data/ops/decisions/` |
| O3 | 성능 경보가 뜨면 후보 모델을 학습하고, 그림자 채점 → 게이트 5조건 → 승격/기각, 마지막에 롤백 재현 | `scripts/run_ops_retrain.py` | `artifacts/results/ops_retrain.json`, `artifacts/ops/registry.json` |
| O4 | 현장(MES) 연동 계약, 모의 어댑터, HTTP API, 대시보드 "운영" 탭 | `stacklens/ops/adapter.py`, `stacklens/ops/api.py`, `app/streamlit_app.py` | — |

| O5 | README "6. 운영" 섹션 자동 생성, "만들면서 찾은 문제" 12건, `make ops`, 운영 탭 스크린샷 | `scripts/build_readme.py`, `Makefile` | `README.md`, `docs/img/tab7_ops.png` |

**반드시 이 순서로 실행한다.** O2가 v0 모델을 만들고, O3는 그 v0와 O2 결과 파일을 읽는다.

한 번에 돌리려면 `make ops` (E1 → O2 → O3 → README 생성, 약 11분). 단계별로 이해하며 따라 하려면 아래 3~5장을 하나씩.

표시 라벨 (README와 같은 규칙 + 두 개 추가)

| 라벨 | 뜻 |
|---|---|
| REAL | 실제 웨이퍼맵에서 측정 |
| SIM | 가정 파라미터 위의 계산 (비용·잠재불량 비율) |
| ORDER-ASSUMED | lot 번호 = 도착 순서라는 **가정** 위의 결과 (데이터 자체는 실제) |
| DESIGN | 설계·모의 구현. 실제 시스템과 연동하지 않음 |

---

## 1. 준비 (처음 한 번)

### 1-1. 폴더로 이동

```bash
cd ~/project/Sk하이닉스AI해커톤/stacklens
```

### 1-2. 가상환경과 패키지

이미 `.venv`가 있으면 두 번째 줄만 실행한다.

```bash
python3 -m venv .venv          # 없을 때만
.venv/bin/python -m pip install -e ".[dev,advisor,app,api]"
```

확인:

```bash
.venv/bin/python -c "import lightgbm, duckdb, fastapi, streamlit; print('ok')"
```

`ok`가 나오면 된다.

### 1-3. 원본 데이터가 있는지 확인

```bash
ls data/silver/wafers | head -3
```

- `part-0000.parquet` 같은 파일이 보이면 **2장으로 건너뛴다.**
- `No such file or directory`가 나오면 v1 파이프라인부터 돌린다(약 40분, 디스크 약 4GB).

```bash
make data        # LSWMD.pkl 2.1GB 다운로드
make pipeline    # raw → bronze → silver (품질 계약 8종)
make pattern     # 패턴 분류기 (v1 결과 파일 갱신)
make risk        # v1 위험 모델 — data/gold/test_die_scores.npz 생성
make stack       # 적층 실험
make summary     # artifacts/results/summary.json (운영 단계가 선별 비율 q를 여기서 읽는다)
```

> 운영 단계가 v1에서 쓰는 것은 `data/silver/`와 `artifacts/results/summary.json`의 선별 비율(약 1.42%)뿐이다.

---

## 2. 먼저 테스트 (1분)

```bash
.venv/bin/ruff check . && .venv/bin/python -m pytest -q
```

정상:

```
All checks passed!
..........................................................               [100%]
58 passed
```

이 테스트들이 운영 계층의 "일부러 깨뜨리는 테스트"다. 원본 데이터 없이 합성 웨이퍼로 돈다.

| 테스트 파일 | 확인하는 것 |
|---|---|
| `tests/test_ops_stream.py` | lot 번호 순서, 구간이 lot을 쪼개지 않음, 시간 누수 차단, 지표가 v1과 같은 값 |
| `tests/test_ops_monitor.py` | **T1** Edge-Ring 급증 → 경보 / 같은 분포 → 경보 없음, **T5** 맵 값 3 → 모델에 닿기 전에 차단, **T6** 점수 상수화·특징 상수화·NaN → 조용한 실패 경보, 결정 로그 덮어쓰기 금지, 제품 구성만 바뀌면 성능 경보 안 울림 |
| `tests/test_ops_gate.py` | **T2** 라벨 섞인 후보 → 기각, **T3** 누수 후보 → 겉보기 성능이 좋아도 기각, **T4** 승격 후 롤백 → 과거 판정 지문 동일, 한 제품만 나빠져도 기각, 판정 변화 많으면 사람 승인 |
| `tests/test_ops_adapter.py` | 계약 형식 오류는 필드별로 거절, 이상한 맵 값은 그 웨이퍼만 차단, 재시도는 같은 응답(멱등성), HTTP live/ready/disposition |

하나라도 실패하면 9장(문제 해결)을 본다.

---

## 3. O1 · 시간 순서로 보면? (E1, 약 4~5분)

```bash
.venv/bin/python scripts/run_ops_e1.py
```

LightGBM의 `LGBMDeprecationWarning` 경고는 무시해도 된다(v1에서도 나온다).

정상 출력 예시:

```
구간 경계(lot 번호): [10451, 19633, 30139, 40718]
  train_early 웨이퍼 8,000 · 다이 6,000,346 · 불량률 6.300%
  train_all   웨이퍼 8,000 · 다이 4,388,075 · 불량률 6.845%
  eval_early  웨이퍼 3,000 · 다이 7,480,379 · 불량률 5.460%
  eval_late   웨이퍼 3,000 · 다이 2,547,520 · 불량률 9.829%
  [eval_early] B1_gdbn_n8  웨이퍼내AUC 0.5749
  [eval_early] M_early     웨이퍼내AUC 0.6545
  [eval_early] M_all       웨이퍼내AUC 0.6533
  [eval_late] B1_gdbn_n8  웨이퍼내AUC 0.5407
  [eval_late] M_early     웨이퍼내AUC 0.5784
  [eval_late] M_all       웨이퍼내AUC 0.5868
완료 268s → artifacts/results/ops_e1.json
```

표본은 고정 시드라 **숫자가 그대로 같아야 한다.** 다르면 silver를 다시 만들었는지 확인한다.

### 읽는 법

| 웨이퍼 내 AUC | 앞 구간 | 늦은 구간 | 변화 |
|---|---|---|---|
| GDBN 규칙 (학습 없음) | 0.575 | 0.541 | −0.034 → 데이터가 어려워진 몫 |
| 앞 구간만 학습 | 0.654 | 0.578 | −0.076 |
| 전 구간 학습 (v1 방식) | 0.653 | 0.587 | 미래를 본 덕은 +0.008뿐 |

1. v1의 lot 해시 분할 수치(0.628)는 크게 부풀려지지 않았다(+0.008).
2. 그러나 시간이 지나면 떨어진다(−0.076). GDBN도 떨어진 만큼(−0.034)은 데이터 탓, 나머지 약 −0.042는 모델이 못 따라간 몫.
3. 원인은 **제품 구성 비중 변화**. 1,000다이 미만 작은 웨이퍼 비중이 구간별 0.57 / 0.16 / 0.33 / 0.82 / 0.65.

### 확인할 것

```bash
.venv/bin/python -c "import json;print(json.load(open('artifacts/results/ops_e1.json'))['leak_check_max_abs_pred_delta'])"
```

두 값 모두 `0.0`이어야 한다(가린 다이 값을 뒤집어도 예측이 안 바뀜 = 누수 없음).

---

## 4. O2 · 배치 재생, 결정 로그, 모니터 (약 2분)

```bash
.venv/bin/python scripts/run_ops_replay.py
```

정상 출력 예시:

```
v0 학습: 웨이퍼 8,000 · 다이 6,000,346
기준: 웨이퍼내AUC 0.6548 · 판정 [0.132 0.828 0.015 0.025]
  배치  0 lot 30140-31557 웨이퍼 150 AUC 0.518 작은맵비중 0.75 경보 product_mix_psi,fail_rate_psi,edge_fail_psi,within_auc_drop,raw_auc_gap
  배치  1 lot 31562-32709 웨이퍼 150 AUC 0.587 작은맵비중 1.00 경보 ...,hold_scrap_ratio,raw_auc_gap
  ...
  배치 13 lot 46462-47541 웨이퍼 150 AUC 0.637 작은맵비중 0.74 경보 product_mix_psi,fail_rate_psi,edge_fail_psi
완료 126s → artifacts/results/ops_replay.json
```

- `판정 [0.132 0.828 0.015 0.025]` = 기준 시기 웨이퍼의 조치 비중 (전량 투입 / 고위험 다이 제외 / 보류 / 투입 부적합 후보)
- 배치 1은 AUC가 0.587로 기준보다 낮지만 `within_auc_drop`이 **없다.** 작은 맵만 있는 배치라, 같은 제품 기준으로 보면 정상이기 때문이다(제품 구성 보정). `raw_auc_gap`(info)으로만 남는다.

### 4-1. 만들어진 것

```bash
ls artifacts/ops/models/           # v0.txt (모델), v0.json (학습 범위·임계값·데이터 해시)
cat artifacts/ops/models/v0.json
ls data/ops/decisions/             # run=replay-v0-L250-W150/batch=0000.parquet ...
```

`v0.json`에서 볼 것: `train_lot_no_range`의 끝(약 29,953)이 재생 첫 lot(30,140)보다 앞선다 = 시간 누수 없음.

### 4-2. 결정 로그 들여다보기

```bash
.venv/bin/python - <<'EOF'
import duckdb
q = "select batch_id, action, count(*) n from read_parquet('data/ops/decisions/run=replay-v0-L250-W150/*.parquet') group by 1,2 order by 1,2"
print(duckdb.sql(q).df().head(20))
print(duckdb.sql("select wafer_id, lot_name, model_version, rules_version, action, n_high_risk, inputs_hash from read_parquet('data/ops/decisions/run=replay-v0-L250-W150/batch=0000.parquet') limit 5").df())
EOF
```

"누가(어떤 모델·규칙 버전으로), 이 웨이퍼를 어떻게 처분했나"를 한 줄로 답할 수 있으면 된다.

### 4-3. 결과 요약 보기

```bash
.venv/bin/python - <<'EOF'
import json, numpy as np
r = json.load(open("artifacts/results/ops_replay.json"))
s = r["summary"]
print("경보가 울린 배치:", s["batches_with_alert"], "/", s["n_batches"])
print("경보별 배치 수:", s["alert_counts"])
print("전체 AUC 하락:", round(s["within_auc_drop_overall"], 4))
print("기준 제품별 AUC:", {k: round(v["within_wafer_auc"], 3) for k, v in s["within_auc_by_size_ref"].items()})
print("늦은 제품별 AUC:", {k: round(v["within_wafer_auc"], 3) for k, v in s["within_auc_by_size_late"].items()})
print("늦은 구간 16단 비용 절감 평균:", round(float(np.nanmean([b["value_realproxy"]["policy_gain"] for b in r["batches"]])), 4))
EOF
```

정상 값: 전체 하락 약 0.072, 비용 절감 평균 약 0.026(2.6%).

### 읽는 법 — O2에서 배운 것

1. **하락의 절반 이상은 제품 구성 탓, 나머지는 같은 제품 안에서의 실제 열화.**
   기준 시기의 제품별 AUC를 늦은 구간의 제품 구성으로 가중하면 약 0.614 → 0.655에서 0.614까지(−0.041)는 구성 효과,
   0.614에서 0.582까지(−0.031)는 같은 제품 안에서 나빠진 몫이다. 1,000~1,999다이 제품에서 0.658 → 0.606으로 가장 크게 떨어졌다.
2. **처음 만든 입력 경보는 14/14 배치에서 울렸다** — 연속 lot은 같은 제품이라 배치마다 제품이 한쪽으로 쏠린다.
   그래서 모니터를 고쳤다: 제품 구성 변화는 info, 불량률·가장자리 불량은 **같은 제품 크기끼리** 비교, 성능은 **제품 구성 보정 기대값**과 비교.
3. **돈으로 보면**: 같은 v0 모델의 16단 비용 절감(매칭 조립 + 선별, REAL-proxy)이 앞 구간 7.3% → 늦은 구간 2.6%.

---

## 5. O3 · 통제된 재학습, 게이트, 롤백 (약 4분)

```bash
.venv/bin/python scripts/run_ops_retrain.py
```

정상 출력 예시 (게이트 줄이 핵심):

```
  배치  0 챔피언 v0 AUC 0.518 경보 input_fail_rate_psi,input_edge_fail_psi,perf_within_auc_drop → 후보 v1 학습
    게이트 v1: NEEDS_HUMAN ['G4_decision_flips']
  배치  2 ... → 후보 v2 학습
    게이트 v2: REJECT ['G5_cost']
    게이트 v3: REJECT ['G1_future_gain', 'G2_no_regression', 'G5_cost']
  ...
"final_champion_before_rollback": "v0",
"rollback_reproduction": {"identical": true, ...}
E2 평균 웨이퍼내AUC: 고정 v0 0.5783 vs 통제된 재학습 0.5783
```

### 5-1. 레지스트리 보기

```bash
.venv/bin/python - <<'EOF'
import json
r = json.load(open("artifacts/ops/registry.json"))
print("champion:", r["champion"])
for v, m in r["versions"].items():
    print(v, m["status"], m.get("trigger", ""), (m.get("gate") or {}).get("decision", ""))
print()
for e in r["history"]:
    print(e["event"], e["version"], "배치", e["at_batch"], "-", e["reason"])
EOF
```

정상: 후보 8개(v1~v8) 모두 `rejected`, 마지막 사건은 `rollback v0`.

### 5-2. 게이트가 왜 막았는지 숫자로 보기

```bash
.venv/bin/python - <<'EOF'
import json
r = json.load(open("artifacts/results/ops_retrain.json"))
for b in r["batches"]:
    g = b["gate"]
    if g:
        bad = [(c["name"], round(c["value"], 4), c["threshold"]) for c in g["checks"] if not c["passed"]]
        print("배치", b["batch_id"], g["challenger"], g["decision"], bad)
print("E3:", r["e3"])
EOF
```

### 읽는 법 — O3에서 배운 것

| 사실 | 의미 |
|---|---|
| 후보 8개 중 승격 0 | 최근 4배치(+앞 시기 2,000장)로 다시 학습한 후보는 **다음 배치가 다른 제품이면 오히려 나빴다.** 게이트가 없었다면 나쁜 모델로 바뀌었다 |
| v1: 성능 조건 통과, 판정 24% 변경 → 사람 승인 | 임계값을 새로 잡으면서 투입/제외 판정이 크게 흔들렸다. 현장 혼란이 큰 교체는 자동으로 하지 않는다 |
| 입력 경보 정밀도 50%, 재현율 100% | 입력 분포 변화만으로는 성능 하락을 못 가린다 → 재학습 트리거는 성능 경보만 쓴다 |
| 롤백 재현 identical = true | v0로 롤백 후 첫 배치를 다시 채점한 결정 지문이 O2의 원래 v0 지문과 같다 |
| E2: 고정 = 통제된 재학습 (0.5783) | 통제는 됐지만 개선은 못 했다. 다음 후보 전략(제품별 모델)이 과제 |

---

## 6. O4 · 현장 연동 (모의 어댑터 · API)

### 6-1. 샘플 요청 만들기

```bash
.venv/bin/python scripts/make_sample_request.py
```

정상: `artifacts/ops/sample_request.json ← lot lot45760, 웨이퍼 25장, 제품 44x41`
(다른 lot을 쓰려면 `scripts/make_sample_request.py lot46000`)

### 6-2. 파이썬으로 바로 호출

```bash
.venv/bin/python - <<'EOF'
import json
from stacklens.ops.adapter import Adapter
from stacklens.ops.api import load_champion
from stacklens import paths

bundle = load_champion(paths.ARTIFACTS / "ops" / "registry.json", paths.ARTIFACTS / "ops" / "models")
a = Adapter(bundle)
req = json.load(open("artifacts/ops/sample_request.json"))
resp = a.handle(req)
print(resp["status"], resp["model_version"], resp["rules_version"], resp["idempotency_key"])
for w in resp["wafers"][:5]:
    print(w["wafer_id"], w["status"], w.get("action_ko"), w.get("facts", {}).get("n_high_risk"), w.get("exclude_dies", [])[:2])

again = a.handle({**req, "request_id": "retry-1"})
print("재시도 같은 응답?", again["replayed"], again["wafers"] == resp["wafers"])
EOF
```

### 6-3. HTTP 서버로 띄우기 (터미널 2개)

**터미널 1** — 서버:

```bash
cd ~/project/Sk하이닉스AI해커톤/stacklens
STACKLENS_REGISTRY=artifacts/ops/registry.json .venv/bin/uvicorn --factory stacklens.ops.api:create_app --port 8000
```

**터미널 2** — 호출:

```bash
cd ~/project/Sk하이닉스AI해커톤/stacklens
curl -s localhost:8000/health/live
curl -s localhost:8000/health/ready
LOT=$(.venv/bin/python -c "import json;print(json.load(open('artifacts/ops/sample_request.json'))['lot_id'])")
curl -s -X POST localhost:8000/v1/lots/$LOT/disposition \
  -H 'Content-Type: application/json' -d @artifacts/ops/sample_request.json | .venv/bin/python -m json.tool | head -40
```

정상: live → `{"status":"live"}`, ready → `{"status":"ready","model_version":"v0"}`, 판정 → `"status": "OK"`와 웨이퍼별 `action`.

형식 오류도 직접 보내 본다:

```bash
curl -s -X POST localhost:8000/v1/lots/$LOT/disposition -H 'Content-Type: application/json' \
  -d '{"request_id":"bad","lot_id":"'$LOT'","wafers":[]}' -w '\nHTTP %{http_code}\n'
```

정상: `HTTP 422`, `errors`에 `MISSING_FIELD product`, `EMPTY_LOT wafers`.

서버 끄기: 터미널 1에서 `Ctrl+C`.

### 6-4. 대시보드 "운영" 탭

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

브라우저에서 `⑦ 운영` 탭 → KPI 4개(E1 하락, 게이트 결과, 늦은 구간 비용 절감, 롤백 재현), E1 표, 배치별 AUC·작은 맵 비중 차트, 게이트 판정 표.

---

## 7. 직접 바꿔 보기 (이해를 굳히는 실험)

면접에서 "그 값을 바꾸면?"에 답할 수 있게 직접 해 본다. 끝나면 **원래 값으로 되돌리고 O2 → O3를 다시 돌린다.**

| 실험 | 바꿀 곳 | 예상 |
|---|---|---|
| 판정 변화 허용을 넓히면 v1이 승격될까 | `stacklens/ops/gate.py`의 `kappa: float = 0.10` → `0.30` | 배치 1에서 v1 PROMOTE, 이후 챔피언 v1. E2 평균이 바뀐다 |
| 재학습 창을 늘리면 | `scripts/run_ops_retrain.py`의 `WINDOW = 4` → `8` | 후보가 덜 쏠려 G1 실패가 줄어드는지 확인 |
| 경보 민감도 | `stacklens/ops/monitor.py`의 `psi: float = 0.2` → `0.5` | 입력 경보 수가 줄고 E3 정밀도가 바뀐다 |
| 누수 후보를 실제로 만들어 보기 | `pytest -q tests/test_ops_gate.py -k t3 -s` | 겉보기 AUC가 높아도 G3에서만 기각되는 것을 확인 |

O3를 다시 돌리면 레지스트리와 v1~ 모델 파일은 처음부터 다시 만들어진다(v0는 유지).

---

## 8. 면접에서 쓸 문장 (지원 이후 한 일)

- "포트폴리오의 0.628은 lot 해시 분할 기준이었습니다. lot 순서로 시간을 가정해 다시 재 보니 늦은 구간에서 0.654 → 0.578로 떨어졌고, 그중 절반 이상은 제품 구성 변화였습니다. 그래서 모니터를 제품별 기준으로 바꿨습니다."
- "재학습은 쉬웠습니다. 가린 다이 예측이라 정답이 바로 있으니까요. 어려운 건 언제 바꾸지 않을지였고, 게이트 다섯 조건을 두자 후보 8개가 전부 막혔습니다. 최근 데이터로 학습한 모델이 다음 제품에서 더 나빴기 때문입니다."
- "롤백하면 과거 판정이 같은 지문으로 재현됩니다. 결정 로그에 모델·규칙·특징 버전과 입력 해시를 남겼기 때문입니다."
- "16단 비용 이득의 대부분은 위험 매칭 조립에서 나옵니다. 그래서 현장 연동 계약에 다이 ID(ECID) 필드를 넣었습니다. 추적이 안 되면 그 이득을 못 씁니다."

한계도 먼저 말한다: lot 번호 = 도착 순서는 가정, WM-811K는 DRAM이 아님, MES 연동은 설계와 모의 어댑터까지, 게이트 임계값은 가정값.

---

## 9. 문제 해결

| 증상 | 원인 | 해결 |
|---|---|---|
| `No files found that match the pattern "data/silver/wafers/part-*.parquet"` | 원본 데이터 없음 | 1-3의 `make data` → `make pipeline` |
| `FileNotFoundError: summary.json` | v1 결과 없음 | `make stack && make summary` |
| O3에서 `FileNotFoundError: v0.txt` 또는 `ops_replay.json` | O2를 안 돌림 | 4장 O2부터 |
| `FileExistsError: 결정 로그는 덮어쓰지 않는다` | 같은 run 폴더에 다시 쓰려 함 | 스크립트가 시작할 때 자기 run 폴더를 지운다. 직접 만든 run이면 `rm -rf data/ops/decisions/run=<이름>` |
| `ModuleNotFoundError: fastapi` | api 선택 의존성 없음 | `.venv/bin/python -m pip install -e ".[api]"` |
| `/health/ready`가 503 | 레지스트리·모델 파일 없음 | O2·O3 실행 후 `STACKLENS_REGISTRY` 경로 확인 |
| `address already in use` | 8000 포트 사용 중 | `--port 8001`로 바꾸고 curl 주소도 8001 |
| 숫자가 가이드와 다름 | silver를 다시 만들었거나 코드가 바뀜 | `git diff`로 바뀐 곳 확인. 표본 시드는 고정이라 같은 데이터면 같은 숫자 |
| `LGBMDeprecationWarning` | LightGBM 경고 | 무시 (v1과 같음) |

---

## 10. 저장소에 남기기 (커밋)

원본·중간 데이터(`data/`)와 `.env`는 커밋하지 않는다(.gitignore에 있음).

```bash
git status --short
git add stacklens/ops stacklens/risk/metrics.py scripts/run_ops_*.py scripts/make_sample_request.py \
        tests/test_ops_*.py docs/design docs/adr/0006-file-registry-and-gate.md docs/guide \
        artifacts/results/ops_*.json artifacts/ops/models artifacts/ops/registry.json \
        app/streamlit_app.py pyproject.toml .github/workflows/ci.yml Makefile \
        README.md scripts/build_readme.py docs/img/tab7_ops.png
git commit -m "[Feat] 운영 계층 O1–O5: 시간 순 검증, 배치 재생·결정 로그·모니터, 게이트·레지스트리·롤백, 현장 연동 계약"
```

`artifacts/ops/sample_request.json`은 약 0.8MB라 커밋하지 않아도 된다(6-1로 언제든 다시 만든다).

### README 갱신 (O5)

운영 결과 파일이 바뀌면 README도 다시 만든다. README의 숫자는 손으로 고치지 않는다.

```bash
.venv/bin/python scripts/build_readme.py          # 생성
.venv/bin/python scripts/build_readme.py --check  # CI와 같은 검사: "README 최신"이 나와야 한다
```

---

## 부록 · 파일 지도

| 경로 | 역할 |
|---|---|
| `stacklens/ops/stream.py` | lot 번호 파싱, 구간 경계, 배치 만들기, 시간 누수 검사 |
| `stacklens/ops/data.py` | silver에서 결정적 표본·재생 배치 뽑기 (DuckDB) |
| `stacklens/ops/train.py` | 공간 특징 운영 모델 학습 (v1 B3와 같은 설정) |
| `stacklens/ops/score.py` | 계약 검사 → 점수 → 규칙 판정, `ModelBundle`, `rules_version` |
| `stacklens/ops/decision_log.py` | 결정 로그(추가만), 결정 지문 |
| `stacklens/ops/monitor.py` | 프로파일, 제품별 드리프트, 제품 구성 보정 성능 경보, 조용한 실패 |
| `stacklens/ops/value.py` | REAL-proxy 16단 비용: 정책 이득, 선별 추가 이득 |
| `stacklens/ops/gate.py` | 게이트 G1~G5, 누수 검사, 판정 변화율 |
| `stacklens/ops/registry.py` | 파일 레지스트리: 등록·승격·기각·롤백·사건 기록 |
| `stacklens/ops/adapter.py` | 현장 연동 모의 어댑터 (계약 0002, 멱등성) |
| `stacklens/ops/api.py` | FastAPI: disposition, live, ready |
| `stacklens/risk/metrics.py` | 웨이퍼 내 AUC, 상위 5% 포착률 (v1과 같은 정의) |
