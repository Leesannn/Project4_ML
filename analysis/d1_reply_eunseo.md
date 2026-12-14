**[설호현] 은서 님 요청 두 가지 답변**

**1. L3 중간 모델 위치**
- MLflow 모델 이름: `bosch-l3-mid-risk` (팀 운영 모델 `bosch-l3-risk`와 따로)
- 불러오기: `models:/bosch-l3-mid-risk@champion` (운영 모델과 같은 방식, 표시만 따로)
- 지점 → 모델
  - `prior_line_end`, `l3_entry` → `bosch-l3-risk`
  - `l3_mid` → `bosch-l3-mid-risk`
- 입력 열 목록을 모델과 같이 저장해서, 서빙이 같은 순서로 입력을 만들 수 있게 할게요
- 일정: 화에 임시 버전 등록(리플레이 개발용) → 수에 운영 모델이 정해지면 같은 설정으로 다시 학습해서 `champion`
- 이름은 오늘 회의에서 JY 님·형준 님 확인 받을게요

**2. 시험용 부품**
데이터는 주고받지 않는 규칙이라, 각자 원본 CSV로 뽑는 스크립트로 드려요.
```
python -m bosch_analysis.sample_requests --data-dir <train_date.csv가 있는 폴더>
```
- 부품 9개 × 지점 3개 = 요청 27개 + **거절돼야 하는 요청 1개** (cutoff와 같은 시각 기록이 섞임)
- 부품 번호는 `analysis/sample_parts.json`에 고정 → 누가 돌려도 같은 요청이 나와요
- 검증 2회차 부품만 골랐어요 (최종 평가 구간 아님)
- 부품 종류: 주 경로 양품·불량, S32 양품·불량, 보조 경로, L1→L2→L3 불량, L0→L2→L3 불량, L3에서 바로 시작, L3 중간에 도착 못함
- 결과는 `data/analysis/sample_requests/`에 생겨요
  - `<부품 종류>__<지점>.json`: `/predict` 요청 그대로 (`part_id`, `checkpoint`, `cutoff`, `records`: 원본 열 이름 → 값)
  - `expected.json`: 지점 시각·경보 시각·남은 시간·남은 스테이션·도착 여부의 기대값 → 리플레이 기록과 맞춰 보시면 돼요
- 데이터라서 git에는 올리지 말아 주세요 (`data/`는 이미 제외돼 있어요)

**3. 정정 하나**
L3 직전 라인 끝의 `cutoff`는 "L3 진입과 같음"이 아니라 **L0~L2 마지막 기록 시각 + 0.01**이에요. 그 순간에는 L3 진입 시각을 아직 모르니까요. 예측에 들어가는 기록은 L3 진입과 똑같고, 시험 부품 전부에서 확인했어요. `d1_handoff.md`도 고쳐 뒀어요.
