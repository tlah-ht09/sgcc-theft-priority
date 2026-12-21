# 전력 위약 점검 우선순위 — 점검반을 어디에 먼저 보낼까

인공지능 모델링 2학기 프로젝트(분류).

- 질문: 300곳만 점검할 수 있다면, 어떤 고객부터 방문해야 전기 도둑 손실을 가장 많이 회수할 수 있을까?
- 결정자: 지사 점검 담당자
- 예산 K: 300곳 방문
- 1순위 지표: 손실 회수율@300 (상위 300곳이 잡은 도둑 사용량 ÷ 전체 도둑 사용량)

## 데이터

SGCC(중국 국가전력망) 고객별 일별 전력 사용량, 42,372명 × 1,034일, 도둑 비율 8.5%.

1. https://github.com/henryRDlab/ElectricityTheftDetection 에서 `data.zip`, `data.z01`, `data.z02` 를 받아 `data/zip/` 에 둔다.
2. `python 00_unzip.py` 를 실행한다 → `data/raw/data.csv` (175,194,613바이트, CRC32 `02e8226b`)가 만들어진다.
   - 일반 `unzip`·`zipfile` 은 분할 압축에서 'overlapped entries' 오류가 나서, 세 조각을 이어 붙여 직접 푼다.
   - 조각이 다른 폴더에 있으면 `python 00_unzip.py <폴더 경로>`.
3. 원본·압축 조각·분할 결과(csv)는 용량 때문에 Git 에 올리지 않는다.

## 실행 방법

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

이후 스크립트는 번호 순서대로 실행한다.

```bash
python 00_unzip.py         # 분할 압축 → data/raw/data.csv
python 01_look.py          # 크기·정답 비율·결측·극단값 확인
python 02_split.py         # 60/20/20 분할 → data/train.csv, valid.csv, test.csv (약 40초)
python 03_explore.py       # 탐색 그래프 2개 → figures/
python 04_check_prep.py    # 특성 11개 점검 (기준값 Train 만, 누수 확인)
python 05_baseline.py      # 기준선 2개(아무것도 안 함, 사람 규칙) → scoreboard.csv
python 06_models.py        # 모델 4개 × 순위 기준 2개 → scoreboard.csv
python 07_plot_scoreboard.py  # 순위표 막대그래프 → figures/03_scoreboard.png
python 08_overfit.py       # 과적합 실험: 랜덤 포레스트 깊이별 Train·Valid → figures/04_overfit_rf_depth.png
python 09_explain.py       # SHAP 특성 중요도 (최종 모델 + 랜덤 포레스트 깊이 6) → figures/05_shap_importance.png
python 10_confusion.py     # 300곳 방문 혼동행렬 (최종 후보 2개) → figures/06_confusion.png
python 11_depth_check.py   # 깊이 5·6 으로 제한한 LightGBM·랜덤 포레스트 비교 → depth_check.csv
python 12_cv.py            # Train 5겹 교차 검증 (최종 후보 4개) → cv_results.csv (약 40초)
python 13_final_test.py    # 최종 판정: LightGBM 깊이 5, Test 한 번 → test_result.csv, figures/07_test_confusion.png, model.pkl
python 14_errors.py        # 틀린 사례 (Valid): 놓친 큰 도둑, 먼저 방문한 정상 고객
python 15_redraw_figures.py  # 그림 04~07 을 결과 파일·기록된 숫자로만 다시 그림 (학습·Test 읽기 없음)
```

`02_split.py` 결과는 Train 25,422명(도둑 2,169) / Valid 8,475명(723) / Test 8,475명(723) 이어야 한다.

## 파일

| 파일 | 내용 |
| --- | --- |
| `00_unzip.py` | 분할 압축을 풀어 원본 data.csv 만들기 |
| `CLAUDE.md` | Claude Code 작업 규칙 |
| `ai_log.md` | AI 사용 기록 (실행 전 예상 포함) |
| `prep.py` | 원본 불러오기(날짜 재정렬), train/valid 불러오기, 특성 11개 `add_features`, 결측 채우기·표준화 Pipeline `make_pipe` |
| `data_card.md` | 데이터 카드 |
| `scoreboard.csv` | 모델 순위표 |
| `figures/` | 보고서 그림 |
