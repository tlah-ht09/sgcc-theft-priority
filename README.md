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

이후 스크립트는 번호 순서대로 실행한다. (작성하면서 추가)

## 파일

| 파일 | 내용 |
| --- | --- |
| `00_unzip.py` | 분할 압축을 풀어 원본 data.csv 만들기 |
| `CLAUDE.md` | Claude Code 작업 규칙 |
| `ai_log.md` | AI 사용 기록 (실행 전 예상 포함) |
| `scoreboard.csv` | 모델 순위표 |
| `figures/` | 보고서 그림 |
