import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- 상수
RAW = 'data/raw/data.csv'
SRC = 'data'
ID, Y = 'CONS_NO', 'FLAG'
NUM = ['mean', 'median', 'max', 'std', 'cv', 'zero_rate',
       'late_early', 'weekend_ratio', 'miss_rate', 'lead_miss', 'mid_miss']
LOG = ['mean', 'median', 'max', 'std']             # 꼬리가 긴 특성 → log1p 로 눌러 줌


# ---------------------------------------------------------------- 데이터 불러오기
def load_raw():
    """원본을 읽고 날짜 열을 날짜순으로 다시 정렬"""
    d = pd.read_csv(RAW)
    days = d.drop(columns=[ID, Y])
    days.columns = pd.to_datetime(days.columns, format='%Y/%m/%d')   # '2014/1/10' → 날짜
    days = days.sort_index(axis=1)                                     # 날짜순으로 정렬
    days.columns = days.columns.strftime('%Y-%m-%d')                   # 열 이름은 2014-01-01 꼴로
    return pd.concat([d[[ID, Y]], days], axis=1)


def load(name):
    """train / valid 를 읽어 (일별 사용량 표, 정답). test 는 여기서 못 읽음"""
    assert name in ('train', 'valid'), 'test.csv 는 최종 판정 스크립트에서만 읽는다'
    d = pd.read_csv(f'{SRC}/{name}.csv', index_col=ID)
    return d.drop(columns=Y), d[Y]


# ---------------------------------------------------------------- 특성 만들기
def add_features(days):
    """고객 한 명의 사용량만 보고 계산 → Train 기준값이 필요 없는 특성 11개"""
    f = pd.DataFrame(index=days.index)
    year = days.columns.str[:4]
    weekend = pd.to_datetime(days.columns).dayofweek >= 5
    miss = days.isna()

    # ① 규모
    f['mean'] = days.mean(axis=1)
    f['median'] = days.median(axis=1)
    f['max'] = days.max(axis=1)
    # ② 변동
    f['std'] = days.std(axis=1)
    f['cv'] = f['std'] / f['mean']                                       # 평균에 비해 얼마나 흔들리나
    f['zero_rate'] = (days == 0).sum(axis=1) / days.notna().sum(axis=1)  # 0 을 찍은 날 비율
    # ③ 변화 — 2016년 평균 ÷ 2014년 평균
    f['late_early'] = days.loc[:, year == '2016'].mean(axis=1) / days.loc[:, year == '2014'].mean(axis=1)
    # ④ 주기성 — 주말 평균 ÷ 평일 평균
    f['weekend_ratio'] = days.loc[:, weekend].mean(axis=1) / days.loc[:, ~weekend].mean(axis=1)
    # ⑤ 결측 — 결측 자체가 신호일 수 있어서 채우기 전에 특성으로 남김
    lead = miss.astype(int).cummin(axis=1).sum(axis=1)                 # 첫 값이 나오기 전 결측 일수
    f['miss_rate'] = miss.mean(axis=1)
    f['lead_miss'] = lead / days.shape[1]
    f['mid_miss'] = (miss.sum(axis=1) - lead) / (days.shape[1] - lead)  # 기록이 시작된 뒤 결측 비율

    f = f.replace([np.inf, -np.inf], np.nan)       # 0 으로 나눈 값 → 결측으로, Pipeline 에서 채움
    f[LOG] = np.log1p(f[LOG])                      # 수업: 꼬리가 길면 log1p 후 표준화
    return f[NUM]


def make_pipe(clf=None):
    """결측 채우기(Train 중앙값) → 표준화(Train 평균·표준편차) → 모델. 기준값은 fit 할 때 Train 에서만"""
    steps = [('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]
    if clf is not None:
        steps.append(('clf', clf))
    return Pipeline(steps)


# ---------------------------------------------------------------- 채점
K = 300                                            # 예산: 300곳 방문


def evaluate(y, score, usage, k=K):
    """점수 높은 순으로 k곳 방문 → (잡은 도둑 수, 손실 회수율)"""
    # Valid 는 분할할 때 이미 섞였음 → 동점이면 섞인 순서대로 (정답 순서가 끼어들지 않음)
    top = score.sort_values(ascending=False, kind='stable').index[:k]
    thief = y == 1
    caught = int(thief[top].sum())
    recovery = usage[top][thief[top]].sum() / usage[thief].sum()   # 잡은 도둑 사용량 ÷ 전체 도둑 사용량
    return caught, recovery


def score_row(name, how, y, score, usage, k=K):
    """순위표 한 줄: 상위 k곳의 정밀도·재현율·F1, AUC, 손실 회수율"""
    caught, recovery = evaluate(y, score, usage, k)
    precision = caught / k                         # 방문한 k곳 중 도둑 비율
    recall = caught / int(y.sum())                 # 전체 도둑 중 잡은 비율
    f1 = 2 * precision * recall / (precision + recall) if caught else 0.0
    auc = roc_auc_score(y, score.fillna(score.min()))   # 전부 결측인 고객은 맨 뒤로
    return {'선수': name, '순위 기준': how, f'정밀도@{k}': round(precision, 4), f'재현율@{k}': round(recall, 4),
            f'F1@{k}': round(f1, 4), 'AUC': round(auc, 4), f'상위{k} 중 도둑': caught, f'회수율@{k}': round(recovery, 6)}


def record(row, path='scoreboard.csv'):
    """순위표에 한 줄 추가 (같은 선수·순위 기준이면 새 값으로 바꿈)"""
    new = pd.DataFrame([row])
    try:
        old = pd.read_csv(path)
        same = (old['선수'] == row['선수']) & (old['순위 기준'] == row['순위 기준'])
        new = pd.concat([old[~same], new], ignore_index=True)
    except FileNotFoundError:
        pass
    first = ['선수', '순위 기준', f'회수율@{K}', f'상위{K} 중 도둑', f'정밀도@{K}', f'재현율@{K}', f'F1@{K}', 'AUC']
    new = new[[c for c in first if c in new] + [c for c in new if c not in first]]   # 보기 좋은 열 순서
    new.to_csv(path, index=False)


# ---------------------------------------------------------------- 그림
# AppleGothic 은 맥에만 있음 → 리눅스(클라우드)에서 그리면 한글이 네모로 깨졌음
KOREAN_FONTS = ['AppleGothic', 'Apple SD Gothic Neo', 'Malgun Gothic', 'NanumGothic',
                'Noto Sans CJK KR', 'Noto Sans CJK JP']   # 앞에서부터 있는 것 하나를 씀


def set_korean_font():
    """설치된 한글 글꼴 중 첫 번째로 그림 글꼴을 맞추고, 그 이름을 돌려줌"""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    name = next((f for f in KOREAN_FONTS if f in have), None)
    assert name, f'한글 글꼴이 없음 → {KOREAN_FONTS} 중 하나를 설치'
    plt.rcParams['font.family'] = name
    plt.rcParams['axes.unicode_minus'] = False   # 마이너스 기호가 네모로 깨지는 것 방지
    return name
