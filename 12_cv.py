import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from prep import K, add_features, evaluate, load, make_pipe

# Valid 8,475명 중 300곳 = 3.54% → 조각 크기가 달라도 같은 비율만큼 방문
RATE = K / 8475
CANDIDATES = {
    'LightGBM 기본값': LGBMClassifier(random_state=42, verbose=-1),
    'LightGBM 깊이 5': LGBMClassifier(max_depth=5, random_state=42, verbose=-1),
    '랜덤 포레스트 깊이 6': RandomForestClassifier(n_estimators=300, max_depth=6, n_jobs=-1, random_state=42),
    '랜덤 포레스트 깊이 10': RandomForestClassifier(n_estimators=300, max_depth=10, n_jobs=-1, random_state=42),
}

# ---------------------------------------------------------------- 데이터 불러오기
# 교차 검증은 Train 안에서만 → Valid·Test 는 건드리지 않음
days, y = load('train')
X = add_features(days)
usage = days.mean(axis=1).fillna(0)

# ---------------------------------------------------------------- 5겹 교차 검증 (Stratified: 조각마다 도둑 비율을 맞춤)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, clf in CANDIDATES.items():
    for i, (a, b) in enumerate(folds.split(X, y), start=1):
        pipe = make_pipe(clf).fit(X.iloc[a], y.iloc[a])   # 결측 채우기·표준화도 조각의 학습 부분에서만
        p_in = pipe.predict_proba(X.iloc[a])[:, 1]
        p_out = pd.Series(pipe.predict_proba(X.iloc[b])[:, 1], index=X.index[b])
        k = round(len(b) * RATE)
        caught, recovery = evaluate(y.iloc[b], p_out * usage.iloc[b], usage.iloc[b], k)
        rows.append({'후보': name, '조각': i, '학습 PR-AUC': average_precision_score(y.iloc[a], p_in),
                     '검증 PR-AUC': average_precision_score(y.iloc[b], p_out), '회수율': recovery, '도둑': caught, 'k': k})
cv = pd.DataFrame(rows)
cv.to_csv('cv_results.csv', index=False)

# ---------------------------------------------------------------- 요약: 평균과 흔들림(표준편차)
print(f"{'후보':18s} | {'학습 PR-AUC':>10s} | {'검증 PR-AUC':>10s} | {'차이':>5s} | {'회수율 평균':>9s} | {'흔들림(±)':>8s} | {'최저~최고':>13s}")
print('-' * 92)
for name, g in cv.groupby('후보', sort=False):
    gap = g['학습 PR-AUC'].mean() - g['검증 PR-AUC'].mean()
    print(f"{name:18s} | {g['학습 PR-AUC'].mean():10.3f} | {g['검증 PR-AUC'].mean():10.3f} | {gap:5.2f} | "
          f"{g['회수율'].mean():9.1%} | {g['회수율'].std():8.1%} | {g['회수율'].min():5.1%} ~ {g['회수율'].max():5.1%}")
print(f"\n조각마다 약 {cv['k'].iloc[0]}곳 방문 (Valid 300곳과 같은 3.54%). 저장: cv_results.csv")
print('\n조각별 회수율')
print(cv.pivot(index='후보', columns='조각', values='회수율').loc[list(CANDIDATES)].map(lambda v: f'{v:.1%}').to_string())
