import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from prep import K, add_features, load, make_pipe, score_row

# 트리 모델은 깊이를 5~6 정도로 제한하는 경우가 많다 → 두 모델 모두 깊이 5·6 으로 묶어서 비교
CANDIDATES = {
    'LightGBM 기본값': LGBMClassifier(random_state=42, verbose=-1),
    'LightGBM 깊이 5': LGBMClassifier(max_depth=5, random_state=42, verbose=-1),
    'LightGBM 깊이 6': LGBMClassifier(max_depth=6, random_state=42, verbose=-1),
    '랜덤 포레스트 깊이 5': RandomForestClassifier(n_estimators=300, max_depth=5, n_jobs=-1, random_state=42),
    '랜덤 포레스트 깊이 6': RandomForestClassifier(n_estimators=300, max_depth=6, n_jobs=-1, random_state=42),
    '랜덤 포레스트 깊이 10': RandomForestClassifier(n_estimators=300, max_depth=10, n_jobs=-1, random_state=42),
}

# ---------------------------------------------------------------- 데이터 불러오기
days_tr, ytr = load('train')
days_va, yva = load('valid')
Xtr, Xva = add_features(days_tr), add_features(days_va)
usage = days_va.mean(axis=1).fillna(0)

# ---------------------------------------------------------------- 같은 Valid 로 채점
rows = []
print(f"{'후보':18s} | {'Train PR-AUC':>12s} | {'Valid PR-AUC':>12s} | {'차이':>5s} | {f'상위{K} 중 도둑':>10s} | {f'회수율@{K}':>8s}")
print('-' * 84)
for name, clf in CANDIDATES.items():
    pipe = make_pipe(clf).fit(Xtr, ytr)
    ap_tr = average_precision_score(ytr, pipe.predict_proba(Xtr)[:, 1])
    p_va = pd.Series(pipe.predict_proba(Xva)[:, 1], index=Xva.index)
    ap_va = average_precision_score(yva, p_va)
    r = score_row(name, '확률×사용량', yva, p_va * usage, usage)
    r['Train PR-AUC'], r['Valid PR-AUC'] = round(ap_tr, 4), round(ap_va, 4)
    rows.append(r)
    print(f"{name:18s} | {ap_tr:12.3f} | {ap_va:12.3f} | {ap_tr - ap_va:5.2f} | {r[f'상위{K} 중 도둑']:>10d} | {r[f'회수율@{K}']:8.1%}")
pd.DataFrame(rows).to_csv('depth_check.csv', index=False)
print('\n저장: depth_check.csv')
