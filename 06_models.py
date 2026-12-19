import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from prep import K, add_features, load, make_pipe, record, score_row

# ---------------------------------------------------------------- 데이터 불러오기
days_tr, ytr = load('train')
days_va, yva = load('valid')
Xtr, Xva = add_features(days_tr), add_features(days_va)
usage = days_va.mean(axis=1).fillna(0)             # 손실 규모(일평균 사용량), 전부 결측이면 0

# 모델 설정은 기본값 그대로 → 하이퍼파라미터는 4차시 과적합 실험에서 바꿔 봄
MODELS = {
    '로지스틱 회귀': LogisticRegression(max_iter=5000),
    '랜덤 포레스트': RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42),
    'LightGBM': LGBMClassifier(random_state=42, verbose=-1),
    'XGBoost': XGBClassifier(random_state=42, n_jobs=-1),
}

# ---------------------------------------------------------------- 학습과 채점
print(f"{'선수':14s} | {'순위 기준':10s} | {'Train PR-AUC':>12s} | {'Valid PR-AUC':>12s} | {'AUC':>5s} | {f'상위{K} 중 도둑':>10s} | {f'회수율@{K}':>8s}")
print('-' * 92)
for name, clf in MODELS.items():
    pipe = make_pipe(clf).fit(Xtr, ytr)           # 결측 채우기·표준화 기준값은 Train 에서만
    p_tr = pipe.predict_proba(Xtr)[:, 1]
    p_va = pd.Series(pipe.predict_proba(Xva)[:, 1], index=Xva.index)
    ap_tr = average_precision_score(ytr, p_tr)
    ap_va = average_precision_score(yva, p_va)

    # ① 도둑일 확률이 높은 순  ② 확률 × 사용량(기대 손실)이 큰 순
    for how, score in [('확률', p_va), ('확률×사용량', p_va * usage)]:
        r = score_row(name, how, yva, score, usage)
        r['Train PR-AUC'], r['Valid PR-AUC'] = round(ap_tr, 4), round(ap_va, 4)
        print(f"{name:14s} | {how:10s} | {ap_tr:12.3f} | {ap_va:12.3f} | {r['AUC']:5.3f} | {r[f'상위{K} 중 도둑']:>10d} | {r[f'회수율@{K}']:8.1%}")
        record(r)
print('\n저장: scoreboard.csv')
