import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from prep import K, add_features, evaluate, load, make_pipe

# 그림의 한글 글꼴 → 맥에 기본으로 들어 있는 AppleGothic
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
RED = '#ef4444'
DEPTHS = [2, 4, 6, 8, 10, 12, 16, 20, None]        # None = 끝까지 (3차시 기본값)

# ---------------------------------------------------------------- 데이터 불러오기
days_tr, ytr = load('train')
days_va, yva = load('valid')
Xtr, Xva = add_features(days_tr), add_features(days_va)
usage = days_va.mean(axis=1).fillna(0)

# ---------------------------------------------------------------- 나무 깊이를 바꿔 가며 Train·Valid 점수 비교
# 깊이 = 스무고개에서 던질 수 있는 질문 수 → 깊을수록 Train 을 외워 버림
rows = []
print(f"{'깊이':>4s} | {'Train PR-AUC':>12s} | {'Valid PR-AUC':>12s} | {'차이':>6s} | {f'회수율@{K}':>8s}")
print('-' * 56)
for depth in DEPTHS:
    clf = RandomForestClassifier(n_estimators=300, max_depth=depth, n_jobs=-1, random_state=42)
    pipe = make_pipe(clf).fit(Xtr, ytr)
    ap_tr = average_precision_score(ytr, pipe.predict_proba(Xtr)[:, 1])
    p_va = pd.Series(pipe.predict_proba(Xva)[:, 1], index=Xva.index)
    ap_va = average_precision_score(yva, p_va)
    _, recovery = evaluate(yva, p_va * usage, usage)       # 3차시 1·2등 방식: 확률×사용량 순
    name = '끝까지' if depth is None else str(depth)
    rows.append({'깊이': name, 'Train PR-AUC': ap_tr, 'Valid PR-AUC': ap_va, f'회수율@{K}': recovery})
    print(f'{name:>4s} | {ap_tr:12.3f} | {ap_va:12.3f} | {ap_tr - ap_va:6.3f} | {recovery:8.1%}')
table = pd.DataFrame(rows)
table.to_csv('overfit_rf_depth.csv', index=False)

# ---------------------------------------------------------------- 과적합 그래프
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(table['깊이'], table['Train PR-AUC'], color='black', marker='o', label='Train PR-AUC')
ax.plot(table['깊이'], table['Valid PR-AUC'], color=RED, marker='o', label='Valid PR-AUC')
best = table['Valid PR-AUC'].idxmax()
ax.annotate(f"Valid 최고 (깊이 {table['깊이'][best]})", (best, table['Valid PR-AUC'][best]),
            xytext=(0, 12), textcoords='offset points', ha='center', color=RED, fontsize=9)
ax.set_xlabel('나무 최대 깊이 (max_depth)')
ax.set_ylabel('PR-AUC')
ax.set_title('랜덤 포레스트: 깊어질수록 Train 만 올라간다')
ax.legend(frameon=False)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig('figures/04_overfit_rf_depth.png', dpi=150)
print('\n저장: overfit_rf_depth.csv, figures/04_overfit_rf_depth.png')
