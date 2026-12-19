import matplotlib.pyplot as plt
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from prep import add_features, load, make_pipe

# 그림의 한글 글꼴 → 맥에 기본으로 들어 있는 AppleGothic
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
RED = '#ef4444'
N = 1000                                           # SHAP 은 느려서 Valid 앞 1,000명만 (분할 때 이미 섞임)

# 최종 모델(LightGBM 깊이 5)과, 비교 후보였던 랜덤 포레스트 깊이 6
CANDIDATES = {
    'LightGBM 깊이 5 (최종)': LGBMClassifier(max_depth=5, random_state=42, verbose=-1),
    '랜덤 포레스트 깊이 6': RandomForestClassifier(n_estimators=300, max_depth=6, n_jobs=-1, random_state=42),
}

# ---------------------------------------------------------------- 데이터 불러오기
days_tr, ytr = load('train')
days_va, yva = load('valid')
Xtr, Xva = add_features(days_tr), add_features(days_va)

# ---------------------------------------------------------------- SHAP: 모델이 어떤 특성을 보고 판단했나
# 고객 한 명의 점수를 특성별 '기여'로 나눔 → 기여의 크기(절댓값) 평균이 클수록 중요한 특성
table = {}
for name, clf in CANDIDATES.items():
    pipe = make_pipe(clf).fit(Xtr, ytr)
    Z = pipe[:-1].transform(Xva)[:N]               # 결측 채우기·표준화까지 한 Valid (기준값은 Train)
    values = shap.TreeExplainer(pipe.named_steps['clf'])(Z).values
    if values.ndim == 3:                           # 랜덤 포레스트는 [정상, 도둑] 두 칸 → 도둑 칸만
        values = values[:, :, 1]
    table[name] = pd.Series(abs(values).mean(axis=0), index=Xtr.columns)
table = pd.DataFrame(table)
table['순위(최종)'] = table['LightGBM 깊이 5 (최종)'].rank(ascending=False).astype(int)
print('특성별 평균 |SHAP| (클수록 중요)')
print(table.sort_values('순위(최종)').round(3).to_string())
table.to_csv('shap_importance.csv')

# ---------------------------------------------------------------- 그림: 두 후보의 중요도 나란히
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, name in zip(axes, CANDIDATES):
    s = table[name].sort_values()
    colors = ['black'] * (len(s) - 2) + [RED, RED]  # 상위 2개만 강조
    ax.barh(s.index, s.values, color=colors)
    ax.set_title(name)
    ax.set_xlabel('평균 |SHAP| (클수록 중요)')
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('모델이 본 특성 (Valid 1,000명)')
fig.tight_layout()
fig.savefig('figures/05_shap_importance.png', dpi=150)
print('\n저장: shap_importance.csv, figures/05_shap_importance.png')
