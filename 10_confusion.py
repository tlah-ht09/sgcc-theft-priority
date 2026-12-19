import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from prep import K, add_features, load, make_pipe

# 그림의 한글 글꼴 → 맥에 기본으로 들어 있는 AppleGothic
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

CANDIDATES = {
    'LightGBM': LGBMClassifier(random_state=42, verbose=-1),
    '랜덤 포레스트 (깊이 10)': RandomForestClassifier(n_estimators=300, max_depth=10, n_jobs=-1, random_state=42),
}

# ---------------------------------------------------------------- 데이터 불러오기
days_tr, ytr = load('train')
days_va, yva = load('valid')
Xtr, Xva = add_features(days_tr), add_features(days_va)
usage = days_va.mean(axis=1).fillna(0)

# ---------------------------------------------------------------- 300곳 방문 = 점수 상위 300명을 '도둑'이라고 부른 것
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
random_hit = K * yva.mean()                        # 무작위 300곳의 기댓값
for ax, (name, clf) in zip(axes, CANDIDATES.items()):
    pipe = make_pipe(clf).fit(Xtr, ytr)
    score = pd.Series(pipe.predict_proba(Xva)[:, 1], index=Xva.index) * usage   # 확률 × 사용량
    cut = score.sort_values(ascending=False, kind='stable').iloc[K - 1]        # 300번째 점수 = 임계값
    pred = (score >= cut).astype(int)
    tn, fp, fn, tp = confusion_matrix(yva, pred).ravel()
    print(f'{name:22s} 임계값 {cut:7.3f}  방문 {tp + fp}곳  도둑 맞힘 TP {tp}  헛걸음 FP {fp}  '
          f'놓친 도둑 FN {fn}  정상 그대로 TN {tn}  무작위 대비 {tp / random_hit:.1f}배')

    m = confusion_matrix(yva, pred)
    ax.imshow(m, cmap='Greys')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{m[i, j]:,}', ha='center', va='center', fontsize=13,
                    color='white' if m[i, j] > m.max() / 2 else 'black')
    ax.set_xticks([0, 1], ['방문 안 함', f'방문 ({K}곳)'])
    ax.set_yticks([0, 1], ['실제 정상', '실제 도둑'])
    ax.set_title(name)
fig.suptitle(f'{K}곳 방문했을 때 혼동행렬 (Valid, 확률×사용량 순)')
fig.tight_layout()
fig.savefig('figures/06_confusion.png', dpi=150)
print('\n저장: figures/06_confusion.png')
