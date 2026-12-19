import joblib
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix

from prep import ID, K, SRC, Y, add_features, load, make_pipe, score_row

# 그림의 한글 글꼴 → 맥에 기본으로 들어 있는 AppleGothic
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

FINAL = LGBMClassifier(max_depth=5, random_state=42, verbose=-1)   # 4차시에 직접 고른 최종 모델

# ---------------------------------------------------------------- 데이터 불러오기
days_tr, ytr = load('train')
days_va, yva = load('valid')
# ① Test 는 이 스크립트에서 딱 한 번만 읽는다
test = pd.read_csv(f'{SRC}/test.csv', index_col=ID)
days_te, yte = test.drop(columns=Y), test[Y]
Xtr, Xva, Xte = add_features(days_tr), add_features(days_va), add_features(days_te)

# ---------------------------------------------------------------- ② Train 으로 학습 → Valid·Test 채점
pipe = make_pipe(FINAL).fit(Xtr, ytr)              # Valid 에서 고른 설정 그대로, 기준값은 Train 에서만


def judge(days, y, X, where):
    """무작위·사람 규칙·최종 모델을 같은 데이터로 채점"""
    usage = days.mean(axis=1).fillna(0)
    p = pd.Series(pipe.predict_proba(X)[:, 1], index=X.index)
    rate = y.mean()
    rows = [{'선수': '아무것도 안 함', '순위 기준': '무작위', f'회수율@{K}': K / len(y), f'상위{K} 중 도둑': K * rate},
            score_row('사람 규칙', '사용량 순', y, days.mean(axis=1), usage),
            score_row('LightGBM 깊이 5', '확률×사용량', y, p * usage, usage)]
    out = pd.DataFrame(rows)
    out.insert(0, '데이터', where)
    return out, p * usage


valid, _ = judge(days_va, yva, Xva, 'Valid')
result, score = judge(days_te, yte, Xte, 'Test')
both = pd.concat([valid, result], ignore_index=True)
both.to_csv('test_result.csv', index=False)
print(f"{'데이터':6s} | {'선수':14s} | {f'회수율@{K}':>8s} | {f'상위{K} 중 도둑':>10s}")
print('-' * 50)
for _, r in both.iterrows():
    print(f"{r['데이터']:6s} | {r['선수']:14s} | {r[f'회수율@{K}']:8.1%} | {r[f'상위{K} 중 도둑']:>10.1f}")

# ---------------------------------------------------------------- ③ Test 혼동행렬 (300곳 방문 = 점수 상위 300명)
cut = score.sort_values(ascending=False, kind='stable').iloc[K - 1]   # 300번째 점수 = 임계값
pred = (score >= cut).astype(int)
m = confusion_matrix(yte, pred)
tn, fp, fn, tp = m.ravel()
print(f'\nTest 임계값 {cut:.3f}  도둑 맞힘 TP {tp}  헛걸음 FP {fp}  놓친 도둑 FN {fn}  정상 그대로 TN {tn}  '
      f'무작위 대비 {tp / (K * yte.mean()):.1f}배')

fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(m, cmap='Greys')
for i in range(2):
    for j in range(2):
        ax.text(j, i, f'{m[i, j]:,}', ha='center', va='center', fontsize=13,
                color='white' if m[i, j] > m.max() / 2 else 'black')
ax.set_xticks([0, 1], ['방문 안 함', f'방문 ({K}곳)'])
ax.set_yticks([0, 1], ['실제 정상', '실제 도둑'])
ax.set_title(f'최종 모델 Test 혼동행렬 (LightGBM 깊이 5)')
fig.tight_layout()
fig.savefig('figures/07_test_confusion.png', dpi=150)

# ---------------------------------------------------------------- ④ Train + Valid 로 다시 학습해 저장 (수업 방식)
all_days = pd.concat([days_tr, days_va])
final = make_pipe(FINAL).fit(add_features(all_days), pd.concat([ytr, yva]))
joblib.dump(final, 'model.pkl')                     # 결측 채우기·표준화 규칙까지 파일 하나에
print('\n저장: test_result.csv, figures/07_test_confusion.png, model.pkl (Train+Valid 로 다시 학습)')
