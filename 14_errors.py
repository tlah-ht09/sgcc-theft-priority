import pandas as pd
from lightgbm import LGBMClassifier

from prep import K, add_features, load, make_pipe

FINAL = LGBMClassifier(max_depth=5, random_state=42, verbose=-1)   # 최종 모델
SHOW = ['일평균', '최대', '결측 비율', '2016÷2014', '도둑 확률', '방문 순위']

# ---------------------------------------------------------------- 데이터 불러오기
# 틀린 사례는 Valid 에서 찾는다 → Test 는 최종 판정 한 번으로 끝
days_tr, ytr = load('train')
days_va, yva = load('valid')
Xtr, Xva = add_features(days_tr), add_features(days_va)
usage = days_va.mean(axis=1).fillna(0)

pipe = make_pipe(FINAL).fit(Xtr, ytr)
prob = pd.Series(pipe.predict_proba(Xva)[:, 1], index=Xva.index)
rank = (prob * usage).rank(ascending=False, method='first').astype(int)   # 1 = 가장 먼저 방문

# ---------------------------------------------------------------- 사람이 읽기 좋은 표
view = pd.DataFrame({
    '일평균': usage.round(1),
    '최대': days_va.max(axis=1).round(1),
    '결측 비율': days_va.isna().mean(axis=1).round(2),
    '2016÷2014': (days_va.loc[:, days_va.columns.str[:4] == '2016'].mean(axis=1)
                  / days_va.loc[:, days_va.columns.str[:4] == '2014'].mean(axis=1)).round(2),
    '도둑 확률': prob.round(3),
    '방문 순위': rank,
    '정답': yva,
}).replace([float('inf')], float('nan'))      # 2014년 평균이 0 이면 나눌 수 없음
visited = view['방문 순위'] <= K

# ① 놓친 도둑(FN) 중 손실이 가장 큰 고객 → 사용량이 큰데 왜 300곳 안에 못 들었나
fn = view[~visited & (view['정답'] == 1)].sort_values('일평균', ascending=False)
# ② 헛걸음(FP) 중 가장 먼저 방문한 정상 고객 → 왜 도둑처럼 보였나
fp = view[visited & (view['정답'] == 0)].sort_values('방문 순위')

print(f'놓친 도둑(FN) {len(fn)}명 중 일평균이 가장 큰 5명')
print(fn[SHOW].head(5).to_string())
print(f'\n헛걸음(FP) {len(fp)}곳 중 가장 먼저 방문한 5명')
print(fp[SHOW].head(5).to_string())
print(f"\n참고: 방문한 도둑의 중앙값  일평균 {view[visited & (view['정답'] == 1)]['일평균'].median():.1f}, "
      f"결측 비율 {view[visited & (view['정답'] == 1)]['결측 비율'].median():.2f}, "
      f"2016÷2014 {view[visited & (view['정답'] == 1)]['2016÷2014'].median():.2f}")
