import pandas as pd
from sklearn.metrics import roc_auc_score

from prep import add_features, load, make_pipe

# ---------------------------------------------------------------- 데이터 불러오기
days_tr, ytr = load('train')
days_va, yva = load('valid')
Xtr, Xva = add_features(days_tr), add_features(days_va)   # 고객 한 명씩 계산 → 기준값 필요 없음

# ---------------------------------------------------------------- ① 특성과 결측
print(f'특성 {Xtr.shape[1]}개: {", ".join(Xtr.columns)}')
print(f'Pipeline 에 들어가기 전 결측: Train {Xtr.isna().sum().sum()}칸, Valid {Xva.isna().sum().sum()}칸')
print(Xtr.isna().sum()[Xtr.isna().sum() > 0].to_string())

# ---------------------------------------------------------------- ② 기준값은 Train 에서만
pre = make_pipe()                                  # 결측 채우기 → 표준화 (모델 없이)
pre.fit(Xtr)                                       # fit 은 Train 한 번뿐
fill = pd.Series(pre.named_steps['imp'].statistics_, index=Xtr.columns)
print(f'\n채우기 값 = Train 중앙값? {(fill.round(6) == Xtr.median().round(6)).all()}')
Zva = pre.transform(Xva)                           # Valid 는 transform 만
print(f'변환 뒤 Valid 결측 {pd.DataFrame(Zva).isna().sum().sum()}칸, 평균 {Zva.mean():.3f} (Train 기준이라 정확히 0 은 아님)')

# ---------------------------------------------------------------- ③ 특성 하나씩 볼 때 도둑과 얼마나 갈리나 (Train)
# AUC 0.5 = 동전 던지기, 1 에 가까울수록 이 특성 하나로 도둑을 잘 가려냄
Ftr = Xtr.fillna(Xtr.median())
print(f"\n{'특성':14s} | {'정상 중앙값':>10s} | {'도둑 중앙값':>10s} | {'AUC':>5s}")
print('-' * 50)
for c in Ftr.columns:
    auc = roc_auc_score(ytr, Ftr[c])
    auc = max(auc, 1 - auc)                        # 작을수록 도둑인 특성도 같은 잣대로
    print(f'{c:14s} | {Ftr[c][ytr == 0].median():10.3f} | {Ftr[c][ytr == 1].median():10.3f} | {auc:5.3f}')

# ---------------------------------------------------------------- ④ 정답을 미리 알려 주는 열이 있나
# 특성에 고객 번호·정답이 없는지, 고객 번호 순서 자체에 정답이 숨어 있지 않은지 확인
print(f'\n특성에 CONS_NO·FLAG 가 있나? {"CONS_NO" in Xtr.columns or "FLAG" in Xtr.columns}')
order = pd.Series(days_tr.index).rank()            # 고객 번호를 글자 순서로 줄 세운 등수
auc = roc_auc_score(ytr, order)
print(f'고객 번호 순서의 AUC {max(auc, 1 - auc):.3f} (0.5 근처면 번호에 정답 정보 없음)')
