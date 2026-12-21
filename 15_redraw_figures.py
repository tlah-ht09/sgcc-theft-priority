import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prep import K, set_korean_font

set_korean_font()                                  # 그림의 한글 글꼴 → 맥·윈도·리눅스 어디서 돌려도 안 깨지게
RED = '#ef4444'

# 그림 04~07 을 '이미 나온 결과'로만 다시 그린다 → 모델 학습 없음, Test 도 다시 안 읽음
# 왜: 처음 그림은 AppleGothic 이 없는 리눅스에서 그려져 한글이 깨졌음.
#     랜덤 포레스트는 컴퓨터(CPU)가 바뀌면 점수가 조금 달라져서(예: 깊이 10 TP 141 → 139),
#     08·09·10 을 다시 돌리면 보고서 숫자와 그림이 어긋남 → 보고서에 쓴 결과 그대로 그림만 다시 그림

# ---------------------------------------------------------------- 혼동행렬 숫자 (12/19 실행 결과, ai_log.md 22·25행)
# [[TN, FP], [FN, TP]]  행 = 실제 정상/도둑, 열 = 방문 안 함/방문
VALID = {'LightGBM': [[7604, 148], [571, 152]],                 # 10_confusion.py
         '랜덤 포레스트 (깊이 10)': [[7593, 159], [582, 141]]}
TEST = [[7596, 156], [579, 144]]                                 # 13_final_test.py (Test 한 번 판정)

# ① 숫자끼리 맞는지 먼저 확인 → Valid·Test 각각 8,475명, 도둑 723명, 방문 300곳
for m in [*VALID.values(), TEST]:
    m = np.array(m)
    assert m.sum() == 8475 and m[1].sum() == 723 and m[:, 1].sum() == K
test_result = pd.read_csv('test_result.csv')
row = test_result[(test_result['데이터'] == 'Test') & (test_result['선수'] == 'LightGBM 깊이 5')]
assert row[f'상위{K} 중 도둑'].item() == TEST[1][1]               # test_result.csv 의 144명과 같은지


def draw_confusion(ax, m, title):
    """혼동행렬 한 칸 그리기 (10·13번 스크립트와 같은 모양)"""
    m = np.array(m)
    ax.imshow(m, cmap='Greys')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{m[i, j]:,}', ha='center', va='center', fontsize=13,
                    color='white' if m[i, j] > m.max() / 2 else 'black')
    ax.set_xticks([0, 1], ['방문 안 함', f'방문 ({K}곳)'])
    ax.set_yticks([0, 1], ['실제 정상', '실제 도둑'])
    ax.set_title(title)


# ---------------------------------------------------------------- 04 과적합 그래프 (overfit_rf_depth.csv)
table = pd.read_csv('overfit_rf_depth.csv', dtype={'깊이': str})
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

# ---------------------------------------------------------------- 05 SHAP 특성 중요도 (shap_importance.csv)
table = pd.read_csv('shap_importance.csv', index_col=0)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, name in zip(axes, ['LightGBM 깊이 5 (최종)', '랜덤 포레스트 깊이 6']):
    s = table[name].sort_values()
    colors = ['black'] * (len(s) - 2) + [RED, RED]  # 상위 2개만 강조
    ax.barh(s.index, s.values, color=colors)
    ax.set_title(name)
    ax.set_xlabel('평균 |SHAP| (클수록 중요)')
    ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('모델이 본 특성 (Valid 1,000명)')
fig.tight_layout()
fig.savefig('figures/05_shap_importance.png', dpi=150)

# ---------------------------------------------------------------- 06 Valid 혼동행렬 (최종 후보 2개)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (name, m) in zip(axes, VALID.items()):
    draw_confusion(ax, m, name)
fig.suptitle(f'{K}곳 방문했을 때 혼동행렬 (Valid, 확률×사용량 순)')
fig.tight_layout()
fig.savefig('figures/06_confusion.png', dpi=150)

# ---------------------------------------------------------------- 07 Test 혼동행렬 (최종 모델)
fig, ax = plt.subplots(figsize=(5, 4))
draw_confusion(ax, TEST, '최종 모델 Test 혼동행렬 (LightGBM 깊이 5)')
fig.tight_layout()
fig.savefig('figures/07_test_confusion.png', dpi=150)
print('저장: figures/04~07 (결과 파일·기록된 숫자로만 다시 그림)')
