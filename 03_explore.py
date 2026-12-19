import matplotlib.pyplot as plt
import pandas as pd

from prep import load

# 그림의 한글 글꼴 → 맥에 기본으로 들어 있는 AppleGothic
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
RED = '#ef4444'

# ---------------------------------------------------------------- 데이터 불러오기
# 탐색은 Train 만 본다 → Valid·Test 는 채점할 때까지 모르는 데이터
days, y = load('train')
mean = days.mean(axis=1)                           # 고객별 일평균 사용량
keep = mean.notna()                                # 전부 결측인 고객 3명은 그림에서 뺌
days, y, mean = days[keep], y[keep], mean[keep]

# ---------------------------------------------------------------- ① 사용량 10분위별 도둑 비율
dec = pd.qcut(mean, 10, labels=False) + 1          # 1 = 사용량 가장 적은 10%
table = pd.DataFrame({'일평균': mean, '도둑': y}).groupby(dec).agg(
    일평균_중앙값=('일평균', 'median'), 도둑_비율=('도둑', 'mean'))
print('사용량 10분위별 도둑 비율 (Train)')
print(table.round(3))

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(table.index, table['도둑_비율'] * 100, color='black')
ax.axhline(y.mean() * 100, color=RED, ls='--', lw=1.5, label=f'전체 도둑 비율 {y.mean():.1%}')
ax.set_xticks(range(1, 11))
ax.set_xlabel('일평균 사용량 10분위 (1 = 가장 적음, 10 = 가장 많음)')
ax.set_ylabel('도둑 비율 (%)')
ax.set_title('사용량이 많을수록 도둑 비율이 높다 (Train)')
ax.legend(frameon=False)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig('figures/01_decile_theft_rate.png', dpi=150)

# ---------------------------------------------------------------- ② 정상 vs 도둑 월별 사용량 모양
# 고객마다 월평균 ÷ 자기 일평균 → 규모를 지우고 '시간에 따른 모양'만 비교
# (요일별 모양도 봤지만 정상·도둑 차이가 1% 안팎이라 월별로 바꿈)
month = days.columns.str[:7]                       # '2014-01-01' → '2014-01'
monthly = days.T.groupby(month).mean().T           # 고객 × 34개월 월평균
shape = monthly.div(mean, axis=0)                  # 자기 일평균으로 나눔
shape = shape.replace([float('inf')], float('nan'))  # 일평균이 0 인 고객
line = shape.groupby(y).mean().T                   # 행 = 월, 열 = 0(정상)·1(도둑)
line.columns = ['정상', '도둑']
print('\n월평균 ÷ 자기 일평균 (Train 평균)')
print(line.round(2))

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(line.index, line['정상'], color='black', marker='o', ms=3, label=f'정상 ({(y == 0).sum():,}명)')
ax.plot(line.index, line['도둑'], color=RED, marker='o', ms=3, label=f'도둑 ({(y == 1).sum():,}명)')
ax.axhline(1, color='gray', lw=0.8)
ax.set_xticks(line.index[::3])
ax.tick_params(axis='x', rotation=45)
ax.set_ylabel('월평균 ÷ 자기 일평균')
ax.set_title('정상 vs 도둑 월별 사용량 모양 (Train)')
ax.legend(frameon=False)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig('figures/02_monthly_pattern.png', dpi=150)
print('\n저장: figures/01_decile_theft_rate.png, figures/02_monthly_pattern.png')
