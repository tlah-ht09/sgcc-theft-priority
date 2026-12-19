import matplotlib.pyplot as plt
import pandas as pd

from prep import K

# 그림의 한글 글꼴 → 맥에 기본으로 들어 있는 AppleGothic
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False
RED = '#ef4444'
GOAL = 0.70                                        # 문제 정의에서 정한 목표

# ---------------------------------------------------------------- 순위표 불러오기
board = pd.read_csv('scoreboard.csv')
board['이름'] = board['선수'] + ' · ' + board['순위 기준']
board = board.sort_values(f'회수율@{K}')            # 막대는 아래에서 위로 → 1등이 맨 위
rule = board.loc[board['선수'] == '사람 규칙', f'회수율@{K}'].iloc[0]

# ---------------------------------------------------------------- 순위표 막대그래프
fig, ax = plt.subplots(figsize=(8, 5))
colors = ['black'] * (len(board) - 1) + [RED]       # 1등만 강조색
ax.barh(board['이름'], board[f'회수율@{K}'] * 100, color=colors)
ax.axvline(rule * 100, color='gray', ls=':', lw=1.2, label=f'사람 규칙 {rule:.1%}')
ax.axvline(GOAL * 100, color=RED, ls='--', lw=1.2, label=f'목표 {GOAL:.0%}')
for i, v in enumerate(board[f'회수율@{K}']):
    ax.text(v * 100 + 0.5, i, f'{v:.1%}', va='center', fontsize=9)
ax.set_xlabel(f'손실 회수율@{K} (%) — Valid')
ax.set_title(f'{K}곳 방문할 때 잡은 도둑 사용량 비율 (Valid)')
ax.set_xlim(0, 100)
ax.legend(frameon=False, loc='lower right')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig('figures/03_scoreboard.png', dpi=150)
print('저장: figures/03_scoreboard.png')
