import pandas as pd

from prep import ID, RAW, Y, load_raw

# ---------------------------------------------------------------- 데이터 불러오기
before = pd.read_csv(RAW, nrows=0).columns        # 정렬 전 열 이름만
d = load_raw()                                     # 날짜 열을 날짜순으로 다시 정렬한 표
days = d.drop(columns=[ID, Y])
y = d[Y]
n_thief = int(y.sum())

# ---------------------------------------------------------------- 확인
# ① 크기와 열
print(f'{"행 × 열":14s} {d.shape[0]:,} × {d.shape[1]:,}  (고객 번호, 정답, 날짜 {days.shape[1]:,}일)')
print(f'{"원본 열 순서":14s} {", ".join(before[2:6])} …  → 문자열 순서라 날짜순으로 다시 정렬')

# ② 정답 비율과 행 순서
print(f'{"도둑 비율":14s} {n_thief:,}명 / {len(y):,}명 = {y.mean():.2%}')
print(f'{"고객 번호 중복":14s} {d[ID].duplicated().sum()}건')
print(f'{"행 순서":14s} 앞 {n_thief:,}행이 전부 도둑? {(y.iloc[:n_thief] == 1).all()}  → 섞어서 분할해야 함')

# ③ 날짜 범위와 빠진 날
dates = pd.to_datetime(days.columns)
gone = pd.date_range(dates.min(), dates.max()).difference(dates)
print(f'{"날짜 범위":14s} {dates.min():%Y-%m-%d} ~ {dates.max():%Y-%m-%d}, 빠진 날 {list(gone.strftime("%Y-%m-%d"))}')

# ④ 결측
miss = days.isna()
year = days.columns.str[:4]
print(f'{"전체 결측":14s} {miss.mean().mean():.1%}')
for yr in ['2014', '2015', '2016']:
    print(f'{"":14s} {yr}년 {miss.loc[:, year == yr].mean().mean():6.1%}')
row = miss.mean(axis=1)                            # 고객마다 결측 비율
print(f'{"고객별 결측률":14s} 중앙값 {row.median():.1%}, 75% 지점 {row.quantile(0.75):.1%}, 전부 결측 {(row == 1).sum()}명')
print(f'{"고객별 결측률":14s} 정상 평균 {row[y == 0].mean():.1%}  도둑 평균 {row[y == 1].mean():.1%}')

# ⑤ 값
mean = days.mean(axis=1)                           # 전부 결측인 고객은 NaN
print(f'{"음수":14s} {(days < 0).sum().sum()}개, 최댓값 {days.max().max():,.0f}')
print(f'{"일평균 중앙값":14s} 정상 {mean[y == 0].median():.2f}  도둑 {mean[y == 1].median():.2f}')

# ⑥ 극단값 — 버리기 전에 이 집단의 도둑 비율부터 본다
big = mean > 1000
print(f'{"일평균 > 1000":14s} {big.sum()}명 중 도둑 {y[big].sum()}명')
