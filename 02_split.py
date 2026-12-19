from sklearn.model_selection import train_test_split

from prep import ID, SRC, Y, load_raw

# ---------------------------------------------------------------- 데이터 불러오기
d = load_raw()                                    # 날짜순으로 다시 정렬한 표

# ---------------------------------------------------------------- 분할 60 / 20 / 20
# 행이 정답 순으로 정렬돼 있음 → 반드시 섞고(shuffle) 정답 비율을 맞춰서(stratify) 나눔
# ① 먼저 Test 20% 를 떼어 놓는다
rest, test = train_test_split(d, test_size=0.2, stratify=d[Y], shuffle=True, random_state=42)
# ② 남은 80% 를 Train 60 : Valid 20 으로 (80% 의 25% = 전체의 20%)
train, valid = train_test_split(rest, test_size=0.25, stratify=rest[Y], shuffle=True, random_state=42)

# ---------------------------------------------------------------- 확인과 저장
tr, va, te = set(train[ID]), set(valid[ID]), set(test[ID])
assert not (tr & va) and not (tr & te) and not (va & te)          # 세 묶음에 겹치는 고객이 없어야 함
print(f"{'':6s} | {'고객 수':>7s} | {'도둑':>5s} | {'도둑 비율':>8s} | {'결측':>6s}")
print('-' * 46)
for name, part in [('train', train), ('valid', valid), ('test', test)]:
    miss = part.drop(columns=[ID, Y]).isna().to_numpy().mean()
    print(f'{name:6s} | {len(part):>7,} | {part[Y].sum():>5,} | {part[Y].mean():>8.2%} | {miss:>6.1%}')
    part.to_csv(f'{SRC}/{name}.csv', index=False)
print(f'저장: {SRC}/train.csv, valid.csv, test.csv  (test 는 최종 판정 전까지 읽지 않음)')
