from prep import K, load, record, score_row

# ---------------------------------------------------------------- 데이터 불러오기
days, y = load('valid')                            # 기준선도 모델과 같은 Valid 로 채점
usage = days.mean(axis=1).fillna(0)                # 손실 규모(일평균 사용량), 전부 결측이면 0


def rule_score(days):
    """사람 규칙(직접 정함): 일평균 사용량이 많은 순으로 방문"""
    # 이유: 실제 점검 담당자라면 많이 쓰는 고객부터 본다 → 잡으면 회수할 손실도 큼
    return days.mean(axis=1)                       # 전부 결측인 고객은 NaN → 맨 뒤로


def show(r):
    print(f"{r['선수']:16s} {r['순위 기준']:10s} 상위{K} 중 도둑 {r[f'상위{K} 중 도둑']:>5.1f}명  "
          f"정밀도 {r[f'정밀도@{K}']:.3f}  재현율 {r[f'재현율@{K}']:.3f}  AUC {r['AUC']:.3f}  회수율 {r[f'회수율@{K}']:6.1%}")
    record(r)


# ---------------------------------------------------------------- ① 아무것도 안 함
# 정보 없이 300곳을 무작위로 방문했을 때의 기댓값
# → 잡는 도둑 = 300 × 도둑 비율, 회수율 = 300 ÷ 전체 고객 수, AUC = 0.5 (동전 던지기)
rate, n = y.mean(), len(y)
precision, recall = rate, K / n
show({'선수': '아무것도 안 함', '순위 기준': '무작위', f'정밀도@{K}': round(precision, 4), f'재현율@{K}': round(recall, 4),
      f'F1@{K}': round(2 * precision * recall / (precision + recall), 4), 'AUC': 0.5,
      f'상위{K} 중 도둑': round(K * rate, 1), f'회수율@{K}': round(K / n, 6)})

# ---------------------------------------------------------------- ② 사람 규칙
show(score_row('사람 규칙', '사용량 순', y, rule_score(days), usage))
