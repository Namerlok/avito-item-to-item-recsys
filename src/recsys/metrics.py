"""Метрики одного запроса с бинарной релевантностью и полным множеством целей."""

from math import log2


def discounts(k):
    if k < 1:
        raise ValueError("k должен быть положительным")
    return [1.0 / log2(position + 1) for position in range(1, k + 1)]


def score_query(items, relevant, ranking_k=10, candidate_k=100):
    if not 1 <= ranking_k <= candidate_k or len(items) > candidate_k:
        raise ValueError("Некорректная длина выдачи или граница метрики")
    if len(set(items)) != len(items) or None in items:
        raise ValueError("Повтор или NULL в рекомендациях")
    targets = set(relevant)
    weights = discounts(ranking_k)
    hits = [pos for pos, item in enumerate(items, start=1) if item in targets]
    top = [pos for pos in hits if pos <= ranking_k]
    ideal = sum(weights[:len(targets)])
    return dict(ndcg=sum(weights[pos-1] for pos in top)/ideal if ideal else 0.,
                recall_top=len(top)/len(targets) if targets else 0.,
                recall_candidates=len(hits)/len(targets) if targets else 0.,
                hit_top=float(bool(top)), hit_candidates=float(bool(hits)),
                oracle=sum(weights[:len(hits)])/ideal if ideal else 0.,
                first_hit=hits[0] if hits else None)
