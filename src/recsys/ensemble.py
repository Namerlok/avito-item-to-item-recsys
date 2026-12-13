"""Объединение оценок внутри запроса. Столбцы идут в исходном порядке гибрида."""

import numpy as np

EPS = 1e-12
WEIGHTS = (0.25, 0.4, 0.5, 0.6, 0.75)


def standardize(raw):
    """NaN справа обозначает отсутствующие позиции короткого списка."""
    x = np.asarray(raw, dtype=np.float64)
    centered = x - np.nanmean(x, axis=1, keepdims=True)
    return centered / (np.nanstd(x, axis=1, keepdims=True) + EPS)


def softmax(z, temperature):
    weights = np.exp((z - np.nanmax(z, axis=1, keepdims=True)) / temperature)
    return weights / np.nansum(weights, axis=1, keepdims=True)


def ranks(order):
    """Обратная перестановка с нумерацией от единицы."""
    return np.argsort(order, axis=1).astype(np.float64) + 1


def combine(family, alpha, left, right, k=None):
    if family in ("z", "softmax"):
        return alpha * left + (1 - alpha) * right
    # Целые проценты и общий знаменатель сохраняют математические ничьи сетки.
    a = round(100 * alpha)
    if family == "rrf":
        x, y = k + left, k + right
        return (a*y + (100-a)*x) / (100*x*y)
    if family == "rank":
        return -(a*left + (100-a)*right) / 100
    raise ValueError(f"Неизвестный метод {family}")


def order_by_score(scores, valid, tie=None):
    if not np.isfinite(scores[valid]).all():
        raise ValueError("Неконечная оценка кандидата")
    key = np.where(valid, -scores, np.inf)
    if tie is None:
        return np.argsort(key, axis=1, kind="stable")
    return np.lexsort((tie, key), axis=1)


def grid(raw, orders):
    """По одному массиву порядков за раз, без повторных вызовов моделей."""
    a, b = map(standardize, raw)
    valid = ~np.isnan(a)
    for i in range(11):
        alpha = i / 10
        tie = ranks(orders[i == 0]) if i in (0, 10) else None
        order = order_by_score(combine("z", alpha, a, b), valid, tie)
        if tie is not None:
            np.testing.assert_array_equal(order, orders[i == 0])
        yield "z", alpha, None, order
    left, right = map(ranks, orders)
    for k in (1, 10, 30, 60, None):
        method = "rank" if k is None else "rrf"
        for alpha in WEIGHTS:
            scores = combine(method, alpha, left, right, k)
            yield method, alpha, k, order_by_score(scores, valid)
    for temperature in (0.5, 1., 2.):
        x, y = softmax(a, temperature), softmax(b, temperature)
        for alpha in (0.25, 0.5, 0.75):
            scores = combine("softmax", alpha, x, y)
            yield "softmax", alpha, temperature, order_by_score(scores, valid)
