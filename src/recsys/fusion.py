"""Объединение упорядоченных допустимых источников с фиксированным бюджетом."""

QUOTAS = ((100,0,0,0),(75,10,5,10),(50,20,10,20),(30,20,20,30),(20,25,25,30),(10,30,30,30))
WEIGHTS = ((1,1,1,1),(2,1,1,1),(4,1,1,1),(4,1,1,2),(8,1,1,2))


def append_unique(result, items, count, budget=100):
    end = min(budget,len(result)+count)
    for item in items:
        if len(result) >= end:
            break
        result[item] = None


def cascade(*sources, budget=100):
    result = {}
    for items in sources:
        append_unique(result,items,budget,budget)
    return list(result)


def quotas(sources, limits, fallback, budget=100):
    result = {}
    streams = [iter(items) for items in sources]
    for stream,limit in zip(streams,limits,strict=True):
        if limit:
            # Прерываемся сразу после добавления последнего элемента квоты.
            stop = min(budget,len(result)+limit)
            while len(result)<stop:
                item = next(stream,None)
                if item is None:
                    break
                result[item] = None
    if tuple(limits)!=(100,0,0,0):
        active = [s for s,n in zip(streams,limits) if n]
        while active and len(result)<budget:
            remaining = []
            for stream in active:
                for item in stream:
                    if item not in result:
                        result[item] = None
                        remaining.append(stream)
                        break
                if len(result)==budget:
                    break
            active = remaining
    append_unique(result,fallback,budget,budget)
    return list(result)


def rrf(sources, weights, k, fallback, guarantee=False, budget=100):
    scores = {}
    for items,weight in zip(sources,weights,strict=True):
        for rank,item in enumerate(items[:100],1):
            scores[item] = scores.get(item,0.)+weight/(k+rank)
    ordered = sorted(scores,key=lambda item:(-scores[item],item))
    return cascade(sources[0][:10] if guarantee else (),ordered,fallback,budget=budget)


def reorder(items, history72):
    chosen = set(items)
    return cascade((item for item in history72 if item in chosen),items,budget=len(items))
