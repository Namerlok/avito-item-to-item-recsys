from math import log2

import pytest

from recsys.metrics import score_query


@pytest.mark.parametrize("items, targets, ndcg, recall, hit", [
    ([-5], {-5}, 1, 1, 1),
    ([-7, -5], {-5}, 1/log2(3), 1, 1),
    ([1, 2, 3], {1, 3}, (1+1/log2(4))/(1+1/log2(3)), 1, 1),
    ([1], {2}, 0, 0, 0),
    ([], {1}, 0, 0, 0),
    ([1], set(), 0, 0, 0),
    ([1], {1, 2}, 1/(1+1/log2(3)), .5, 1),
])
def test_query_metrics(items, targets, ndcg, recall, hit):
    result = score_query(items, targets)
    assert result["ndcg"] == pytest.approx(ndcg)
    assert result["recall_top"] == result["recall_candidates"] == recall
    assert result["hit_top"] == result["hit_candidates"] == hit


def test_idcg_uses_all_labels_and_is_capped_at_ten():
    targets = set(range(20))
    ideal = sum(1/log2(i+1) for i in range(1,11))
    result = score_query([1], targets)
    assert result["ndcg"] == pytest.approx(1/ideal)
    assert result["oracle"] == pytest.approx(1/ideal)
    assert score_query(list(range(10)), targets)["ndcg"] == 1
    assert score_query(list(range(10)), targets)["recall_top"] == .5


def test_oracle_moves_candidate_from_rank_eleven():
    result = score_query(list(range(11)), {10, -1})
    assert result["ndcg"] == result["hit_top"] == 0
    assert result["first_hit"] == 11 and result["hit_candidates"] == 1
    assert result["recall_candidates"] == .5
    assert result["oracle"] == pytest.approx(1/(1+1/log2(3)))


@pytest.mark.parametrize("items", [[1,1], [None], list(range(101))])
def test_invalid_lists(items):
    with pytest.raises(ValueError):
        score_query(items, {1})
