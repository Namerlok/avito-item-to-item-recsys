import numpy as np
import pytest

from recsys.ensemble import combine, grid, order_by_score, ranks, softmax, standardize


def test_standardization_excludes_padding_and_other_queries():
    z = standardize([[1, 3, np.nan], [20, 20, 20], [3, np.nan, np.nan]])
    assert z.dtype == np.float64
    np.testing.assert_allclose(z, [[-1, 1, np.nan], [0, 0, 0], [0, np.nan, np.nan]])
    probabilities = softmax(z, 0.5)
    np.testing.assert_allclose(np.nansum(probabilities, axis=1), 1)
    np.testing.assert_allclose(probabilities[1], 1/3)
    assert probabilities[2,0] == 1
    np.testing.assert_allclose(softmax(np.array([[10000.,9999.]]),1),
                               [[1/(1+np.exp(-1)),1/(1+np.exp(1))]])


def test_weighted_scores_and_one_based_ranks():
    left = ranks(np.array([[1,2,0]]))
    right = ranks(np.array([[0,1,2]]))
    np.testing.assert_array_equal(left, [[3,1,2]])
    for method in ("softmax","z"):
        np.testing.assert_allclose(combine(method,.4,left,right),.4*left+.6*right)
    np.testing.assert_allclose(combine("rank",.4,left,right),-(.4*left+.6*right))
    np.testing.assert_allclose(combine("rrf",.4,left,right,30),.4/(30+left)+.6/(30+right))


def test_equal_scores_use_hybrid_order_except_single_models():
    raw = [np.array([[2.,2.,2.,np.nan]]),np.array([[1.,1.,1.,np.nan]])]
    orders = [np.array([[2,1,0,3]]),np.array([[1,0,2,3]])]
    outputs = list(grid(raw,orders))
    assert len(outputs)==45
    np.testing.assert_array_equal(outputs[0][-1], orders[1])
    np.testing.assert_array_equal(outputs[10][-1], orders[0])
    for family,alpha,_,order in outputs:
        if family in ("softmax","z") and 0<alpha<1:
            np.testing.assert_array_equal(order, [[0,1,2,3]])


@pytest.mark.parametrize("method", ["rank","rrf"])
def test_rank_ties_follow_original_order(method):
    a,b = np.array([[2.,1.]]),np.array([[1.,2.]])
    scores = combine(method,.5,a,b,60)
    np.testing.assert_array_equal(order_by_score(scores,np.ones_like(a,dtype=bool)),[[0,1]])


def test_all_permutations_preserve_short_full_and_singleton_lists():
    rng = np.random.default_rng(42)
    sizes = [1,3,7,10,99,100]
    valid = np.arange(100)[None,:] < np.array(sizes)[:,None]
    raw = [np.where(valid,rng.normal(size=valid.shape),np.nan) for _ in range(2)]
    orders = [order_by_score(x,valid) for x in raw]
    first = list(grid(raw,orders))
    assert len(set((m,a,k) for m,a,k,_ in first))==45
    for (_,_,_,out),(_,_,_,repeat) in zip(first,grid(raw,orders),strict=True):
        np.testing.assert_array_equal(out,repeat)
        for row,n in zip(out,sizes):
            np.testing.assert_array_equal(np.sort(row[:n]),np.arange(n))


def test_nonfinite_score_rejected():
    with pytest.raises(ValueError):
        order_by_score(np.array([[np.inf]]),np.array([[True]]))
