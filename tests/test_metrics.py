import numpy as np
import pandas as pd
from src.metrics import evaluate, gain_target, ordered, ndcg_at_k, group_rank_norm, labels


def candidates():
    return ordered(pd.DataFrame({'search_id':['a','a','a','b','b'], 'item_id':['a','b','c','a','b'], 'target':[0,3,1,0,0]}))


def test_perfect_ranking():
    f = candidates()
    assert np.isclose(evaluate(f, f.target.to_numpy()), 1.0)


def test_constant_tie_break():
    f = candidates()
    expected = (3/np.log2(3)+1/np.log2(4))/(3+1/np.log2(3))
    assert np.isclose(evaluate(f, np.zeros(len(f))), expected)
    assert np.isclose(ndcg_at_k(f.target.to_numpy(), np.zeros(len(f)), f.search_id.to_numpy(), f.item_id.to_numpy()), expected)


def test_gain_normalization():
    f = candidates()
    assert np.allclose(gain_target(f), f.target.to_numpy()/(3+1/np.log2(3)))


def test_zero_action_groups():
    f = candidates().query("search_id == 'b'")
    assert evaluate(f, np.zeros(len(f))) == 0.0


def test_cutoff():
    f = pd.DataFrame({'search_id':['a']*11,'item_id':[f'{i:02}' for i in range(11)],'target':[0]*10+[3]})
    assert evaluate(f, np.zeros(11)) == 0.0


def test_label_mapping():
    assert labels(pd.DataFrame({'target':[0,1,3]})).tolist() == [0,1,2]


def test_group_rank_ties():
    assert np.allclose(group_rank_norm([1,1,2,3], ['a','a','b','b']), [.75,.75,.5,1.])


def test_reference_and_fast_metric_agree():
    f = candidates()
    score = np.array([.8,.1,.7,.5,.5])
    assert np.isclose(evaluate(f, score), ndcg_at_k(f.target.to_numpy(), score, f.search_id.to_numpy(), f.item_id.to_numpy()))
