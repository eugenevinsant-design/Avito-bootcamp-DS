import numpy as np
import pandas as pd
from src.text_features import normalize, lexical
from src.pro_features import text_values, robust
from src.features import relative, temporal_features


def test_normalization():
    assert normalize(' ЁЛКА, 123! ') == 'елка 123'
    assert normalize('[скрыто]') == ''


def test_exact_lexical_match():
    assert np.allclose(lexical('iphone 15', 'iphone 15'), [1,1,1,1,1,1,2,2,1])


def test_numeric_conflicts():
    f = pd.DataFrame({'search_id':['a','a'],'query':['iphone 15','iphone 15'],'title':['iphone 15','iphone 14']})
    x = text_values(f)
    assert x.di_digit_conflict.tolist() == [0,1]


def test_relative_features():
    f = pd.DataFrame({'search_id':['a','a','b'],'x':[1.,2.,5.]})
    relative(f,['x'])
    assert np.allclose(f.x_group_rank,[.5,1.,1.])
    assert np.allclose(f.x_group_gap,[1.,0.,0.])


def test_robust_ablation():
    cols = ['pctr','pctr_ctx_rank','location_id','user_views_7d','bm25_lemma_hash']
    assert robust(cols,'nohist') == ['pctr_ctx_rank','bm25_lemma_hash']


def test_temporal_encoding_has_no_future_labels(tmp_path):
    for day, y in [(0,3),(1,0),(2,1),(3,0)]:
        f = pd.DataFrame({'search_id':[f'g{day}'],'item_id':['i'],'category':[1],'location_id':[2],'query':['phone'],'price':[100.],'target':[y]})
        f.to_pickle(tmp_path/f'raw{day}.pkl')
    before = temporal_features(tmp_path,2,[0,1,2,3])
    assert np.isclose(before.te_item_id_gain.iloc[0],3.)
    assert np.isclose(before.te_item_id_count.iloc[0],np.log(2))
    for day in (1,2,3):
        p = tmp_path/f'raw{day}.pkl'
        f = pd.read_pickle(p)
        f['target'] = 3
        f.to_pickle(p)
    pd.testing.assert_frame_equal(before,temporal_features(tmp_path,2,[0,1,2,3]))
    assert temporal_features(tmp_path,1,[0,1,2,3]).isna().all().all()
