import base64
import zlib
import numpy as np
import pandas as pd
import pytest
from scripts.pack_submission import align_predictions, pack_submission, HEADER, index_format


def candidates():
    return pd.DataFrame({'search_id':['s']*12,'item_id':[f'{i:02}' for i in range(12)]})


def test_top10_and_ties():
    keys = candidates()
    pred = keys.assign(score=0.0).iloc[::-1]
    result = pack_submission(align_predictions(keys,pred))
    header, fingerprint, payload = result.splitlines()
    assert header == HEADER
    assert len(fingerprint) == 64
    assert list(np.frombuffer(zlib.decompress(base64.b64decode(payload)),dtype=np.uint8)) == list(range(10))


@pytest.mark.parametrize('bad_score',[np.nan,np.inf,-np.inf])
def test_invalid_scores(bad_score):
    keys = candidates()
    with pytest.raises(ValueError):
        align_predictions(keys,keys.assign(score=bad_score))


def test_missing_candidates():
    keys = candidates()
    with pytest.raises(ValueError):
        align_predictions(keys,keys.iloc[:-1].assign(score=0.0))


def test_duplicate_candidates():
    keys = candidates()
    pred = pd.concat([keys.iloc[:-1],keys.iloc[:1]]).assign(score=0.0)
    with pytest.raises(ValueError):
        align_predictions(keys,pred)


def test_index_width():
    assert index_format(256) == 'B'
    assert index_format(257) == 'H'
    assert index_format(65536) == 'H'
    assert index_format(65537) == 'I'
