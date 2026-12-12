import numpy as np
import pandas as pd
from src.pipeline import FOLDS, SPECS, Metric
from src.metrics import evaluate
from src.paths import ROOT, PACK_SCRIPT, code_fingerprint


def test_temporal_splits():
    for train, valid in FOLDS.values():
        assert max(train) <= min(valid)-2
        assert not set(train).intersection(valid)


def test_model_specs():
    assert len(SPECS) == 9
    assert 'transformer_ref' in SPECS
    assert 'lambda_robust' in SPECS


def test_project_paths():
    assert PACK_SCRIPT.is_file()
    assert (ROOT/'run_final.py').is_file()
    assert 'src/metrics.py' in code_fingerprint()


def test_ensemble_metric():
    f = pd.DataFrame({'search_id':['a','a','a'],'item_id':['1','2','3'],'target':[0,3,1],'pctr':[.8,.2,.3],'model':[.1,.9,.5]})
    m = Metric(f,['pctr','model'])
    assert np.isclose(m.score(np.array([0.,1.])),1.)
    assert np.isclose(m.score(np.array([1.,0.])),evaluate(f,f.pctr.to_numpy()))
