import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.paths import ROOT
from src.pipeline import SPECS
from scripts.pack_submission import HEADER, align_predictions, pack_submission


def synthetic_day(day, labeled):
    rng = np.random.default_rng(42 + day)
    rows = []
    for group in range(24):
        for item in range(8):
            target = 0 if group % 6 == 0 else (3 if item == 0 else 1 if item == 1 else 0)
            row = dict(search_id=f'{day:02}-{group:03}', item_id=f'{item:03}', day=day,
                       query='phone 15', title='phone 15' if item < 2 else f'phone {item}',
                       category=1 + group % 3, location_id=1 + group % 2,
                       price=float(100 + item * 10 + rng.integers(10)), item_age_days=float(1 + item),
                       pctr=float(.1 + .03 * (7-item) + rng.uniform(0,.1)),
                       user_known=1, user_history_present=1, user_views_7d=8,
                       user_item_views_7d=item % 2, user_logcat_views_7d=4,
                       user_logcat_view_share_7d=.5,
                       user_item_hours_since_view=4. if item % 2 else np.nan,
                       user_logcat_hours_since_view=3., user_logcat_median_view_price_7d=120.,
                       price_vs_user_logcat_median_7d=(100+item*10)/120.)
            if labeled:
                row['target'] = target
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.mark.integration
def test_full_pipeline(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    train = pd.concat([synthetic_day(d, True) for d in range(5)], ignore_index=True)
    test = pd.concat([synthetic_day(d, False) for d in range(8,13)], ignore_index=True)
    train.to_csv(data/'train.csv.gz', index=False)
    test.to_csv(data/'test.csv.gz', index=False)
    keys = test[['search_id','item_id']]
    keys.assign(score=0.).to_csv(data/'sample_submission.csv', index=False)
    out = tmp_path / 'results'
    proc = subprocess.run([sys.executable,'-X','utf8','-u',str(ROOT/'run_final.py'),
                           '--data',str(data),'--out',str(out),'--device','cpu',
                           '--threads','2','--iter-scale','0.005','--no-lemma'],
                          cwd=ROOT, capture_output=True, encoding='utf-8', errors='replace', timeout=300)
    assert proc.returncode == 0, proc.stdout + '\n' + proc.stderr
    runs = list(out.iterdir())
    assert len(runs) == 1
    run = runs[0]
    metrics = pd.read_csv(run/'metrics.csv')
    for fold in ('d2','d3','d4'):
        m = metrics[metrics.fold == fold]
        assert set(SPECS) <= set(m.model)
        assert np.isfinite(m.ndcg10).all()
        assert m.ndcg10.between(0,1).all()
    weights = json.loads((run/'ensemble.json').read_text(encoding='utf-8'))['weights']
    assert np.isclose(sum(weights.values()),1.)
    assert all(v >= 0 for v in weights.values())
    pred = pd.read_csv(run/'submission_final_pro.csv', dtype={'search_id':str,'item_id':str})
    assert len(pred) == len(test)
    aligned = align_predictions(keys,pred)
    assert np.isfinite(aligned.score).all()
    packed = (run/'submission-final-pro-top10.txt').read_text(encoding='ascii')
    assert packed.startswith(HEADER+'\n')
    assert packed == pack_submission(aligned)
