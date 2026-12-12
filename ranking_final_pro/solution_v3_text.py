"""V3 experiment: isolate the value of text in a temporal validation.
Requires solution_v2_ranker.py in the same folder, pandas, numpy, sklearn, lightgbm.
Run: python -u solution_v3_text.py [--submit] [--sample-groups 1000]
"""
import argparse
import re
import subprocess
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from solution_v2_ranker import make_features

KEY = ['search_id', 'item_id']
DROP = set(KEY + ['day', 'target', 'query', 'title'])
# Avoid across-search, same-day aggregate features in the temporal experiment.
DROP.update(['cat_mean_price', 'cat_mean_pctr', 'loc_mean_price', 'loc_mean_pctr'])
TOKEN = re.compile(r'[^\W_]+', re.UNICODE)
NUM = re.compile(r'\d+')
TEXT_NAMES = ['word_jaccard', 'query_coverage', 'title_coverage', 'exact_text',
              'query_phrase', 'numeric_coverage', 'query_words', 'title_words',
              'prefix_coverage']


def normalize(x):
    s = unicodedata.normalize('NFKC', str(x)).casefold().replace('ё', 'е')
    if s.strip() in ('[скрыто]', ''):
        return ''
    return ' '.join(TOKEN.findall(s))


@lru_cache(maxsize=100000)
def query_info(q):
    words = frozenset(q.split())
    return words, frozenset(NUM.findall(q)), frozenset(w[:4] for w in words if len(w) >= 4)


def lexical(q, t):
    a, an, ap = query_info(q)
    b = set(t.split())
    bn = set(NUM.findall(t))
    bp = {w[:4] for w in b if len(w) >= 4}
    common = len(a & b)
    return (common / max(1, len(a | b)), common / max(1, len(a)),
            common / max(1, len(b)), float(bool(q) and q == t),
            float(bool(q) and (' ' + q + ' ') in (' ' + t + ' ')),
            len(an & bn) / max(1, len(an)), len(a), len(b),
            len(ap & bp) / max(1, len(ap)))


def add_text(out, raw, batch=40000):
    n = len(raw)
    vals = np.empty((n, len(TEXT_NAMES) + 2), dtype=np.float32)
    vecs = [HashingVectorizer(analyzer='word', token_pattern=r'(?u)\b\w+\b',
                              ngram_range=(1, 2), n_features=2**20,
                              alternate_sign=False, dtype=np.float32, norm='l2'),
            HashingVectorizer(analyzer='char', ngram_range=(3, 5), n_features=2**20,
                              alternate_sign=False, dtype=np.float32, norm='l2')]
    for start in range(0, n, batch):
        end = min(start + batch, n)
        q = [normalize(x) for x in raw['query'].iloc[start:end].fillna('')]
        t = [normalize(x) for x in raw['title'].iloc[start:end].fillna('')]
        vals[start:end, :len(TEXT_NAMES)] = np.asarray([lexical(a,b) for a,b in zip(q,t)], dtype=np.float32)
        for j, v in enumerate(vecs):
            x, y = v.transform(q), v.transform(t)
            vals[start:end, len(TEXT_NAMES)+j] = np.asarray(x.multiply(y).sum(axis=1)).ravel()
    names = TEXT_NAMES + ['word_hash_cosine', 'char_hash_cosine']
    for j, name in enumerate(names):
        out[name] = vals[:, j]
    for name in ['query_coverage', 'word_hash_cosine', 'char_hash_cosine', 'word_jaccard']:
        g = out.groupby('search_id', sort=False)[name]
        out[name + '_rank'] = g.rank(pct=True, method='average').astype('float32')
        out[name + '_gap'] = (g.transform('max') - out[name]).astype('float32')
    return out


def prepare(raw):
    raw = raw.sort_values(KEY, kind='stable').reset_index(drop=True)
    out = make_features(raw)
    base = [c for c in out.columns if c not in DROP]
    add_text(out, raw)
    full = [c for c in out.columns if c not in DROP]
    out = out[KEY + ['day'] + (['target'] if 'target' in out else []) + full].copy()
    for c in full:
        if c in ('category', 'location_id'):
            out[c] = out[c].astype('category')
        else:
            out[c] = out[c].astype('float32')
    return out, base, full


def group_sizes(df):
    return df.groupby('search_id', sort=False).size().to_numpy(dtype=np.int32)


def rank_metric(y_true, y_pred, weight=None, group=None):
    # Labels in LightGBM are 0,1,2; original gains are 0,1,3.
    y = np.array([0., 1., 3.])[np.asarray(y_true, dtype=np.int32)]
    sizes = np.asarray(group, dtype=np.int64)
    gid = np.repeat(np.arange(len(sizes)), sizes)
    start = np.r_[0, np.cumsum(sizes)[:-1]]
    pos = np.arange(len(y)) - start[gid] + 1
    discount = np.where(pos <= 10, 1 / np.log2(pos + 1), 0.)
    # Rows are sorted by item_id within each search, so index breaks score ties.
    order = np.lexsort((np.arange(len(y)), -np.asarray(y_pred), gid))
    ideal = np.lexsort((np.arange(len(y)), -y, gid))
    dcg = np.bincount(gid, weights=y[order] * discount, minlength=len(sizes))
    idcg = np.bincount(gid, weights=y[ideal] * discount, minlength=len(sizes))
    good = idcg > 0
    score = float(np.mean(dcg[good] / idcg[good])) if good.any() else 0.
    return 'ndcg_action10', score, True


def labels(df):
    return df['target'].map({0:0, 1:1, 3:2}).to_numpy(dtype=np.int32)


def fit(train, cols, args, valid=None, iterations=None):
    model = lgb.LGBMRanker(objective='lambdarank', metric='None', label_gain=[0,1,3],
                           lambdarank_truncation_level=13, learning_rate=.03,
                           n_estimators=iterations or args.max_iters, num_leaves=63,
                           min_child_samples=50, subsample=.8, subsample_freq=1,
                           colsample_bytree=.8, reg_alpha=.5, reg_lambda=1.,
                           random_state=42, n_jobs=args.threads, verbosity=-1)
    kw = {}
    if valid is not None:
        kw = dict(eval_set=[(valid[cols], labels(valid))], eval_group=[group_sizes(valid)],
                  eval_metric=rank_metric, callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(50)])
    model.fit(train[cols], labels(train), group=group_sizes(train), **kw)
    return model


def evaluate(df, preds):
    return rank_metric(labels(df), preds, group=group_sizes(df))[1]


def ordered(df):
    return df.sort_values(KEY, kind='stable').reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submit', action='store_true')
    p.add_argument('--sample-groups', type=int, default=0, help='sample complete groups per day for a smoke run')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--max-iters', type=int, default=1500)
    args = p.parse_args()
    if args.sample_groups and args.submit:
        p.error('--submit requires full data')
    raw = pd.read_csv('train.csv.gz', dtype={c:str for c in KEY}, encoding='utf-8')
    if raw.groupby('search_id')['day'].nunique().max() != 1:
        raise ValueError('A search group spans multiple days; inspect temporal split.')
    if args.sample_groups:
        rng = np.random.default_rng(42)
        chosen = []
        for _, day in raw.groupby('day'):
            ids = day.search_id.unique()
            chosen.extend(rng.choice(ids, min(len(ids), args.sample_groups), replace=False))
        raw = raw[raw.search_id.isin(chosen)].copy()
    print('Preparing text + baseline features...', flush=True)
    train, base, full = prepare(raw)
    del raw
    a, b, c = [ordered(x) for x in (train[train.day <= 2], train[train.day == 3], train[train.day == 4])]
    if any(x.empty for x in (a,b,c)):
        raise ValueError('Expected training days 0-4')
    print(f'Baseline: {len(base)} features; V3 text: {len(full)} features', flush=True)
    print(f'Day 4 pCTR NDCG@10: {evaluate(c,c.pctr.to_numpy()):.6f}')
    results = []
    preds = c[KEY + ['day','target']].copy()
    for name, cols in [('baseline',base),('text',full)]:
        print(f'\n{name}: tune iterations on day 3', flush=True)
        m = fit(a, cols, args, valid=b)
        best = int(m.best_iteration_ or args.max_iters)
        print(f'{name}: refit days 0-3, iterations={best}', flush=True)
        m = fit(ordered(pd.concat([a,b], ignore_index=True)), cols, args, iterations=best)
        score = m.predict(c[cols])
        preds[name] = score
        value = evaluate(c,score)
        results.append((value,name,cols,best))
        print(f'{name} day 4 NDCG@10 = {value:.6f}', flush=True)
        pd.DataFrame({'feature':cols,'gain':m.booster_.feature_importance(importance_type='gain')}).sort_values('gain',ascending=False).to_csv(f'v3_importance_{name}.csv',index=False)
    preds.to_csv('v3_day4_predictions.csv.gz',index=False)
    print(f'Text lift on day 4: {results[1][0]-results[0][0]:+.6f}')
    winner = max(results,key=lambda x:x[0])
    print(f'Best: {winner[1]} ({winner[0]:.6f})')
    if args.submit:
        _,name,cols,best = winner
        del a,b,c,preds
        test_raw = pd.read_csv('test.csv.gz', dtype={c:str for c in KEY}, encoding='utf-8')
        test, _, _ = prepare(test_raw)
        del test_raw
        m = fit(train,cols,args,iterations=best)
        output = test[KEY].copy()
        output['score'] = m.predict(test[cols])
        output.to_csv('submission_v3.csv',index=False)
        packed = Path('submission-v3-top10.txt')
        packed.unlink(missing_ok=True)
        subprocess.run([sys.executable,'pack_submission.py','submission_v3.csv','--candidates','test.csv.gz','--output',str(packed)],check=True)


if __name__ == '__main__':
    main()
