"""Historical V2: grouped cross-validation, LightGBM LambdaRank, three-seed bagging and pCTR blending. Run with python -m experiments.solution_v2_ranker. Not the FINAL PRO temporal protocol."""
import argparse
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from src.metrics import KEY, ndcg_at_k, group_rank_norm
from src.text_features import make_features
from src.paths import DATA_DIR, ARTIFACTS_DIR, PACK_SCRIPT

RANDOM_STATE = 42
N_FOLDS = 5
SEEDS = [42, 7, 2024]
LABEL_MAP = {0: 0, 1: 1, 3: 2}


def sort_by_group(df, group_col='search_id'):
    return df.sort_values(group_col, kind='mergesort').reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DATA_DIR)
    p.add_argument('--out', type=Path, default=ARTIFACTS_DIR/'v2')
    p.add_argument('--max-iters', type=int, default=5000)
    p.add_argument('--threads', type=int, default=-1)
    args = p.parse_args()
    if args.max_iters < 1 or args.threads == 0 or args.threads < -1:
        p.error('invalid training parameters')
    data = args.data.resolve()
    result_dir = args.out.resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    dtype = {c: str for c in KEY}
    print('Loading data...', flush=True)
    train = pd.read_csv(data/'train.csv.gz', dtype=dtype)
    test = pd.read_csv(data/'test.csv.gz', dtype=dtype)
    submission = pd.read_csv(data/'sample_submission.csv', dtype=dtype)
    print(f'Train: {train.shape}, Test: {test.shape}, Submission: {submission.shape}')
    train = make_features(train)
    test = make_features(test)
    drop_cols = set(KEY + ['day', 'target', 'query', 'title'])
    feature_cols = [c for c in train.columns if c not in drop_cols]
    for c in ['category', 'location_id']:
        train[c] = train[c].astype('category')
        test[c] = test[c].astype('category')
    train_sorted = sort_by_group(train)
    test_sorted = sort_by_group(test)
    y = train_sorted.target.to_numpy(dtype=np.int32)
    groups = train_sorted.search_id.to_numpy()
    item_ids = train_sorted.item_id.to_numpy()
    X = train_sorted[feature_cols]
    X_test = test_sorted[feature_cols]
    test_search_ids = test_sorted.search_id.to_numpy()
    test_item_ids = test_sorted.item_id.to_numpy()
    test_pctr = test_sorted.pctr.to_numpy(float)
    params = dict(objective='lambdarank', metric='ndcg', eval_at=[10], label_gain=[0,1,3],
                  boosting_type='gbdt', n_estimators=args.max_iters, learning_rate=.02,
                  num_leaves=63, min_child_samples=50, subsample=.8, subsample_freq=1,
                  colsample_bytree=.8, reg_alpha=.5, reg_lambda=1., verbose=-1, n_jobs=args.threads)
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof_preds = np.zeros(len(train_sorted))
    test_preds = np.zeros(len(test_sorted))
    fold_ndcgs, best_iters = [], []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X,y,groups=groups)):
        tr = train_sorted.iloc[tr_idx].sort_values('search_id',kind='mergesort')
        va = train_sorted.iloc[va_idx].sort_values('search_id',kind='mergesort')
        y_tr = tr.target.map(LABEL_MAP).to_numpy(np.int32)
        y_va = va.target.map(LABEL_MAP).to_numpy(np.int32)
        g_tr = tr.groupby('search_id',sort=False).size().to_numpy()
        g_va = va.groupby('search_id',sort=False).size().to_numpy()
        bag = np.zeros(len(va))
        test_bag = np.zeros(len(test_sorted))
        for seed in SEEDS:
            model = lgb.LGBMRanker(**params,random_state=seed)
            model.fit(tr[feature_cols],y_tr,group=g_tr,eval_set=[(va[feature_cols],y_va)],
                      eval_group=[g_va],eval_at=[10],callbacks=[lgb.early_stopping(200,verbose=False),lgb.log_evaluation(0)])
            best_iters.append(int(model.best_iteration_ or args.max_iters))
            bag += model.predict(va[feature_cols])/len(SEEDS)
            test_bag += model.predict(X_test)/len(SEEDS)
        oof_preds[va.index.to_numpy()] = bag
        test_preds += test_bag/N_FOLDS
        score = ndcg_at_k(va.target.to_numpy(float),bag,va.search_id.to_numpy(),va.item_id.to_numpy(),k=10)
        fold_ndcgs.append(score)
        print(f'Fold {fold}: NDCG@10 = {score:.6f}',flush=True)
    rn = group_rank_norm(oof_preds,groups)
    pn = group_rank_norm(train_sorted.pctr.to_numpy(float),groups)
    y_orig = train_sorted.target.to_numpy(float)
    print(f'Fold mean: {np.mean(fold_ndcgs):.6f}')
    print(f'Pooled ranker: {ndcg_at_k(y_orig,oof_preds,groups,item_ids):.6f}')
    print(f'Pooled pCTR: {ndcg_at_k(y_orig,train_sorted.pctr.to_numpy(float),groups,item_ids):.6f}')
    best_w, best_score = 0., -np.inf
    for w in [0.,.25,.5,.6,.7,.8,.9,1.]:
        score = ndcg_at_k(y_orig,w*rn+(1-w)*pn,groups,item_ids)
        print(f'Blend {w:.2f}: {score:.6f}')
        if score > best_score:
            best_w,best_score = w,score
    print(f'Best blend: {best_w:.2f}, OOF NDCG={best_score:.6f}; iterations={sorted(set(best_iters))}')
    scores = best_w*group_rank_norm(test_preds,test_search_ids)+(1-best_w)*group_rank_norm(test_pctr,test_search_ids)
    pred = pd.DataFrame({'search_id':test_search_ids,'item_id':test_item_ids,'score':scores})
    out = submission[KEY].merge(pred,on=KEY,how='left',validate='one_to_one')
    if len(out)!=len(pred) or not np.isfinite(out.score).all():
        raise ValueError('Submission alignment')
    out['score'] = out.score.round(6)
    csv = result_dir/'submission_v2.csv'
    packed = result_dir/'submission-v2-top10.txt'
    out.to_csv(csv,index=False)
    packed.unlink(missing_ok=True)
    subprocess.run([sys.executable,str(PACK_SCRIPT),str(csv),'--candidates',str(data/'test.csv.gz'),'--output',str(packed)],check=True)
    print(f'Done: {packed}')


if __name__ == '__main__':
    main()
