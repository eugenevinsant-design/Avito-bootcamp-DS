"""Historical V3: baseline versus text features. Run with python -m experiments.solution_v3_text. Uses the original V3 temporal protocol, not FINAL PRO."""
import argparse
import subprocess
import sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from src.text_features import prepare
from src.metrics import KEY, group_sizes, rank_metric, labels, evaluate, ordered
from src.paths import DATA_DIR, ARTIFACTS_DIR, PACK_SCRIPT


def fit(train, cols, args, valid=None, iterations=None):
    model = lgb.LGBMRanker(objective='lambdarank', metric='None', label_gain=[0,1,3],
                           lambdarank_truncation_level=13, learning_rate=.03,
                           n_estimators=iterations or args.max_iters, num_leaves=63,
                           min_child_samples=50, subsample=.8, subsample_freq=1,
                           colsample_bytree=.8, reg_alpha=.5, reg_lambda=1.,
                           random_state=42, n_jobs=args.threads, verbosity=-1)
    kw = {}
    if valid is not None:
        kw = dict(eval_set=[(valid[cols],labels(valid))],eval_group=[group_sizes(valid)],
                  eval_metric=rank_metric,callbacks=[lgb.early_stopping(80,verbose=False),lgb.log_evaluation(50)])
    model.fit(train[cols],labels(train),group=group_sizes(train),**kw)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA_DIR)
    p.add_argument('--out',type=Path,default=ARTIFACTS_DIR/'v3')
    p.add_argument('--submit',action='store_true')
    p.add_argument('--sample-groups',type=int,default=0)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-iters',type=int,default=1500)
    args = p.parse_args()
    if args.sample_groups<0 or min(args.threads,args.max_iters)<1:
        p.error('invalid parameters')
    if args.sample_groups and args.submit:
        p.error('--submit requires full data')
    data = args.data.resolve()
    result_dir = args.out.resolve()
    result_dir.mkdir(parents=True,exist_ok=True)
    raw = pd.read_csv(data/'train.csv.gz',dtype={c:str for c in KEY},encoding='utf-8')
    if raw.groupby('search_id').day.nunique().max()!=1:
        raise ValueError('A search group spans multiple days')
    if args.sample_groups:
        rng = np.random.default_rng(42)
        chosen=[]
        for _,day in raw.groupby('day'):
            ids=day.search_id.unique()
            chosen.extend(rng.choice(ids,min(len(ids),args.sample_groups),replace=False))
        raw=raw[raw.search_id.isin(chosen)].copy()
    train,base,full=prepare(raw)
    del raw
    a,b,c=[ordered(x) for x in (train[train.day<=2],train[train.day==3],train[train.day==4])]
    if any(x.empty for x in (a,b,c)):
        raise ValueError('Expected training days 0-4')
    print(f'Baseline: {len(base)} features; V3 text: {len(full)} features',flush=True)
    print(f'Day 4 pCTR NDCG@10: {evaluate(c,c.pctr.to_numpy()):.6f}')
    results=[]
    preds=c[KEY+['day','target']].copy()
    for name,cols in [('baseline',base),('text',full)]:
        m=fit(a,cols,args,valid=b)
        best=int(m.best_iteration_ or args.max_iters)
        m=fit(ordered(pd.concat([a,b],ignore_index=True)),cols,args,iterations=best)
        score=m.predict(c[cols])
        preds[name]=score
        value=evaluate(c,score)
        results.append((value,name,cols,best))
        print(f'{name} day 4 NDCG@10 = {value:.6f}',flush=True)
        pd.DataFrame({'feature':cols,'gain':m.booster_.feature_importance(importance_type='gain')}).sort_values('gain',ascending=False).to_csv(result_dir/f'v3_importance_{name}.csv',index=False)
    preds.to_csv(result_dir/'v3_day4_predictions.csv.gz',index=False)
    print(f'Text lift on day 4: {results[1][0]-results[0][0]:+.6f}')
    winner=max(results,key=lambda x:x[0])
    print(f'Best historical variant: {winner[1]} ({winner[0]:.6f}); day 4 is used for model selection')
    if args.submit:
        _,name,cols,best=winner
        del a,b,c,preds
        test,_,_=prepare(pd.read_csv(data/'test.csv.gz',dtype={c:str for c in KEY},encoding='utf-8'))
        m=fit(train,cols,args,iterations=best)
        output=test[KEY].copy()
        output['score']=m.predict(test[cols])
        csv=result_dir/'submission_v3.csv'
        packed=result_dir/'submission-v3-top10.txt'
        output.to_csv(csv,index=False)
        packed.unlink(missing_ok=True)
        subprocess.run([sys.executable,str(PACK_SCRIPT),str(csv),'--candidates',str(data/'test.csv.gz'),'--output',str(packed)],check=True)


if __name__ == '__main__':
    main()
