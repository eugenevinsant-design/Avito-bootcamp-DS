"""Historical V4: group context, normalized-gain regression and rank blending on the original V3 temporal split."""
import argparse
import gc
import subprocess
import sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from src.metrics import KEY, ordered, group_sizes, labels, rank_metric, evaluate, gain_target
from src.text_features import prepare
from src.context import add_context
from src.paths import DATA_DIR, ARTIFACTS_DIR, PACK_SCRIPT
from experiments.solution_v3_text import fit


def fit_reg(train,cols,args,valid=None,iterations=None):
    positive=train.groupby('search_id',sort=False).target.transform('max').gt(0)
    train=train.loc[positive]
    model=lgb.LGBMRegressor(objective='regression',metric='None',learning_rate=.03,
                            n_estimators=iterations or args.max_iters,num_leaves=63,
                            min_child_samples=50,subsample=.8,subsample_freq=1,
                            colsample_bytree=.8,reg_alpha=.5,reg_lambda=1.,
                            random_state=42,n_jobs=args.threads,verbosity=-1)
    kw={}
    if valid is not None:
        v_labels,v_groups=labels(valid),group_sizes(valid)
        def metric(y_true,y_pred):
            return rank_metric(v_labels,y_pred,group=v_groups)
        kw=dict(eval_set=[(valid[cols],gain_target(valid))],eval_metric=metric,
                callbacks=[lgb.early_stopping(80,verbose=False),lgb.log_evaluation(50)])
    model.fit(train[cols],gain_target(train),**kw)
    return model


def norm(pred,df):
    return pd.Series(pred).groupby(df.search_id.to_numpy(),sort=False).rank(pct=True,method='average').to_numpy()


def blend(preds,df,weights):
    return sum(w*norm(s,df) for w,s in zip(weights,preds) if w>0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA_DIR)
    p.add_argument('--out',type=Path,default=ARTIFACTS_DIR/'v4')
    p.add_argument('--sample-groups',type=int,default=0)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-iters',type=int,default=1000)
    p.add_argument('--submit',action='store_true')
    args=p.parse_args()
    if args.sample_groups<0 or min(args.threads,args.max_iters)<1:
        p.error('invalid parameters')
    if args.sample_groups and args.submit:
        p.error('--submit requires full data')
    data=args.data.resolve()
    result_dir=args.out.resolve()
    result_dir.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(data/'train.csv.gz',dtype={c:str for c in KEY},encoding='utf-8')
    if raw.groupby('search_id').day.nunique().max()!=1:
        raise ValueError('Search group spans multiple days')
    if args.sample_groups:
        rng=np.random.default_rng(42)
        ids=[]
        for _,d in raw.groupby('day'):
            u=d.search_id.unique()
            ids.extend(rng.choice(u,min(len(u),args.sample_groups),replace=False))
        raw=raw[raw.search_id.isin(ids)].copy()
    train,_,v3cols=prepare(raw)
    del raw
    cols=add_context(train,v3cols)
    print(f'V3: {len(v3cols)}; V4: {len(cols)} features',flush=True)
    a,b,c=[ordered(x) for x in (train[train.day<=2],train[train.day==3],train[train.day==4])]
    if any(x.empty for x in (a,b,c)):
        raise ValueError('Expected days 0-4')
    ab=ordered(pd.concat([a,b],ignore_index=True))
    specs=[('v3',fit,v3cols),('context_ranker',fit,cols),('gain_regressor',fit_reg,cols)]
    tune,hold,iters=[],[],[]
    print(f'Day 4 pCTR: {evaluate(c,c.pctr.to_numpy()):.6f}')
    for name,trainer,fcols in specs:
        m=trainer(a,fcols,args,valid=b)
        n=int(m.best_iteration_ or args.max_iters)
        iters.append(n)
        tune.append(m.predict(b[fcols]))
        print(f'{name} day 3: {evaluate(b,tune[-1]):.6f}, iterations={n}')
        del m
        m=trainer(ab,fcols,args,iterations=n)
        hold.append(m.predict(c[fcols]))
        print(f'{name} day 4: {evaluate(c,hold[-1]):.6f}',flush=True)
        pd.DataFrame({'feature':fcols,'gain':m.booster_.feature_importance(importance_type='gain')}).sort_values('gain',ascending=False).to_csv(result_dir/f'v4_importance_{name}.csv',index=False)
        del m
    tune.append(b.pctr.to_numpy())
    hold.append(c.pctr.to_numpy())
    tn=[norm(x,b) for x in tune]
    hn=[norm(x,c) for x in hold]
    best=(-np.inf,None)
    for i in range(5):
        for j in range(5-i):
            for k in range(5-i-j):
                w=np.array([i,j,k,4-i-j-k])/4
                s=evaluate(b,sum(v*x for v,x in zip(w,tn)))
                if s>best[0]: best=(s,w)
    weights=best[1]
    score=sum(w*x for w,x in zip(weights,hn))
    print(f'Blend weights (v3, context, gain, pCTR): {weights}')
    print(f'Blend day 3: {best[0]:.6f}')
    print(f'Blend day 4: {evaluate(c,score):.6f}')
    out=c[KEY+['day','target']].copy()
    for name,pred in zip(['v3','context_ranker','gain_regressor','pctr'],hold): out[name]=pred
    out['blend']=score
    out.to_csv(result_dir/'v4_day4_predictions.csv.gz',index=False)
    if args.submit:
        del a,b,c,ab,out,tune,hold,tn,hn
        gc.collect()
        test,_,testcols=prepare(pd.read_csv(data/'test.csv.gz',dtype={c:str for c in KEY},encoding='utf-8'))
        add_context(test,testcols)
        scores=[]
        for (name,trainer,fcols),n,w in zip(specs,iters,weights):
            if w>0:
                m=trainer(train,fcols,args,iterations=n)
                scores.append(m.predict(test[fcols]))
                del m
            else: scores.append(None)
        scores.append(test.pctr.to_numpy())
        out=test[KEY].copy()
        out['score']=blend(scores,test,weights)
        csv=result_dir/'submission_v4.csv'
        packed=result_dir/'submission-v4-top10.txt'
        out.to_csv(csv,index=False)
        packed.unlink(missing_ok=True)
        subprocess.run([sys.executable,str(PACK_SCRIPT),str(csv),'--candidates',str(data/'test.csv.gz'),'--output',str(packed)],check=True)


if __name__ == '__main__':
    main()
