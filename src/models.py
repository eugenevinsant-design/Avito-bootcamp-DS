"""Ranking models. All supervised fitting receives only permitted training rows."""
import gc
import math
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from src.metrics import KEY, ordered, group_sizes, evaluate
from src.metrics import gain_target

META=set(KEY+['day','target'])

def columns(df): return [c for c in df.columns if c not in META]

def load(paths,days,cols=None,positive_only=False,group_cap=0):
    chunks=[]
    for d in days:
        f=pd.read_pickle(paths[d]); keep=KEY+['day']+(['target'] if 'target' in f else [])
        if positive_only: f=f.loc[f.groupby('search_id',sort=False).target.transform('max').gt(0)]
        if group_cap:
            ids=f.search_id.unique(); cap=math.ceil(group_cap/len(days)); chosen=np.random.default_rng(42+d).choice(ids,min(cap,len(ids)),replace=False); f=f[f.search_id.isin(chosen)]
        if cols is not None: f=f[keep+cols].copy()
        chunks.append(f)
    f=ordered(pd.concat(chunks,ignore_index=True)); del chunks; gc.collect()
    return f

def as_lgb(f,cols,levels):
    x=f[cols].copy()
    for c in levels: x[c]=pd.Categorical(x[c],categories=levels[c])
    return x

def group_weights(tr,va,cols,args):
    # Inductive default: recency weighting. Optional transductive domain classifier
    # sees ONLY covariates of evaluation data, with disjoint held-out train groups.
    rec=np.exp(-.15*(tr.day.max()-tr.day.to_numpy())).astype('float64')
    if not args.allow_unlabeled_domain: return rec/rec.mean()
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    # No target, no day, no IDs. Use group-level covariate summary to weight whole searches.
    use=[c for c in ['pctr','log_price','item_age_days','user_views_7d','user_logcat_views_7d','user_logcat_hours_since_view','group_size','group_pctr_mean','category','location_id','query_words','word_hash_cosine','char_hash_cosine'] if c in cols]
    def summarize(f):
        g=f.groupby('search_id',sort=False); return g[use].mean().join(g[[c for c in ['pctr','log_price'] if c in use]].std().add_suffix('_std'))
    a,b=summarize(tr),summarize(va); X=pd.concat([a,b],ignore_index=True); y=np.r_[np.zeros(len(a),int),np.ones(len(b),int)]
    # Each row is a whole group; class proportions are corrected in density ratio.
    from sklearn.model_selection import StratifiedKFold
    pred=np.zeros(len(X)); folds=StratifiedKFold(3,shuffle=True,random_state=42)
    for i,j in folds.split(X,y):
        m=lgb.LGBMClassifier(n_estimators=100,num_leaves=15,min_child_samples=20,n_jobs=args.threads,verbosity=-1,random_state=42)
        m.fit(X.iloc[i],y[i]); pred[j]=m.predict_proba(X.iloc[j])[:,1]
    p=np.clip(pred[:len(a)],.02,.98); w=np.clip(p/(1-p)*len(a)/len(b),.2,5.)
    mapped=tr.search_id.map(pd.Series(w,index=a.index)).to_numpy()*rec
    mapped/=mapped.mean(); ess=mapped.sum()**2/np.square(mapped).sum()
    print(f'Domain group AUC={roc_auc_score(y,pred):.4f}; effective row sample={ess:,.0f}/{len(tr):,}',flush=True)
    return mapped

def gain_model(tr,va,cols,args,weights=None):
    positive=tr.groupby('search_id',sort=False).target.transform('max').gt(0).to_numpy()
    # Compute gains on intact groups before filtering out all-zero groups.
    z=gain_target(tr)[positive]; t=tr.loc[positive]
    levels={c:pd.Index(t[c].dropna().unique()) for c in ['category','location_id'] if c in cols}
    X=as_lgb(t,cols,levels); Xv=as_lgb(va,cols,levels)
    m=lgb.LGBMRegressor(objective='regression',n_estimators=args.iters,learning_rate=.03,num_leaves=63,min_child_samples=50,
        subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_alpha=.5,reg_lambda=1.,random_state=42,n_jobs=args.threads,verbosity=-1)
    m.fit(X,z,sample_weight=None if weights is None else weights[positive]); pred=m.predict(Xv)
    return pred,pd.DataFrame({'feature':cols,'gain':m.booster_.feature_importance(importance_type='gain')})

def robust_columns(cols):
    # Explicit ablation: preserve group-relative pCTR; drop absolute domain-sensitive signals.
    return [c for c in cols if c not in {'location_id','category','group_pctr_mean','group_pctr_max','group_pctr_std'} and not c.startswith('user_logcat_hours_since_view')]

def cat_model(tr,va,cols,args):
    from catboost import CatBoostRanker,Pool
    mask=tr.groupby('search_id',sort=False).target.transform('max').gt(0); t=tr.loc[mask]
    cats=[c for c in ['category','location_id'] if c in cols]
    def frame(f):
        x=f[cols].copy()
        for c in cats: x[c]=x[c].fillna(-1).astype('int64').astype(str)
        return x
    # PairLogit is a complementary pairwise objective. Normalized gain supplies graded relevance.
    pool=Pool(frame(t),label=gain_target(t),group_id=t.search_id.astype(str).to_numpy(),cat_features=cats)
    m=CatBoostRanker(loss_function='PairLogit',iterations=args.cat_iters,depth=6,learning_rate=.05,random_seed=42,thread_count=args.threads,verbose=False,allow_writing_files=False)
    m.fit(pool); pred=m.predict(Pool(frame(va),group_id=va.search_id.astype(str).to_numpy(),cat_features=cats))
    return pred,None

def device(args):
    import torch
    if args.device=='auto': return 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA not available; use --device cpu')
    return args.device



def transformer_model(tr, va, cols, args):
    from src.transformer import transformer_model as impl
    return impl(tr, va, cols, args)
