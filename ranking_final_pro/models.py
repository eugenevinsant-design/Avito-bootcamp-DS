"""Ranking models. All supervised fitting receives only permitted training rows."""
import gc
import math
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from solution_v3_text import KEY, ordered, group_sizes, evaluate
from solution_v4_metric import gain_target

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

def transformer_model(tr,va,cols,args):
    import torch
    from torch import nn
    from sklearn.preprocessing import StandardScaler
    torch.manual_seed(42); torch.set_num_threads(args.threads); dev=device(args)
    cols=[c for c in cols if c not in ['category','location_id']]
    # Train-only robust preprocessing: preserve NaN information with mask; no evaluation fitting.
    x=tr[cols].to_numpy(dtype=np.float32,copy=True); v=va[cols].to_numpy(dtype=np.float32,copy=True)
    for a in (x,v): a[~np.isfinite(a)]=np.nan
    mu=np.nanmedian(x,axis=0); mu=np.nan_to_num(mu,nan=0.)
    def filled(a):
        missing=np.isnan(a); a=np.where(missing,mu,a); return a,missing
    x,xm=filled(x); v,vm=filled(v); scaler=StandardScaler().fit(x)
    x=np.concatenate([np.clip(scaler.transform(x),-10,10),xm],axis=1).astype(np.float32)
    v=np.concatenate([np.clip(scaler.transform(v),-10,10),vm],axis=1).astype(np.float32)
    def slices(f):
        sizes=group_sizes(f); starts=np.r_[0,np.cumsum(sizes)]; return [(int(a),int(b)) for a,b in zip(starts[:-1],starts[1:])]
    ts,vs=slices(tr),slices(va); y=gain_target(tr).astype(np.float32); action=tr.target.gt(0).to_numpy(dtype=np.float32)
    class RankNet(nn.Module):
        def __init__(self):
            super().__init__(); self.proj=nn.Sequential(nn.Linear(x.shape[1],args.hidden),nn.LayerNorm(args.hidden),nn.GELU())
            self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(args.hidden,4,args.hidden*4,.1,batch_first=True,norm_first=True),num_layers=2,enable_nested_tensor=False)
            self.rank=nn.Linear(args.hidden,1); self.action=nn.Linear(args.hidden,1)
        def forward(self,z,mask):
            h=self.enc(self.proj(z),src_key_padding_mask=~mask); return self.rank(h).squeeze(-1),self.action(h).squeeze(-1)
    model=RankNet().to(dev); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    def batch(arr,sl,ids,train):
        pairs=[sl[i] for i in ids]; size=max(b-a for a,b in pairs); z=np.zeros((len(pairs),size,arr.shape[1]),np.float32); mask=np.zeros((len(pairs),size),bool); gain=np.zeros(mask.shape,np.float32); ac=gain.copy()
        for i,(a,b) in enumerate(pairs):
            z[i,:b-a]=arr[a:b]; mask[i,:b-a]=True
            if train: gain[i,:b-a]=y[a:b]; ac[i,:b-a]=action[a:b]
        return tuple(torch.from_numpy(t).to(dev) for t in (z,mask,gain,ac)),pairs
    rng=np.random.default_rng(42); indices=np.arange(len(ts))
    if args.neural_groups: indices=rng.choice(indices,min(len(indices),args.neural_groups),replace=False)
    for epoch in range(args.epochs):
        model.train(); losses=[]
        for start in range(0,len(indices),args.group_batch):
            if start==0: rng.shuffle(indices)
            (z,mask,g,a),_=batch(x,ts,indices[start:start+args.group_batch],True); r,ac=model(z,mask)
            logp=torch.log_softmax(r.masked_fill(~mask,-1e9),dim=1); good=g.sum(1)>0
            # Listwise soft targets plus per-candidate binary auxiliary objective.
            rank=-(g*logp).sum(1)[good].mean() if good.any() else r[mask].sum()*0
            aux=nn.functional.binary_cross_entropy_with_logits(ac[mask],a[mask]); loss=rank+.2*aux
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(loss.item())
        print(f'Transformer epoch {epoch+1}: loss={np.mean(losses):.5f}',flush=True)
    model.eval(); pred=np.empty(len(va),np.float32)
    with torch.inference_mode():
        for start in range(0,len(vs),args.group_batch):
            (z,mask,_,_),pairs=batch(v,vs,range(start,min(len(vs),start+args.group_batch)),False); r,_=model(z,mask); r=r.cpu().numpy()
            for i,(a,b) in enumerate(pairs): pred[a:b]=r[i,:b-a]
    return pred,None
