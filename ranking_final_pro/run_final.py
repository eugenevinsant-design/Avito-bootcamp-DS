"""Data-centric final ranking. Independent results, strict temporal validation, official Stepik packing."""
import argparse, gc, hashlib, json, sys, subprocess
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRanker, CatBoostRegressor, Pool, CatBoostError
from features import raw_days, fold_features, atomic_pickle, atomic_json
from pro_features import extra_day, robust
from solution_v3_text import KEY, ordered, evaluate, group_sizes, labels
from solution_v4_metric import gain_target
from models import load as legacy_load, robust_columns, gain_model, group_weights
from pro_transformer import transformer_model

FOLDS={'d2':([0],[2]),'d3':([0,1],[3]),'d4':([0,1,2],[4]),'test':([0,1,2,3,4],list(range(8,13)))}
SPECS={
 'reference':('pair','base',6,300,0.), # same objective and features as V10
 'v8_ref':('legacy_gain','base',0,208,.15),
 'transformer_ref':('legacy_transformer','base',0,4,0.),
 'cat_full':('pair','full',8,600,0.),
 'cat_robust':('catreg','robust',7,600,.35),
 'cat_nohist':('pair','nohist',7,500,0.),
 'gain_recent':('gain','full',0,450,.35),
 'lambda_robust':('lambda','robust',0,450,0.),
 'actions':('actions','full',0,350,.15),
}
META=set(KEY+['day','target'])

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def log(*x): print(*x,flush=True)

def old_cache(data,source,args):
    if args.sample_groups or args.no_lemma: return None
    old=data/'ultimate_results'/'1cabf0c6b4d6f6ae'
    try:
        m=json.loads((old/'manifest.json').read_text(encoding='utf-8')); settings=m['settings']
        if m['source']!=source or settings['sample_groups']!=0 or settings['no_lemma']: return None
        here=Path(__file__).parent
        for name in ('features.py','solution_v2_ranker.py','solution_v3_text.py','solution_v4_metric.py'):
            if m['code'].get(name)!=sha(here/name): return None
        log('Verified previous feature-cache provenance (source/code/settings). Reading old cache, never writing it.'); return old/'cache'
    except (OSError,ValueError,KeyError): return None

def old_predictions(old,name,fold,args,cache):
    if old is None or args.iter_scale!=1 or fold=='test': return None
    stages={'reference':'v10','v8_ref':'v8','transformer_ref':'v12'}
    if name not in stages: return None
    try:
        m=json.loads((old.parent/'manifest.json').read_text(encoding='utf-8')); settings=m['settings']; here=Path(__file__).parent
        if m['code'].get('run.py')!=sha(here/'legacy_run.py') or m['code'].get('models.py')!=sha(here/'models.py'): return None
        expected={'iters':208,'cat_iters':300,'allow_unlabeled_domain':False,'epochs':4,'hidden':96,'group_batch':32,'neural_groups':20000,'device':'auto','threads':2}
        if any(settings.get(k)!=v for k,v in expected.items()): return None
        b=pd.read_pickle(old.parent/f'{stages[name]}_{fold}.pkl'); raw=pd.read_pickle(cache/f'raw{FOLDS[fold][1][0]}.pkl')
        if not b[KEY].equals(raw[KEY]) or not np.array_equal(b.target.to_numpy(),raw.target.to_numpy()) or not np.isfinite(b.score).all(): return None
        return b
    except (OSError,ValueError,KeyError): return None

def paths_for(cache,old,fold,args):
    td,vd=FOLDS[fold]; ds=td+vd
    if old is not None:
        paths={d:old/f'fold_{fold}'/f'te{d}.pkl' for d in ds}
        if all(p.is_file() for p in paths.values()): return paths
    return fold_features(cache,fold,td,vd,2,not args.no_lemma)

def load_day(paths,extra,d,mode,positive=False):
    f=pd.read_pickle(paths[d]); base=[c for c in f if c not in META]
    if mode!='base':
        e=pd.read_pickle(extra[d]);
        if not f[KEY].equals(e[KEY]): raise ValueError(f'Feature key mismatch day {d}')
        f=pd.concat([f,e.drop(columns=KEY)],axis=1); del e
    cols=[c for c in f if c not in META]
    if mode in ('robust','nohist'): cols=robust(cols,mode)
    if mode!='base': cols=[c for c in cols if c!='pctr_rank_in_group'] # avoid arbitrary tied order
    # Retain pCTR for diagnostics only if not in model feature list.
    keep=KEY+['day']+(['target'] if 'target' in f else [])+list(dict.fromkeys(['pctr']+cols))
    if positive: f=f.loc[f.groupby('search_id',sort=False).target.transform('max').gt(0),keep].copy()
    else: f=f[keep].copy()
    for c in cols:
        if c not in ('category','location_id'): f[c]=f[c].astype('float32')
    return f,cols

def training(paths,extra,days,mode):
    pieces=[]; cols=None
    for d in days:
        f,c=load_day(paths,extra,d,mode,True)
        if cols is not None and cols!=c: raise ValueError('Feature columns differ')
        cols=c; pieces.append(f)
    tr=ordered(pd.concat(pieces,ignore_index=True)); del pieces; gc.collect()
    if not len(tr): raise ValueError('No positive groups in training')
    if set(cols)&META: raise ValueError('Forbidden model input')
    return tr,cols

def cat_frame(f,cols):
    x=f[cols].copy()
    for c in ('category','location_id'):
        if c in cols: x[c]=x[c].fillna(-1).astype('int64').astype(str)
    return x

def lgb_frame(f,cols,levels):
    x=f[cols].copy()
    for c in levels: x[c]=pd.Categorical(x[c],categories=levels[c])
    return x

def fit(name,tr,cols,args,device,model_dir=None):
    kind,mode,depth,iters,decay=SPECS[name]; n=max(1,int(iters*args.iter_scale)); z=gain_target(tr)
    weights=np.exp(-decay*(tr.day.max()-tr.day.to_numpy(float))); weights/=weights.mean()
    if kind in ('pair','catreg'):
        cats=[c for c in ('category','location_id') if c in cols]; x=cat_frame(tr,cols)
        # Reference uses CPU for comparability with old V10. Weighted regression uses per-row weights.
        task='CPU' if name=='reference' else device
        kw=dict(iterations=n,depth=depth,learning_rate=.05 if kind=='pair' else .035,random_seed=42,thread_count=2 if name=='reference' else args.threads,verbose=False,allow_writing_files=False)
        pool=Pool(x,label=z,group_id=tr.search_id.astype(str).to_numpy(),cat_features=cats,**({'weight':weights} if kind=='catreg' else {}))
        def fit_on(task):
            opts=dict(kw,task_type=task)
            if task=='GPU': opts['devices']='0'
            m=CatBoostRanker(loss_function='PairLogit',**opts) if kind=='pair' else CatBoostRegressor(loss_function='RMSE',**opts)
            m.fit(pool); return m
        try: m=fit_on(task)
        except CatBoostError as e:
            if task!='GPU' or args.device=='gpu': raise
            log('GPU failed; auto fallback to CPU:',str(e)[:400]); task='CPU'; m=fit_on(task)
        log(name,'backend',task)
        if model_dir:
            m.save_model(str(model_dir/(name+'.cbm'))); atomic_json({'columns':cols,'categorical':cats,'backend':task},model_dir/f'{name}_schema.json')
        imp=pd.DataFrame({'feature':cols,'gain':m.get_feature_importance(pool,type='PredictionValuesChange')})
        del x,pool
        return lambda f:m.predict(cat_frame(f,cols)),imp
    levels={c:pd.Index(tr[c].dropna().unique()) for c in ('category','location_id') if c in cols}; x=lgb_frame(tr,cols,levels)
    kw=dict(n_estimators=n,learning_rate=.035,num_leaves=63,min_child_samples=50,subsample=.85,subsample_freq=1,colsample_bytree=.85,reg_alpha=.5,reg_lambda=2.,random_state=42,n_jobs=args.threads,verbosity=-1)
    if kind=='legacy_gain':
        m=lgb.LGBMRegressor(objective='regression',n_estimators=n,learning_rate=.03,num_leaves=63,min_child_samples=50,subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_alpha=.5,reg_lambda=1.,random_state=42,n_jobs=2,verbosity=-1); m.fit(x,z,sample_weight=weights); models=[m]; pred=lambda f:m.predict(lgb_frame(f,cols,levels))
    elif kind=='lambda':
        m=lgb.LGBMRanker(objective='lambdarank',label_gain=[0,1,3],lambdarank_truncation_level=13,**kw); m.fit(x,labels(tr),group=group_sizes(tr)); models=[m]
        pred=lambda f:m.predict(lgb_frame(f,cols,levels))
    elif kind=='actions':
        # Separate any-action and conditional contact classifiers, restricted to evaluated population.
        a=tr.target.gt(0).to_numpy(); c=tr.target.eq(3).to_numpy()[a]
        m=lgb.LGBMClassifier(objective='binary',**kw); m.fit(x,a.astype(int),sample_weight=weights)
        if len(np.unique(c))==2:
            m2=lgb.LGBMClassifier(objective='binary',**kw); m2.fit(x.loc[a],c.astype(int),sample_weight=weights[a]); models=[m,m2]
        else: m2=None; models=[m]
        prior=float(c.mean()) if len(c) else 0.
        def pred(f):
            v=lgb_frame(f,cols,levels); pa=m.predict_proba(v)[:,1]; pc=m2.predict_proba(v)[:,1] if m2 is not None else prior; return pa*(1+2*pc)
    else:
        m=lgb.LGBMRegressor(objective='regression',**kw); m.fit(x,z,sample_weight=weights); models=[m]; pred=lambda f:m.predict(lgb_frame(f,cols,levels))
    if model_dir:
        for i,mx in enumerate(models): mx.booster_.save_model(str(model_dir/f'{name}_{i}.txt'))
        atomic_json({'columns':cols,'categorical_levels':{c:list(map(int,v)) for c,v in levels.items()},'contact_prior':prior if kind=='actions' else None},model_dir/f'{name}_schema.json')
    imp=pd.DataFrame({'feature':cols,'gain':models[0].booster_.feature_importance(importance_type='gain')}); del x
    return pred,imp

def run_one(name,fold,paths,extra,out,args,device,old=None,cache=None):
    dest=out/f'{name}_{fold}.pkl'
    if dest.exists(): log('Resume:',dest.name); return
    saved=old_predictions(old,name,fold,args,cache)
    if saved is not None:
        log('Verified legacy predictions:',name,fold); atomic_pickle(saved,dest); return
    td,vd=FOLDS[fold]; mode=SPECS[name][1]
    if name=='transformer_ref':
        # Match the previous V12: sampled complete groups, including no-action searches.
        tr=legacy_load(paths,td,positive_only=False,group_cap=20000); va=legacy_load(paths,vd)
        cols=[c for c in tr if c not in META]
        cfg=SimpleNamespace(threads=2,device='cpu' if args.device=='cpu' else 'auto',hidden=96,epochs=max(1,int(4*args.iter_scale)),group_batch=32,neural_groups=20000)
        model_dir=out/'models' if fold=='test' else None
        if model_dir: model_dir.mkdir(exist_ok=True)
        pred,_=transformer_model(tr,va,cols,cfg,save_path=(model_dir/'transformer_ref.pt' if model_dir else None))
        if not np.isfinite(pred).all(): raise ValueError('Nonfinite predictions')
        r=va[KEY+['day','pctr']+(['target'] if 'target' in va else [])].copy(); r['score']=pred
        if fold!='test': log(name,fold,'NDCG',f'{evaluate(va,pred):.6f}')
        atomic_pickle(r,dest); del tr,va,r; gc.collect(); return
    tr,cols=training(paths,extra,td,mode)
    if name=='v8_ref': cols=robust_columns(cols)
    log(name,fold,'train',len(tr),'features',len(cols)); model_dir=out/'models' if fold=='test' else None
    if model_dir: model_dir.mkdir(exist_ok=True)
    pred,imp=fit(name,tr,cols,args,device,model_dir); del tr; gc.collect(); imp.sort_values('gain',ascending=False).to_csv(out/f'{name}_{fold}_importance.csv',index=False)
    parts=[]
    for d in vd:
        f,c=load_day(paths,extra,d,mode)
        if name=='v8_ref': c=robust_columns(c)
        if cols!=c: raise ValueError('Train/eval feature mismatch')
        if not f[KEY].equals(f[KEY].sort_values(KEY,kind='stable').reset_index(drop=True)): raise ValueError('Unexpected order')
        score=np.asarray(pred(f),dtype=float)
        if not np.isfinite(score).all(): raise ValueError('Nonfinite predictions')
        r=f[KEY+['day','pctr']+(['target'] if 'target' in f else [])].copy(); r['score']=score; parts.append(r)
        if fold!='test': log(name,fold,'NDCG',f'{evaluate(f,score):.6f}')
        del f; gc.collect()
    atomic_pickle(ordered(pd.concat(parts,ignore_index=True)),dest); del pred,parts; gc.collect()

def rank(f,s): return f.groupby('search_id',sort=False)[s].rank(pct=True,method='average').to_numpy(float)

def joined(out,names,fold):
    a=None
    for n in names:
        if n=='pctr': continue
        b=pd.read_pickle(out/f'{n}_{fold}.pkl')
        if a is None: a=b.drop(columns='score').copy(); a['pctr']=rank(b,'pctr')
        elif not a[KEY].equals(b[KEY]) or ('target' in a and not a.target.equals(b.target)): raise ValueError('Prediction alignment mismatch')
        a[n]=rank(b,'score')
    return a

class Metric:
    def __init__(self,f,names):
        self.mat=f[names].to_numpy(float); self.y=f.target.to_numpy(float); sizes=group_sizes(f); self.g=np.repeat(np.arange(len(sizes)),sizes); self.i=np.arange(len(f)); pos=self.i-np.repeat(np.r_[0,np.cumsum(sizes)[:-1]],sizes)+1; self.discount=np.where(pos<=10,1/np.log2(pos+1),0.)
        order=np.lexsort((self.i,-self.y,self.g)); self.idcg=np.bincount(self.g,weights=self.y[order]*self.discount); self.good=self.idcg>0
    def groups(self,w):
        order=np.lexsort((self.i,-(self.mat@w),self.g)); dcg=np.bincount(self.g,weights=self.y[order]*self.discount); return dcg[self.good]/self.idcg[self.good]
    def score(self,w): return float(self.groups(w).mean())

def select(out,names):
    metrics=[Metric(joined(out,names,f),names) for f in ('d2','d3')]
    def score(w):
        v=[m.score(w) for m in metrics]; return np.mean(v)-.10*np.std(v),v
    eye=np.eye(len(names)); candidates=list(eye)
    if {'reference','v8_ref','transformer_ref'}<=set(names):
        old=np.array([{'reference':.5625,'v8_ref':.25,'transformer_ref':.1875}.get(n,0.) for n in names]); candidates.append(old)
        log('Previous ensemble weights, tuning NDCG:',score(old)[1])
    w=max(candidates,key=lambda x:score(x)[0]); best=score(w)[0]
    # Small predeclared greedy grid. Never consult day4 for weight selection.
    for _ in range(2):
        win=w
        for b in eye:
            for alpha in (.25,.5,.75):
                c=(1-alpha)*w+alpha*b; v,_=score(c)
                if v>best+1e-8: best=v; win=c
        if np.array_equal(win,w): break
        w=win
    log('Frozen weights:',dict(zip(names,w.tolist()))); return w,score(w)[1]

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='..'); p.add_argument('--out',default='final_pro_results'); p.add_argument('--sample-groups',type=int,default=0); p.add_argument('--threads',type=int,default=4); p.add_argument('--device',choices=['auto','cpu','gpu'],default='auto'); p.add_argument('--iter-scale',type=float,default=1.); p.add_argument('--no-lemma',action='store_true'); p.add_argument('--validate-only',action='store_true'); p.add_argument('--models',default=','.join(SPECS)); args=p.parse_args()
    if args.sample_groups<0 or args.threads<1 or args.iter_scale<=0: p.error('Invalid settings')
    stages=list(dict.fromkeys(args.models.split(',')))
    if not stages or set(stages)-set(SPECS): p.error('Unknown model')
    data=Path(args.data).resolve(); source={n:sha(data/n) for n in ('train.csv.gz','test.csv.gz')}; here=Path(__file__).parent
    meta={'source':source,'code':{q.name:sha(q) for q in sorted(here.glob('*.py'))},'settings':{k:v for k,v in vars(args).items() if k not in ('data','out','validate_only')}}
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]; out=Path(args.out).resolve()/key; cache=out/'cache'; cache.mkdir(parents=True,exist_ok=True); atomic_json(meta,out/'manifest.json'); log('Run:',out)
    device='CPU'
    if args.device!='cpu':
        from catboost.utils import get_gpu_device_count
        if get_gpu_device_count()>0: device='GPU'
        elif args.device=='gpu': raise RuntimeError('No CatBoost GPU detected')
    log('CatBoost device:',device,'(reference always CPU)')
    submit=not(args.validate_only or args.sample_groups); days=raw_days(data,cache,args.sample_groups,submit); old=old_cache(data,source,args)
    extra={d:extra_day(cache,d,cache/f'raw{d}.pkl') for d in days}
    for fold in ('d2','d3','d4'):
        paths=paths_for(cache,old,fold,args)
        for name in stages: run_one(name,fold,paths,extra,out,args,device,old,cache)
    names=['pctr']+stages; w,tune=select(out,names); rows=[]
    for fold in ('d2','d3','d4'):
        a=joined(out,names,fold); m=Metric(a,names)
        for i,n in enumerate(names): rows.append(dict(fold=fold,model=n,ndcg10=m.score(np.eye(len(names))[i])))
        rows.append(dict(fold=fold,model='FINAL_PRO',ndcg10=m.score(w))); log(fold,'FINAL_PRO',f'{m.score(w):.6f}')
        if fold=='d4':
            a['score']=m.mat@w; atomic_pickle(a,out/'final_d4.pkl')
            if 'reference' in names:
                delta=m.groups(w)-m.groups(np.eye(len(names))[names.index('reference')]); rng=np.random.default_rng(42); boot=[delta[rng.integers(len(delta),size=len(delta))].mean() for _ in range(500)]; log('Day4 delta vs reference:',float(delta.mean()),'bootstrap CI',np.quantile(boot,[.025,.975]).tolist())
            if {'reference','v8_ref','transformer_ref'}<=set(names):
                prev=np.array([{'reference':.5625,'v8_ref':.25,'transformer_ref':.1875}.get(n,0.) for n in names]); log('Day4 previous ensemble:',m.score(prev)); rows.append(dict(fold=fold,model='PREVIOUS_ENSEMBLE',ndcg10=m.score(prev)))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); atomic_json({'weights':dict(zip(names,w.tolist())),'tune_ndcg':tune,'holdout':'day4 previously reused; descriptive only'},out/'ensemble.json')
    if not submit: log('Validation only: no submission produced.'); return
    chosen=[n for n,v in zip(names,w) if n!='pctr' and v>0]
    if chosen:
        paths=paths_for(cache,old,'test',args)
        for n in chosen: run_one(n,'test',paths,extra,out,args,device,old,cache)
        a=joined(out,['pctr']+chosen,'test'); a['score']=sum(v*a[n].to_numpy() for n,v in zip(names,w) if v>0)
    else:
        a=ordered(pd.concat([pd.read_pickle(cache/f'raw{d}.pkl')[KEY+['pctr']] for d in FOLDS['test'][1]],ignore_index=True)); a['score']=rank(a,'pctr')
    sample=pd.read_csv(data/'sample_submission.csv',dtype={c:str for c in KEY}); result=sample[KEY].merge(a[KEY+['score']],on=KEY,how='left',validate='one_to_one')
    if len(result)!=len(a) or not np.isfinite(result.score).all(): raise ValueError('Invalid submission')
    csv=out/'submission_final_pro.csv'; result.to_csv(csv,index=False); txt=out/'submission-final-pro-top10.txt'; txt.unlink(missing_ok=True)
    subprocess.run([sys.executable,str(here/'pack_submission.py'),str(csv),'--candidates',str(data/'test.csv.gz'),'--output',str(txt)],check=True); log('READY FOR STEPIK:',txt)

if __name__=='__main__': main()
