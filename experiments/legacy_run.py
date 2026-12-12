"""GN: V5–V12 and FINAL. Run from any directory; --data points to input CSVs."""
import argparse
import gc
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from src.features import raw_days,fold_features,atomic_json,atomic_pickle
from src.models import load,columns,gain_model,group_weights,robust_columns,cat_model,transformer_model
from src.metrics import KEY,evaluate,ordered
from src.paths import DATA_DIR, ARTIFACTS_DIR, PACK_SCRIPT, code_fingerprint

STAGES=['v5','v6','v7','v8','v9','v10','v11','v12']
LEVEL={'v5':0,'v6':1,'v7':2,'v8':2,'v9':2,'v10':2,'v11':0,'v12':2}
FOLDS={'d2':([0],[2]),'d3':([0,1],[3]),'d4':([0,1,2],[4]),'test':([0,1,2,3,4],list(range(8,13)))}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def signature(args,data):
    here=Path(__file__).parent
    source={n:sha(data/n) for n in ('train.csv.gz','test.csv.gz')}
    code=code_fingerprint()
    settings={k:v for k,v in vars(args).items() if k not in ['data','out','stages','submit','force','classic','final_only','allow_pretrained']}
    # Local checkpoint paths are recorded, not recursively hashed. Versioned remote identifiers recommended.
    meta={'source':source,'code':code,'settings':settings}
    return hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16],meta

def run_one(stage,fold,cache,out,args):
    dest=out/f'{stage}_{fold}.pkl'
    if dest.exists() and not args.force:
        print('Resume:',dest.name,flush=True); return pd.read_pickle(dest)
    train_days,eval_days=FOLDS[fold]; paths=fold_features(cache,fold,train_days,eval_days,LEVEL[stage],not args.no_lemma)
    if stage=='v9':
        from neural_text import semantic_paths
        paths=semantic_paths(cache,paths,train_days+eval_days,args)
    narrow=['pctr'] if stage=='v11' else None
    positive=stage!='v12' and not (stage=='v8' and args.allow_unlabeled_domain)
    cap=args.neural_groups if stage=='v12' else args.cross_groups if stage=='v11' else 0
    tr=load(paths,train_days,narrow,positive_only=positive,group_cap=cap); va=load(paths,eval_days,narrow); cols=columns(tr)
    if set(cols)!=set(columns(va)): raise ValueError('Feature schema differs')
    if tr.search_id.isin(va.search_id).any(): raise ValueError('Search overlap')
    if set(cols)&set(KEY+['target','day','idcg']): raise ValueError('Target or ID in matrix')
    print(f'{stage} {fold}: train {len(tr):,}; eval {len(va):,}; features {len(cols)}',flush=True)
    if stage=='v8':
        cols=robust_columns(cols); weights=group_weights(tr,va,cols,args); pred,imp=gain_model(tr,va,cols,args,weights)
    elif stage=='v10': pred,imp=cat_model(tr,va,cols,args)
    elif stage=='v11':
        from neural_text import cross_model
        pred,imp=cross_model(cache,tr,va,args)
    elif stage=='v12': pred,imp=transformer_model(tr,va,cols,args)
    else: pred,imp=gain_model(tr,va,cols,args)
    if not np.isfinite(pred).all(): raise ValueError('Nonfinite predictions')
    result=va[KEY+['day']+(['target'] if 'target' in va else [])].copy(); result['pctr']=va.pctr.to_numpy(); result['score']=pred
    if imp is not None: imp.sort_values('gain',ascending=False).to_csv(out/f'{stage}_{fold}_importance.csv',index=False)
    if fold!='test': print(f'{stage} {fold}: NDCG={evaluate(va,pred):.6f}; pCTR={evaluate(va,va.pctr.to_numpy()):.6f}',flush=True)
    atomic_pickle(result,dest); del tr,va; gc.collect(); return result

def rank(f,col): return f.groupby('search_id',sort=False)[col].rank(pct=True,method='average').to_numpy(dtype=np.float64)

def join_preds(out,stages,fold):
    first=pd.read_pickle(out/f'{stages[0]}_{fold}.pkl'); a=first.drop(columns='score'); a[stages[0]]=rank(first,'score'); a['pctr']=rank(first,'pctr')
    for s in stages[1:]:
        b=pd.read_pickle(out/f'{s}_{fold}.pkl')
        if not a[KEY].equals(b[KEY]) or ('target' in a and not a.target.equals(b.target)): raise ValueError('Prediction alignment mismatch')
        a[s]=rank(b,'score')
    return a

def choose_weights(out,stages):
    names=['pctr']+stages; folds=[join_preds(out,stages,f) for f in ('d2','d3')]
    matrices=[d[names].to_numpy(dtype=np.float64) for d in folds]
    # Cache ordering, IDCG and discounts for fast repeated evaluations.
    prepared=[]
    for d in folds:
        sizes=d.groupby('search_id',sort=False).size().to_numpy(); gid=np.repeat(np.arange(len(sizes)),sizes)
        pos=np.arange(len(d))-np.repeat(np.r_[0,np.cumsum(sizes)[:-1]],sizes)+1
        discount=np.where(pos<=10,1/np.log2(pos+1),0.); y=d.target.to_numpy(float); idx=np.arange(len(d)); ideal=np.lexsort((idx,-y,gid)); idcg=np.bincount(gid,weights=y[ideal]*discount); good=idcg>0
        prepared.append((gid,idx,y,discount,idcg,good))
    def score(w):
        vals=[]
        for mat,(gid,idx,y,discount,idcg,good) in zip(matrices,prepared):
            order=np.lexsort((idx,-(mat@w),gid)); dcg=np.bincount(gid,weights=y[order]*discount); vals.append(float((dcg[good]/idcg[good]).mean()))
        return float(np.mean(vals)-.1*np.std(vals)),vals
    eye=np.eye(len(names)); w=max(eye,key=lambda x:score(x)[0]); best=score(w)[0]
    # Greedy convex combinations, selected exclusively on d2/d3.
    for _ in range(2):
        win=w
        for base in eye:
            for alpha in (.25,.5,.75):
                cand=(1-alpha)*w+alpha*base; v,_=score(cand)
                if v>best+1e-8: best=v; win=cand
        if np.array_equal(win,w): break
        w=win
    _,val=score(w); print('Frozen ensemble weights:',dict(zip(names,w.round(6))), 'tuning NDCG',val,flush=True)
    atomic_json({'weights':dict(zip(names,w.tolist())),'tune_ndcg':val,'holdout':'day4 previously reused; not independent'},out/'ensemble.json')
    return names,w

def final(out,stages,cache,args,data):
    names,w=choose_weights(out,stages); d=join_preds(out,stages,'d4'); d['score']=d[names].to_numpy()@w
    print('FINAL day4 NDCG:',evaluate(d,d.score.to_numpy()),flush=True); atomic_pickle(d,out/'final_d4.pkl')
    rows=[]
    for f in ('d2','d3','d4'):
        for s in stages:
            a=pd.read_pickle(out/f'{s}_{f}.pkl'); rows.append({'fold':f,'model':s,'ndcg10':evaluate(a,a.score.to_numpy())})
        a=pd.read_pickle(out/f'{stages[0]}_{f}.pkl'); rows.append({'fold':f,'model':'pctr','ndcg10':evaluate(a,a.pctr.to_numpy())})
        if f=='d4': rows.append({'fold':f,'model':'final','ndcg10':evaluate(d,d.score.to_numpy())})
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    if not args.submit: return
    selected=[s for s,weight in zip(names,w) if s!='pctr' and weight>0]
    # If baseline alone wins, retrieve pCTR directly; no need to refit a ranking model.
    if selected:
        for s in selected: run_one(s,'test',cache,out,args)
        test=join_preds(out,selected,'test'); test['score']=sum(weight*test[s].to_numpy() for s,weight in zip(names,w) if weight>0)
    else:
        test=ordered(pd.concat([pd.read_pickle(cache/f'raw{x}.pkl')[KEY+['pctr']] for x in range(8,13)],ignore_index=True)); test['score']=rank(test,'pctr')
    sample=pd.read_csv(data/'sample_submission.csv',dtype={c:str for c in KEY})
    result=sample[KEY].merge(test[KEY+['score']],on=KEY,how='left',validate='one_to_one')
    if len(result)!=len(test) or not np.isfinite(result.score).all(): raise ValueError('Submission alignment')
    csv=out/'submission_final.csv'; result.to_csv(csv,index=False)
    txt=out/'submission-final-top10.txt'; txt.unlink(missing_ok=True)
    subprocess.run([sys.executable,str(PACK_SCRIPT),str(csv),'--candidates',str(data/'test.csv.gz'),'--output',str(txt)],check=True)
    print('Submission:',txt.resolve(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=str(DATA_DIR)); p.add_argument('--out',default=str(ARTIFACTS_DIR/'ultimate_results')); p.add_argument('--stages',default='all',help='all or comma-separated v5,v6,...,v12')
    p.add_argument('--classic',action='store_true',help='v5,v6,v7,v8,v10 only'); p.add_argument('--sample-groups',type=int,default=0); p.add_argument('--threads',type=int,default=2)
    p.add_argument('--iters',type=int,default=208); p.add_argument('--cat-iters',type=int,default=300); p.add_argument('--no-lemma',action='store_true'); p.add_argument('--allow-unlabeled-domain',action='store_true')
    p.add_argument('--allow-pretrained',action='store_true'); p.add_argument('--e5-model',default='intfloat/multilingual-e5-small'); p.add_argument('--bge-model',default='BAAI/bge-m3'); p.add_argument('--cross-model',default='BAAI/bge-reranker-base')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); p.add_argument('--text-batch',type=int,default=16); p.add_argument('--max-length',type=int,default=96); p.add_argument('--cross-groups',type=int,default=1000); p.add_argument('--cross-epochs',type=int,default=1)
    p.add_argument('--epochs',type=int,default=4); p.add_argument('--hidden',type=int,default=96); p.add_argument('--group-batch',type=int,default=32); p.add_argument('--neural-groups',type=int,default=20000)
    p.add_argument('--submit',action='store_true'); p.add_argument('--force',action='store_true'); p.add_argument('--final-only',action='store_true',help='combine cached selected stage predictions')
    args=p.parse_args(); data=Path(args.data).resolve(); root=Path(args.out).resolve()
    if args.sample_groups<0 or min(args.threads,args.iters,args.cat_iters,args.text_batch,args.max_length,args.cross_epochs,args.epochs,args.group_batch,args.hidden)<=0 or args.hidden%4 or min(args.cross_groups,args.neural_groups)<0: p.error('invalid parameters')
    if args.sample_groups and args.submit: p.error('submission requires full data')
    stages=['v5','v6','v7','v8','v10'] if args.classic else STAGES if args.stages=='all' else args.stages.lower().split(',')
    if not stages or len(set(stages))!=len(stages) or not set(stages)<=set(STAGES): p.error('unknown or duplicate stage')
    if not args.final_only and not args.no_lemma and any(LEVEL[s]>0 for s in stages):
        try: import pymorphy3
        except ImportError: p.error('install requirements-classic.txt or use --no-lemma for smoke testing')
    if not args.final_only and {'v9','v11'}&set(stages):
        import importlib.util
        if importlib.util.find_spec('neural_text') is None: p.error('V9/V11 require the unavailable neural_text module; select --classic or --stages v5,v6,v7,v8,v10,v12')
    if not args.final_only and {'v9','v11'}&set(stages) and not args.allow_pretrained:
        if ('v9' in stages and not all(Path(x).is_dir() for x in [args.e5_model,args.bge_model])) or ('v11' in stages and not Path(args.cross_model).is_dir()): p.error('check competition rules; use --allow-pretrained or local checkpoint paths, or --classic')
    key,meta=signature(args,data); out=root/key; cache=out/'cache'; cache.mkdir(parents=True,exist_ok=True); atomic_json(meta,out/'manifest.json')
    print('Run:',out,flush=True); raw_days(data,cache,args.sample_groups,args.submit)
    if not args.final_only:
        for s in stages:
            for f in ('d2','d3','d4'): run_one(s,f,cache,out,args)
    final(out,stages,cache,args,data)

if __name__=='__main__': main()
