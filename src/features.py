"""Day-local features, fold-local lexical statistics and purged target encodings."""
import gc
import json
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from src.text_features import prepare, normalize
from src.metrics import KEY
from src.context import add_context

CAT = ['category','location_id']
BATCH = 12000

def atomic_pickle(df, path):
    tmp = path.with_suffix('.tmp'); df.to_pickle(tmp); tmp.replace(path)

def atomic_json(obj, path):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8'); tmp.replace(path)

def raw_days(data, cache, sample, need_test):
    days = list(range(5)) + (list(range(8,13)) if need_test else [])
    for domain, ds in [('train',list(range(5))), ('test',list(range(8,13)))]:
        if domain == 'test' and not need_test: continue
        if all((cache/f'raw{d}.pkl').exists() for d in ds): continue
        for d in ds: (cache/f'raw{d}.csv').unlink(missing_ok=True)
        for chunk in pd.read_csv(data/f'{domain}.csv.gz',dtype={c:str for c in KEY},chunksize=100000):
            if not set(chunk.day.unique()) <= set(ds): raise ValueError('Unexpected days')
            for d, part in chunk.groupby('day',sort=False):
                p=cache/f'raw{d}.csv'; part.to_csv(p,mode='a',header=not p.exists(),index=False)
        seen=set()
        for d in ds:
            p=cache/f'raw{d}.csv'; r=pd.read_csv(p,dtype={c:str for c in KEY})
            if r[KEY].isna().any().any() or r.duplicated(KEY).any(): raise ValueError(f'Bad keys day {d}')
            ids=r.search_id.unique(); common=seen.intersection(ids)
            if common: raise ValueError('Search spans days')
            seen.update(ids)
            if domain=='train' and ('target' not in r or r.target.isna().any() or not r.target.isin([0,1,3]).all()): raise ValueError('Bad targets')
            if domain=='test' and 'target' in r: raise ValueError('Unexpected target in test')
            if sample:
                keep=np.random.default_rng(42+d).choice(ids,min(sample,len(ids)),replace=False)
                r=r[r.search_id.isin(keep)]
            r=r.sort_values(KEY,kind='stable').reset_index(drop=True)
            atomic_pickle(r,cache/f'raw{d}.pkl'); p.unlink(); del r; gc.collect()
    if need_test:
        train_ids=set(); test_ids=set(); schema=None
        for d in days:
            r=pd.read_pickle(cache/f'raw{d}.pkl'); cols=set(r.columns)-{'target'}
            if schema is None: schema=cols
            if schema!=cols: raise ValueError('Train/test schema mismatch')
            ids=train_ids if d<5 else test_ids; fresh=set(r.search_id.unique())
            if ids.intersection(fresh): raise ValueError('Search spans multiple days')
            ids.update(fresh); del r
        if train_ids.intersection(test_ids): raise ValueError('Train/test search overlap')
    return days

def base_day(cache,d):
    path=cache/f'base{d}.pkl'; meta=cache/f'base{d}.json'
    if path.exists() and meta.exists(): return json.loads(meta.read_text())
    raw=pd.read_pickle(cache/f'raw{d}.pkl')
    print(f'Base day {d}: {len(raw):,}',flush=True)
    f,_,v3=prepare(raw); cols=add_context(f,v3)
    for c in CAT: f[c]=f[c].astype('int32')
    f[cols]=f[cols].replace([np.inf,-np.inf],np.nan)
    atomic_pickle(f, path); atomic_json(cols,meta)
    del f,raw; gc.collect(); return cols

@lru_cache(maxsize=250000)
def lemma_token(word):
    if not re.search('[а-яё]',word): return word
    return morph().parse(word)[0].normal_form

@lru_cache(maxsize=1)
def morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()

def lemma_text(value, lemmatize):
    s=normalize(str(value).replace('[скрыто]',' ')) if pd.notna(value) else ''
    return ' '.join(lemma_token(w) for w in s.split()) if lemmatize else s

def text_day(cache,d,lemmatize):
    p=cache/f'text{d}.pkl'
    if not p.exists():
        r=pd.read_pickle(cache/f'raw{d}.pkl'); out=r[KEY].copy()
        for col in ('query','title'):
            codes, unique=pd.factorize(r[col].fillna(''),sort=False)
            values=np.array([lemma_text(x,lemmatize) for x in unique],dtype=object)
            out[col]=values[codes]
        atomic_pickle(out,p); del r,out; gc.collect()
    return p

# Feature hashing keeps RAM bounded. IDF and BM25 are corpus statistics of training titles only.
# Word hash collisions are possible; no test/validation title fits the vocabulary or IDF.
def vectorizer(analyzer):
    return HashingVectorizer(analyzer=analyzer,ngram_range=(1,2) if analyzer=='word' else (3,5),
        token_pattern=r'(?u)\b\w+\b',n_features=2**20,alternate_sign=False,norm=None,dtype=np.float32)

def fit_idf(cache,days,lemmatize):
    vs=[vectorizer('word'),vectorizer('char')]; dfs=[np.zeros(v.n_features,np.int64) for v in vs]; n=0; length=0
    for day in days:
        t=pd.read_pickle(text_day(cache,day,lemmatize)).title
        for start in range(0,len(t),BATCH):
            s=t.iloc[start:start+BATCH].tolist(); n+=len(s)
            for j,v in enumerate(vs):
                x=v.transform(s); x.sum_duplicates(); dfs[j]+=np.bincount(x.indices,minlength=v.n_features)
                if j==0: length+=float(x.sum())
    idfs=[(np.log((1+n)/(1+d))+1).astype('float32') for d in dfs]
    bm=np.log1p((n-dfs[0]+.5)/(dfs[0]+.5)).astype('float32')
    return vs,idfs,bm,max(1.,length/max(1,n))

def lexical_features(text,stats):
    vs,idfs,bm,avg=stats; n=len(text); arr=np.zeros((n,4),np.float32)
    for start in range(0,n,BATCH):
        stop=min(n,start+BATCH); q=text['query'].iloc[start:stop].tolist(); t=text.title.iloc[start:stop].tolist()
        for j,v in enumerate(vs):
            a=v.transform(q); b=v.transform(t); a.sum_duplicates(); b.sum_duplicates()
            if j==0:
                lengths=np.asarray(b.sum(axis=1)).ravel(); rep=np.repeat(1.2*(.25+.75*lengths/avg),np.diff(b.indptr))
                bb=b.copy(); bb.data=bb.data*2.2/(bb.data+rep)*bm[bb.indices]; aq=a.copy(); aq.data[:]=1
                arr[start:stop,0]=np.asarray(aq.multiply(bb).sum(axis=1)).ravel()
                arr[start:stop,3]=[len(set(x.split())&set(y.split()))/max(1,len(set(x.split()))) for x,y in zip(q,t)]
            a.data*=idfs[j][a.indices]; b.data*=idfs[j][b.indices]
            num=np.asarray(a.multiply(b).sum(axis=1)).ravel(); den=np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel()*np.asarray(b.multiply(b).sum(axis=1)).ravel())
            arr[start:stop,j+1]=np.divide(num,den,out=np.zeros_like(num),where=den>0)
    return pd.DataFrame(arr,columns=['bm25_lemma_hash','tfidf_word','tfidf_char','lemma_coverage'])

def relative(f,names):
    for c in names:
        g=f.groupby('search_id',sort=False)[c]
        f[c+'_group_rank']=g.rank(pct=True,method='average').astype('float32')
        f[c+'_group_gap']=(g.transform('max')-f[c]).astype('float32')

TE_KEYS=[['item_id'],['category'],['location_id'],['qnorm'],['qnorm','category'],['category','location_id'],['category','pricebin'],['qnorm','pricebin']]

def te_frame(cache,d):
    r=pd.read_pickle(cache/f'raw{d}.pkl'); z=r[KEY+CAT+(['target'] if 'target' in r else [])].copy()
    z['qnorm']=r['query'].fillna('').map(normalize); z['pricebin']=np.floor(np.log1p(r.price.clip(lower=0))*2).astype('int32')
    return z

def temporal_features(cache,day,allowed):
    # Only labels at least two day indices earlier, and only from this fold's training period.
    current=te_frame(cache,day); prior=[d for d in allowed if d<=day-2]; result=pd.DataFrame(index=current.index)
    past=pd.concat([te_frame(cache,d) for d in prior],ignore_index=True) if prior else None
    for keys in TE_KEYS:
        name='te_'+'_'.join(keys)
        if past is None:
            for suffix in ('_count','_action','_contact','_gain'): result[name+suffix]=np.full(len(current),np.nan,np.float32)
            continue
        # All priors are estimated from this past subset alone.
        past['_a']=past.target.gt(0).astype('float32'); past['_c']=past.target.eq(3).astype('float32')
        table=past.groupby(keys,sort=False,dropna=False).agg(n=('target','size'),a=('_a','sum'),c=('_c','sum'),g=('target','sum')).reset_index()
        for col, source in [('a','_a'),('c','_c'),('g','target')]: table[col]=(table[col]+50*past[source].mean())/(table.n+50)
        vals=current[keys].merge(table,on=keys,how='left',sort=False,validate='many_to_one')
        result[name+'_count']=np.log1p(vals.n.fillna(0)).astype('float32')
        for col,suffix,source in [('a','action','_a'),('c','contact','_c'),('g','gain','target')]: result[name+'_'+suffix]=vals[col].fillna(past[source].mean()).astype('float32')
        del table,vals
    return result

def fold_features(cache,fold,train_days,eval_days,level,lemmatize):
    root=cache/f'fold_{fold}'; root.mkdir(exist_ok=True)
    all_days=list(train_days)+list(eval_days)
    for d in all_days: base_day(cache,d)
    if level==0: return {d:cache/f'base{d}.pkl' for d in all_days}
    paths={d:root/f'lex{d}.pkl' for d in all_days}
    if not all(p.exists() for p in paths.values()):
        print(f'{fold}: fit lexical IDF on days {train_days}',flush=True); stats=fit_idf(cache,train_days,lemmatize)
        for d,p in paths.items():
            if p.exists(): continue
            f=pd.read_pickle(cache/f'base{d}.pkl'); text=pd.read_pickle(text_day(cache,d,lemmatize))
            if not f[KEY].equals(text[KEY]): raise ValueError('Feature alignment')
            extra=lexical_features(text,stats); f=pd.concat([f,extra],axis=1); relative(f,list(extra.columns)); atomic_pickle(f,p); del f,text,extra; gc.collect()
    if level==1: return paths
    ext={d:root/f'te{d}.pkl' for d in all_days}
    for d,p in ext.items():
        if p.exists(): continue
        print(f'{fold}: temporal encoding day {d}, past {[x for x in train_days if x<=d-2]}',flush=True)
        f=pd.read_pickle(paths[d]); t=temporal_features(cache,d,train_days); f=pd.concat([f,t],axis=1); atomic_pickle(f,p); del f,t; gc.collect()
    return ext
