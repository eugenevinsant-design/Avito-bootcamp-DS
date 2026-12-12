"""Candidate-only new features. No target, no file position or opaque IDs as predictors."""
import re
import math
from collections import Counter
from functools import lru_cache
import numpy as np
import pandas as pd
from src.text_features import normalize
from src.metrics import KEY
from src.features import atomic_pickle

# Confusable letters for mixed Cyrillic/Latin model codes, not a linguistic transliteration.
CONF = str.maketrans('авекмнорстух','abekmhopctyx')
@lru_cache(maxsize=160000)
def tokens(s):
    s=normalize(str(s).replace('[скрыто]',' '))
    t=s.split(); a=set(t)
    code={w.translate(CONF) for w in a if any(c.isdigit() for c in w) and any(c.isalpha() for c in w)}
    digits=set(re.findall(r'\d+',s)); latin={w for w in a if re.search('[a-z]',w)}
    return t,a,code,digits,latin

NAMES=['di_rare_coverage','di_rare_match','di_min_df_match','di_code_match','di_code_conflict','di_digit_conflict','di_latin_match','di_latin_conflict','di_first_match','di_last_match','di_ordered_coverage','di_extra_words','di_duplicate_title','di_query_code_count','di_query_digit_count','di_query_latin_count','di_title_redacted']

def text_values(raw):
    q=raw['query'].fillna('').astype(str).to_numpy(); t=raw.title.fillna('').astype(str).to_numpy()
    arr=np.zeros((len(raw),len(NAMES)),np.float32)
    sizes=raw.groupby('search_id',sort=False).size().to_numpy(); start=0
    for n in sizes:
        end=start+n; titles=[tokens(s) for s in t[start:end]]; counts=Counter(w for a in titles for w in a[1]); duplicates=Counter(' '.join(a[0]) for a in titles)
        for k,(tt,ts,tc,td,tl) in enumerate(titles,start):
            qt,qs,qc,qd,ql=tokens(q[k]); weights={w:math.log1p(n/(1+counts[w])) for w in qs}; common=qs&ts
            # Ordered subsequence of query terms (greedy, deterministic).
            j=0
            for w in tt:
                if j<len(qt) and w==qt[j]: j+=1
            arr[k]=[sum(weights[w] for w in common)/max(1e-8,sum(weights.values())),sum(weights[w] for w in common),min((counts[w]/n for w in common),default=1.),len(qc&tc)/max(1,len(qc)),float(bool(qc and tc and not qc&tc)),float(bool(qd and td and not qd&td)),len(ql&tl)/max(1,len(ql)),float(bool(ql and tl and not ql&tl)),float(bool(qt and qt[0] in ts)),float(bool(qt and qt[-1] in ts)),j/max(1,len(qt)),len(ts-qs),duplicates[' '.join(tt)],len(qc),len(qd),len(ql),float('[скрыто]' in t[k].lower())]
        start=end
    return pd.DataFrame(arr,columns=NAMES)

def extra_day(cache,d,raw_path):
    p=cache/f'extra{d}.pkl'
    if p.exists(): return p
    r=pd.read_pickle(raw_path).sort_values(KEY,kind='stable').reset_index(drop=True)
    print(f'Data Intelligence day {d}: {len(r):,}',flush=True)
    a=text_values(r); a=pd.concat([r[KEY],a],axis=1)
    def add(name,v): a[name]=np.asarray(v,dtype=np.float32)
    def relative(name,x):
        g=x.groupby(r.search_id,sort=False); med=g.transform('median'); std=g.transform('std'); add('di_'+name+'_rank',g.rank(pct=True,method='average')); add('di_'+name+'_medgap',x-med); add('di_'+name+'_z',(x-g.transform('mean'))/(std+1e-6))
    price=np.log1p(r.price.clip(lower=0)); age=np.log1p(r.item_age_days.clip(lower=0)); relative('price',price); relative('age',age)
    relative('pctr',r.pctr); relative('rare',a.di_rare_coverage); relative('code',a.di_code_match)
    for name,x in [('age',age),('price',price),('pctr',r.pctr),('rare',a.di_rare_coverage)]:
        g=x.groupby(r.search_id,sort=False); add('di_'+name+'_median',g.transform('median')); add('di_'+name+'_iqr',g.transform('quantile',q=.75)-g.transform('quantile',q=.25))
    for c in ['location_id']:
        add('di_location_share',r.groupby(['search_id',c],sort=False,dropna=False).item_id.transform('size')/r.groupby('search_id',sort=False).item_id.transform('size'))
    gp=r.groupby('search_id',sort=False); add('di_group_location_count',gp.location_id.transform('nunique'))
    add('di_pctr_rank_x_rare',a.di_pctr_rank*a.di_rare_coverage); add('di_pctr_rank_x_age',a.di_pctr_rank*(1-a.di_age_rank)); add('di_price_rank_x_rare',a.di_price_rank*a.di_rare_coverage)
    add('di_age_price_rank',a.di_age_rank*a.di_price_rank); add('di_price_abs_medgap',a.di_price_medgap.abs())
    # Exact item-view indicator vs unstable history age/count features.
    add('di_item_seen',r.user_item_views_7d.fillna(0).gt(0)); add('di_logcat_fraction',r.user_logcat_views_7d/(1+r.user_views_7d)); add('di_item_fraction',r.user_item_views_7d/(1+r.user_views_7d)); add('di_seen_x_rare',a.di_item_seen*a.di_rare_coverage)
    add('di_seen_x_pctr_rank',a.di_item_seen*a.di_pctr_rank)
    for c in ['di_duplicate_title','di_digit_conflict','di_latin_conflict','di_code_conflict','di_rare_coverage','di_item_seen']:
        add(c+'_group_mean',a.groupby(r.search_id,sort=False)[c].transform('mean'))
    a.replace([np.inf,-np.inf],np.nan,inplace=True); atomic_pickle(a,p); return p


def robust(cols,mode):
    # Reject all absolute pCTR-derived fields unless explicitly invariant or standardized.
    def keep(c):
        if 'pctr' in c:
            if not any(k in c for k in ('rank','_z')): return False
        if mode in ('robust','nohist') and ('hours_since_view' in c or c in ('location_id','di_location_share','di_group_location_count')): return False
        if mode=='nohist' and any(k in c for k in ('user','view','history','known','_seen','logcat','item_fraction')): return False
        return True
    return [c for c in cols if keep(c)]
