"""Read-only full-day EDA for search ranking. No training, no submission changes."""
import argparse, gc, json, re, tempfile, shutil
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

KEY=['search_id','item_id']; TEXT=['query','title']; CAT=['category','location_id']
NUM=['price','item_age_days','pctr','user_known','user_history_present','user_views_7d','user_item_views_7d','user_logcat_views_7d','user_logcat_view_share_7d','user_item_hours_since_view','user_logcat_hours_since_view','user_logcat_median_view_price_7d','price_vs_user_logcat_median_7d']
DAYS=[0,1,2,3,4,8,9,10,11,12]; KS=[1,3,5,10,20,30,50,100]

def norm(s):
    return s.fillna('').astype(str).str.lower().str.replace('ё','е',regex=False).str.replace('[скрыто]',' ',regex=False).str.replace(r'[^\w]+',' ',regex=True).str.strip()

def hashes(s):
    return pd.util.hash_pandas_object(s,index=False).to_numpy(np.uint64)

def save(out,name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')

def finite(s):
    return pd.to_numeric(s,errors='coerce').replace([np.inf,-np.inf],np.nan)

def rank_order(g, item, score):
    return np.lexsort((item,-np.nan_to_num(score,nan=-np.inf),g))

def metric(g,item,y,score,ks=KS):
    # g sorted contiguous. exact lexical item tie break, linear gain.
    n=np.bincount(g); pos=np.arange(len(g))-np.repeat(np.r_[0,np.cumsum(n)[:-1]],n)+1
    ideal=rank_order(g,item,y); order=rank_order(g,item,score); yg=y[order]
    disc=np.where(pos<=10,1/np.log2(pos+1),0.)
    idcg=np.bincount(g,weights=y[ideal]*disc); dcg=np.bincount(g,weights=yg*disc)
    good=idcg>0; nd=np.divide(dcg,idcg,out=np.full(len(n),np.nan),where=good)
    rows=[]; total=(y>0).sum(); contacts=(y==3).sum()
    for k in ks:
        hit=pos<=k; pc=np.bincount(g,weights=(yg>0)&hit); cc=np.bincount(g,weights=(yg==3)&hit)
        # ideal reranking restricted to candidates in top-k, using counts of linear gains
        oracle=np.zeros(len(n));
        for r in range(1,11): oracle+=(3*(cc>=r)+((cc<r)&(pc>=r)))/np.log2(r+1)
        rows.append(dict(k=k,recall_action=pc.sum()/max(total,1),recall_contact=cc.sum()/contacts if contacts else np.nan,hit_rate=float((pc[good]>0).mean()) if good.any() else np.nan,oracle_ndcg10=float((oracle[good]/idcg[good]).mean()) if good.any() else np.nan))
    return nd,rows

def profile(s):
    a=finite(s); q=a.quantile([0,.01,.25,.5,.75,.99,1]);
    return dict(missing=float(s.isna().mean()),nonfinite=int(np.isinf(pd.to_numeric(s,errors='coerce')).sum()),zero=float(a.eq(0).mean()),negative=float(a.lt(0).mean()),mean=a.mean(),std=a.std(),**{f'q{int(k*100):02}':v for k,v in q.items()})

def bucket(s,edges):
    a=finite(s).to_numpy(float); b=np.searchsorted(edges,a,side='left'); b[~np.isfinite(a)]=-1; return b

def js(p,q):
    p=np.asarray(p,float); q=np.asarray(q,float); p=p/max(p.sum(),1); q=q/max(q.sum(),1); m=(p+q)/2
    def kl(a):
        ok=a>0; return np.sum(a[ok]*np.log2(a[ok]/m[ok]))
    return (kl(p)+kl(q))/2

def drift(a,b):
    keys=sorted(set(a)|set(b)); p=np.array([a.get(k,0) for k in keys],float); q=np.array([b.get(k,0) for k in keys],float)
    return js(p,q), float(.5*np.abs(p/max(p.sum(),1)-q/max(q.sum(),1)).sum())

def analyze(args):
    out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=True);
    if any(out.iterdir()): raise ValueError(f'Output directory not empty: {out}; choose a new --out')
    data=Path(args.data).resolve(); pred=Path(args.pred_dir).resolve() if args.pred_dir else None
    result=defaultdict(list); hist=defaultdict(dict); group_hist=defaultdict(dict); edges={}; known={c:[] for c in ['item_id','query_norm','title_norm','category','location_id']}; seen_search=set()
    with tempfile.TemporaryDirectory(prefix='ranking_eda_',dir=out) as tmp:
        tmp=Path(tmp)
        for domain,days in [('train',DAYS[:5]),('test',DAYS[5:])]:
            print('Partitioning',domain,flush=True)
            for ch in pd.read_csv(data/f'{domain}.csv.gz',dtype={c:str for c in KEY+TEXT},chunksize=100000):
                if not set(ch.day.unique())<=set(days): raise ValueError('Unexpected days')
                for d,p in ch.groupby('day',sort=False):
                    dest=tmp/f'{d}.csv'; p.to_csv(dest,index=False,mode='a',header=not dest.exists())
        for d in DAYS:
            print('Analyzing day',d,flush=True); tr=d<5
            f=pd.read_csv(tmp/f'{d}.csv',dtype={c:str for c in KEY+TEXT}); (tmp/f'{d}.csv').unlink()
            if f[KEY].isna().any().any() or f.duplicated(KEY).any(): raise ValueError(f'Bad keys {d}')
            if tr and not f.target.isin([0,1,3]).all(): raise ValueError('Bad targets')
            if not tr and 'target' in f: raise ValueError('Test has target')
            ids=set(f.search_id.unique());
            if ids&seen_search: raise ValueError('Search overlap')
            seen_search.update(ids)
            # File order is audit-only. Do not use this signal as a model feature.
            f['_source_pos']=f.groupby('search_id',sort=False).cumcount()+1
            if args.sample_groups:
                pick=np.random.default_rng(42+d).choice(sorted(ids),min(len(ids),args.sample_groups),replace=False); f=f[f.search_id.isin(pick)]
            f=f.sort_values(KEY,kind='stable').reset_index(drop=True); g,groups=pd.factorize(f.search_id,sort=False); n=np.bincount(g); item=np.arange(len(f))  # already sorted by lexical item_id inside group
            for c in NUM: f[c]=pd.to_numeric(f[c],errors='coerce')
            f['query_norm']=norm(f['query']); f['title_norm']=norm(f.title)
            f['query_len']=f.query_norm.str.len(); f['title_len']=f.title_norm.str.len(); f['query_words']=f.query_norm.str.split().str.len(); f['title_words']=f.title_norm.str.split().str.len()
            f['text_exact']=(f.query_norm.eq(f.title_norm)&f.query_norm.ne('')).astype(int)
            f['title_redacted']=f.title.str.contains('[скрыто]',regex=False,na=False).astype(int)
            f['token_coverage']=np.fromiter((len(a&b)/max(len(a),1) for a,b in ((set(q.split()),set(t.split())) for q,t in zip(f.query_norm,f.title_norm))),dtype=np.float32,count=len(f))
            f['numeric_query']=f.query_norm.str.contains(r'\d',regex=True).astype(int)
            f['numeric_match']=np.fromiter((int(bool(a) and a<=b) for a,b in ((set(re.findall(r'\d+',q)),set(re.findall(r'\d+',t))) for q,t in zip(f.query_norm,f.title_norm))),dtype=np.int8,count=len(f))
            gb=f.groupby('search_id',sort=False)
            f['group_size']=n[g]; f['group_pctr_mean']=gb.pctr.transform('mean'); f['group_pctr_std']=gb.pctr.transform('std'); f['group_price_median']=gb.price.transform('median')
            f['pctr_percentile']=gb.pctr.rank(pct=True,method='average'); f['price_percentile']=gb.price.rank(pct=True,method='average')
            f['price_log_relative']=np.log1p(f.price.where(f.price>=0))-np.log1p(f.group_price_median.where(f.group_price_median>=0))
            # Compare row-weighted distributions. Reference numeric bins fixed using day 0 only.
            cols=NUM+['query_len','title_len','query_words','title_words','text_exact','title_redacted','token_coverage','numeric_query','numeric_match','group_size','group_pctr_mean','group_pctr_std','group_price_median','pctr_percentile','price_percentile','price_log_relative']
            for c in cols:
                result['numeric_profile'].append(dict(day=d,feature=c,**profile(f[c])))
                if c not in edges: edges[c]=np.unique(finite(f[c]).quantile(np.linspace(.1,.9,9)).dropna().to_numpy())
                bins=bucket(f[c],edges[c]); hist[c][d]=Counter(bins)
                weighted=np.bincount(bins+1,weights=1/n[g]); group_hist[c][d]=Counter({i-1:float(v) for i,v in enumerate(weighted) if v>0})
            for c in CAT:
                h=Counter(f[c].astype('string').fillna('<MISSING>').astype(str)); hist[c][d]=h
                labels=f[c].astype('string').fillna('<MISSING>').astype(str); codes,levels=pd.factorize(labels,sort=False); weighted=np.bincount(codes,weights=1/n[g]); group_hist[c][d]=Counter(dict(zip(levels,weighted)))
                for val,count in h.most_common(100): result['category_frequency'].append(dict(day=d,feature=c,value=val,rows=count,share=count/len(f)))
            overview=dict(day=d,domain='train' if tr else 'test',rows=len(f),groups=len(n),mean_group_size=n.mean(),median_group_size=np.median(n),query_missing=f['query'].isna().mean(),title_missing=f.title.isna().mean(),query_varies_within_group=int(gb.query_norm.nunique().gt(1).sum()),category_varies_within_group=int(gb.category.nunique().gt(1).sum()))
            # Use only eligible past days for novelty; hash approximation, not an identifier feature.
            for c,prev in known.items():
                h=hashes(f[c].fillna('') if c in ['item_id','query_norm','title_norm'] else f[c].astype('string').fillna('<MISSING>')); eligible=[u for old,u in prev if old<=d-2 and old<5]; union=np.unique(np.concatenate(eligible)) if eligible else np.array([],dtype=np.uint64)
                match=np.isin(h,union); f[c+'_seen']=match.astype(float) if eligible else np.full(len(f),np.nan); overview[c+'_unique']=len(np.unique(h)); overview[c+'_seen_share']=match.mean() if eligible else np.nan
                if tr: prev.append((d,np.unique(h)))
                del h,union
            # Consistency flags are diagnostic, not automatic exclusions: source semantics may differ.
            checks={'price_negative':f.price.lt(0),'age_negative':f.item_age_days.lt(0),'pctr_outside_0_1':f.pctr.lt(0)|f.pctr.gt(1),'views_negative':f[['user_views_7d','user_item_views_7d','user_logcat_views_7d']].lt(0).any(axis=1),'item_views_gt_total':f.user_item_views_7d.gt(f.user_views_7d),'category_views_gt_total':f.user_logcat_views_7d.gt(f.user_views_7d),'share_outside_0_1':f.user_logcat_view_share_7d.lt(0)|f.user_logcat_view_share_7d.gt(1),'negative_recency':f[['user_item_hours_since_view','user_logcat_hours_since_view']].lt(0).any(axis=1),'history_absent_but_views_positive':f.user_history_present.eq(0)&f.user_views_7d.gt(0),'item_recency_present_zero_views':f.user_item_hours_since_view.notna()&f.user_item_views_7d.eq(0)}
            for k,mask in checks.items(): result['consistency_flags'].append(dict(day=d,check=k,rows=int(mask.sum()),share=float(mask.mean())))
            if tr:
                y=f.target.to_numpy(float); act=y>0; con=y==3; positives=np.bincount(g,weights=act); contacts=np.bincount(g,weights=con); good=positives>0
                overview.update(action_rate=act.mean(),contact_rate=con.mean(),groups_with_action=int(good.sum()),group_action_share=good.mean(),contact_groups=int((contacts>0).sum()))
                base=f.pctr.to_numpy(float); model_scores={'pctr':base,'constant':np.zeros(len(f)),'text_overlap':f.token_coverage.to_numpy(float),'file_order_AUDIT_ONLY':-f._source_pos.to_numpy(float)}
                if pred and d>=2 and not args.sample_groups:
                    for p in sorted(pred.glob(f'*_d{d}.pkl')):
                        # Read only trusted local project outputs. No arbitrary downloaded pickle.
                        a=pd.read_pickle(p); name=p.stem.rsplit('_',1)[0]
                        if not set(KEY+['score','target'])<=set(a): continue
                        a=a[KEY+['score','target']].copy(); a[KEY]=a[KEY].astype(str); a=a.sort_values(KEY,kind='stable').reset_index(drop=True)
                        if not a[KEY].equals(f[KEY]) or not np.array_equal(a.target.to_numpy(),y): raise ValueError(f'Prediction alignment mismatch: {p}')
                        model_scores[name]=a.score.to_numpy(float); del a
                # Group-level slices, not row-level NDCG. Include rare-contact groups separately.
                first=~f.search_id.duplicated(); group_features=pd.DataFrame({'group_size':pd.cut(n,[0,10,20,35,50,100,np.inf]).astype(str),'positive_count':np.where(positives>=3,'3+',positives.astype(int).astype(str)), 'has_contact':contacts>0,'category':f.loc[first,'category'].to_numpy(),'query_seen':f.loc[first,'query_norm_seen'].to_numpy(),'history_present':gb.user_history_present.max().to_numpy(),'known_item_share':pd.cut(gb.item_id_seen.mean().to_numpy(),[-.01,0,.25,.75,1]).astype(str),'pctr_spread':pd.cut(f.loc[first,'group_pctr_std'].to_numpy(),[-np.inf,.01,.05,.1,.2,np.inf]).astype(str)})
                nds={}
                for name,sc in model_scores.items():
                    nd,rec=metric(g,item,y,sc); nds[name]=nd
                    result['ranking_metrics'].append(dict(day=d,model=name,ndcg10=np.nanmean(nd),action_groups=int(good.sum())))
                    result['recall_oracle'].extend(dict(day=d,model=name,**r) for r in rec)
                    for c in group_features:
                        z=pd.DataFrame({'slice':group_features[c].astype(str),'ndcg':nd}); agg=z.groupby('slice').ndcg.agg(['size','count','mean']).reset_index()
                        result['ranking_segments'].extend(dict(day=d,model=name,feature=c,value=r['slice'],groups=r['size'],action_groups=r['count'],ndcg10=r['mean']) for _,r in agg.iterrows())
                # paired model differences vs pCTR and pairwise score correlations (within-group rank).
                rng=np.random.default_rng(112+d); baseline=nds['pctr'][good]
                for name,nd in nds.items():
                    delta=nd[good]-baseline; boot=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(args.bootstrap)]) if len(delta) and args.bootstrap else np.array([np.nan])
                    result['paired_bootstrap'].append(dict(day=d,model=name,delta=np.mean(delta),ci_low=np.nanquantile(boot,.025) if np.isfinite(boot).any() else np.nan,ci_high=np.nanquantile(boot,.975) if np.isfinite(boot).any() else np.nan,wins=(delta>0).mean(),ties=(delta==0).mean()))
                learned=[k for k in nds if k.startswith('v') or k=='final'];
                if learned:
                    stack=np.stack([nds[k][good] for k in learned]); result['model_oracle'].append(dict(day=d,models=','.join(learned),oracle_group_selection_ndcg10=stack.max(axis=0).mean(),all_zero_share=(stack.max(axis=0)==0).mean()))
                    ranks={k:pd.Series(model_scores[k]).groupby(g).rank(pct=True).to_numpy() for k in learned}
                    for k in learned:
                        x=ranks[k];
                        for j in learned:
                            if j<k: continue
                            z=ranks[j]; result['model_rank_correlation'].append(dict(day=d,model_a=k,model_b=j,correlation=np.corrcoef(x,z)[0,1]))
                # Row action/contact rates and missingness by numeric quantile bins; also within action groups.
                for c in cols+CAT+['item_id_seen','query_norm_seen','title_norm_seen']:
                    b=bucket(f[c],edges[c]) if c in edges else f[c].astype('string').fillna('<MISSING>').astype(str)
                    z=pd.DataFrame({'bin':b,'action':act,'contact':con,'gain':y,'eligible':good[g],'eligible_action':act,'eligible_contact':con})
                    agg=z.groupby('bin',sort=False).agg(rows=('action','size'),actions=('action','sum'),contacts=('contact','sum'),gain=('gain','sum'),eligible_rows=('eligible','sum')).reset_index()
                    if c in CAT: agg=agg.nlargest(150,'rows')
                    for r in agg.itertuples(index=False): result['target_by_feature'].append(dict(day=d,feature=c,bin=r.bin,rows=r.rows,actions=r.actions,contacts=r.contacts,action_rate=r.actions/r.rows,contact_rate=r.contacts/r.rows,action_rate_active_groups=r.actions/max(r.eligible_rows,1),mean_gain=r.gain/r.rows))
                # Compare active/inactive search groups on a group-weighted basis.
                for c in cols:
                    avg=gb[c].mean().to_numpy(float); miss=gb[c].count().to_numpy()==0
                    for status,mask in [('active',good),('inactive',~good)]:
                        vals=avg[mask]; valid=vals[np.isfinite(vals)]
                        result['active_inactive_groups'].append(dict(day=d,feature=c,group_type=status,groups=int(mask.sum()),all_missing_share=float(miss[mask].mean()) if mask.any() else np.nan,mean=float(valid.mean()) if len(valid) else np.nan,median=float(np.median(valid)) if len(valid) else np.nan))
                # Within-group percentile of selected vs ignored rows, equal weight per eligible search.
                for c in ['pctr','price','item_age_days','token_coverage','user_item_views_7d','user_logcat_hours_since_view','price_log_relative']:
                    ranks_c=gb[c].rank(pct=True,method='average').to_numpy(float)
                    for cls in [0,1,3]:
                        mask=(y==cls)&good[g]&np.isfinite(ranks_c); counts=np.bincount(g[mask],minlength=len(n)); sums=np.bincount(g[mask],weights=ranks_c[mask],minlength=len(n)); keep=counts>0
                        result['within_group_target_rank'].append(dict(day=d,feature=c,target=cls,rows=int(mask.sum()),groups=int(keep.sum()),mean_group_percentile=float((sums[keep]/counts[keep]).mean()) if keep.any() else np.nan))
                # Single-feature directional NDCG: descriptive only, no selection on holdout.
                for c in cols:
                    s=f[c].to_numpy(float)
                    for sign in [1,-1]:
                        nd,_=metric(g,item,y,sign*s,ks=[]); result['single_feature_signal'].append(dict(day=d,feature=c,direction='higher' if sign==1 else 'lower',ndcg10=np.nanmean(nd)))
                # examples without raw text/IDs by default, optionally local-only inspection.
                if args.examples and d==4 and 'final' in nds:
                    bad=np.flatnonzero(good & (nds['final']==0)); chosen=rng.choice(bad,min(len(bad),args.examples),replace=False); ex=f.loc[np.isin(g,chosen),KEY+TEXT+['category','location_id','price','pctr','target']].copy(); ex['final_score']=model_scores['final'][np.isin(g,chosen)]; ex.to_csv(out/'LOCAL_ONLY_error_examples.csv',index=False,encoding='utf-8-sig')
            result['daily_overview'].append(overview); del f,gb; gc.collect()
    for c,byday in hist.items():
        a=Counter(); b=Counter();
        for d,h in byday.items(): (a if d<5 else b).update(h)
        j,t=drift(a,b); result['distribution_shift'].append(dict(feature=c,comparison='train_vs_test',js_divergence=j,total_variation=t))
        ga=Counter(); gbh=Counter()
        for d,h in group_hist[c].items(): (ga if d<5 else gbh).update(h)
        j,t=drift(ga,gbh); result['distribution_shift_group_weighted'].append(dict(feature=c,comparison='train_vs_test',js_divergence=j,total_variation=t))
        for d,h in byday.items():
            if d==0: continue
            j,t=drift(byday[0],h); result['distribution_shift'].append(dict(feature=c,comparison=f'day0_vs_day{d}',js_divergence=j,total_variation=t))
        for d,h in byday.items():
            if c in edges:
                for k,v in sorted(h.items()): result['numeric_bin_counts'].append(dict(feature=c,day=d,bin=k,rows=v))
    (out/'numeric_bin_edges.json').write_text(json.dumps({c:a.tolist() for c,a in edges.items()},indent=2),encoding='utf8')
    for name,rows in result.items(): save(out,name,rows)
    manifest={'sample_groups_per_day':args.sample_groups,'prediction_dir':str(pred) if pred else None,'limitations':['No labels for test; no user IDs; observational associations not causal.','Novelty approximate via 64-bit hashes; only eligible prior train days. Day 0/1 novelty undefined.','Numeric drift uses day-0 quantile bins plus missing; both row- and equal-search-weighted summaries.','File order audit only, not a feature.','Bootstrap is conditional on observed days, not a future-drift interval.','No independent holdout; pCTR origin unknown.','Sample mode excludes prediction diagnostics.']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    plot(out,result)
    archive=out/'eda_report.zip'
    import zipfile
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.suffix in {'.csv','.json','.png'} and not p.name.startswith('LOCAL_ONLY'): z.write(p,p.name)
    print('Done:',archive,flush=True)

def plot(out,r):
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError: print('matplotlib unavailable; CSV reports saved'); return
    def chart(df,x,y,name,group=None):
        fig,ax=plt.subplots(figsize=(11,5));
        if group:
            for k,p in df.groupby(group): ax.plot(p[x],p[y],marker='o',label=k)
            ax.legend(fontsize=8,ncol=2)
        else: ax.plot(df[x],df[y],marker='o')
        ax.set(xlabel=x,ylabel=y,title=name.replace('_',' ')); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=140); plt.close(fig)
    daily=pd.DataFrame(r['daily_overview']); train=daily[daily.domain=='train']; chart(train,'day','action_rate','daily_action_rate'); chart(train,'day','contact_rate','daily_contact_rate'); chart(daily,'day','group_size' if 'group_size' in daily else 'mean_group_size','group_size'); chart(daily,'day','item_id_seen_share','item_novelty');
    rank=pd.DataFrame(r['ranking_metrics']); chart(rank,'day','ndcg10','ndcg_by_day','model')
    s=pd.DataFrame(r['distribution_shift']); s=s[s.comparison=='train_vs_test'].nlargest(20,'js_divergence').sort_values('js_divergence'); fig,ax=plt.subplots(figsize=(10,8)); ax.barh(s.feature,s.js_divergence); ax.set(xlabel='Jensen-Shannon divergence (bits)',title='Train vs Test drift'); fig.tight_layout(); fig.savefig(out/'distribution_shift.png',dpi=140); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',default='.'); p.add_argument('--out',default='deep_eda_results'); p.add_argument('--pred-dir',default=None); p.add_argument('--sample-groups',type=int,default=0); p.add_argument('--bootstrap',type=int,default=300); p.add_argument('--examples',type=int,default=0); a=p.parse_args();
    if min(a.sample_groups,a.bootstrap,a.examples)<0: p.error('negative parameter')
    analyze(a)
if __name__=='__main__': main()
