import numpy as np
from models import device
from solution_v3_text import group_sizes
from solution_v4_metric import gain_target

def transformer_model(tr,va,cols,args,save_path=None):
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
    if save_path is not None:
        torch.save({'state_dict':model.state_dict(),'cols':cols,'median':mu.tolist(),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'hidden':args.hidden},save_path)
    model.eval(); pred=np.empty(len(va),np.float32)
    with torch.inference_mode():
        for start in range(0,len(vs),args.group_batch):
            (z,mask,_,_),pairs=batch(v,vs,range(start,min(len(vs),start+args.group_batch)),False); r,_=model(z,mask); r=r.cpu().numpy()
            for i,(a,b) in enumerate(pairs): pred[a:b]=r[i,:b-a]
    return pred,None
