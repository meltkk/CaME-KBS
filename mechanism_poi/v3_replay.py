"""Full-vocabulary V3 predictions from weights + locally computed features; no V2 score caches."""
import sys,json
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from v2_fit import V2,OUT,SEEDS,tensor,DEV,ReturnNet,mlp,scale
from departure_results import values,metrics
def graph(p,q,s,xy,users):
    n=len(xy)
    x=csr_matrix((np.ones(sum(s==0),'f'),(users[s==0],p[s==0])),shape=(users.max()+1,n))
    x.data[:]=1
    pop=x.sum(axis=0).A1
    co=(x.T@x).toarray()
    edges=q[s[q]==0]
    f=csr_matrix((np.ones(len(edges),'f'),(p[edges-1],p[edges])),shape=(n,n))
    prob=f.multiply(1/(1+f.sum(axis=1).A)).tocsr()
    hops=(prob@prob).toarray()
    flow=f.toarray()
    for j in range(0,n,256):
        sl=slice(j,j+256)
        D=cdist(xy[sl],xy).astype('f')
        co[sl]=(.4+pop+5*co[sl]+16*flow[sl]+6*flow.T[sl]+120*hops[sl])/(.22+D)**1.6
    return tensor(co)
@torch.no_grad()
def run(city):
    root=V2/city
    with np.load(OUT/city/'data.npz') as f:a=dict(f)
    p,q,s,xy,off,ids=[a[k] for k in 'p q s xy off ids'.split()]
    prior=graph(p,q,s,xy,a['u'])
    model=json.loads((root/'lock.json').read_text())['selected'][0]
    assert model in ('base','gated','flat')
    threshold,cut=json.loads((root/'selection3.json').read_text())['threshold']
    # Match the validation + test batch shapes used by both fitted experts.
    it=np.where(s[q]>0)[0]
    test_n=int(sum(s[q]==2))
    n=len(it)
    with np.load(root/'discovery.npz') as f:
        head=tensor(f['head'][-n:].astype('int64'))
        x=tensor(f['X'][-n:]).float()
        extra=f['extra'][it]
    context=np.column_stack([a['G'][it],np.load(root/'context.npy')[it]])
    g=tensor(np.column_stack([context,extra]))
    raw=tensor(np.load(OUT/city/'mem.npy',mmap_mode='r')[off[it[0]]:,:40].copy())
    z=tensor(np.load(root/'contrast.npy',mmap_mode='r')[off[it[0]]:].copy())
    st=tensor(off[it]-off[it[0]]); L=np.diff(off)[it];length=tensor(L)
    hist=tensor(ids[off[it[0]]:].astype('int64'))
    rel=z[st,5].float().sqrt().view(-1,1,1)
    result={}
    for si,seed in enumerate(SEEDS):
        load=lambda name:torch.load(root/f'{name}_{seed}.pt',map_location=DEV,weights_only=True)
        w=load(model);b=load('novel');e=load('v3')
        old=ReturnNet().to(DEV);old.load_state_dict(w['model'])
        gate=mlp(48,64).to(DEV);gate.load_state_dict(b['gate'])
        new=mlp(56,64).to(DEV);new.load_state_dict(e['scorer'])
        rlogit=gate(scale(g,b['gm'],b['gs']))
        ctx=scale(g[:,:32],w['gm'],w['gs'])
        f=scale(torch.cat([raw,z],1),w['m'],w['s']).half()
        h=torch.cat([new(scale(xx,e['xm'],e['xs'])).squeeze(-1)+xx[:,:,0] for xx in x.split(1024)])
        pred=np.zeros((n,20),dtype='int16'); boosted=pred.copy()
        ranks=np.zeros((n,2),int)
        for low,width in zip([0,16,32,64,96,160,256,384],[16,32,64,96,160,256,384,640]):
            rows=np.where((L>low)&(L<=width))[0]
            for lo in range(0,len(rows),2048):
                ix=rows[lo:lo+2048];i=tensor(ix)
                j=torch.arange(width,device=DEV)[None]
                ok=j<length[i,None]
                grid=(st[i,None]+j).masked_fill(~ok,0)
                loc=hist[grid]
                rr=torch.arange(len(ix),device=DEV)[:,None].expand_as(ok)[ok]
                logits=old(ctx[i],f[grid].float(),model,rel[i]).masked_fill(~ok,-torch.inf).log_softmax(1)
                full=prior[loc[:,0]]+.25*prior[loc[:,1].where(length[i]>1,loc[:,0])]+.12*prior[loc[torch.arange(len(ix),device=DEV),(length[i]-1).clamp_max(2)]]
                full=full.log()
                full[rr,loc[ok]]=-torch.inf
                assert torch.isfinite(full.gather(1,head[i])).all()
                full.scatter_(1,head[i],h[i])
                full=full.log_softmax(1)-rlogit[i]
                val,poi=full.max(1)
                margin=logits.max(1).values-val
                change=(margin>0)&(margin<=threshold)&(rlogit[i,0]<=cut)
                full[rr,loc[ok]]=logits[ok]
                assert torch.isfinite(full).all()
                y=tensor(p[q[it[ix]]])
                for k,target in enumerate([pred,boosted]):
                    if k:full[change,poi[change]]=logits.max(1).values[change]+.001
                    target[ix]=full.topk(20).indices.cpu().numpy()
                    ranks[ix,k]=(1+(full>full.gather(1,y[:,None])).sum(1)).clamp_max(21).cpu().numpy()
        ranks=ranks[-test_n:]
        np.savez(root/f'replayed_{seed}.npz',standard=pred[-test_n:],front=boosted[-test_n:],ranks=ranks)
        result[seed]={}
        for k,mode in enumerate(['direct','front']):
            diff=None
            if (root/'ranks3.npz').exists():
                diff=int(sum(ranks[:,k]!=np.load(root/'ranks3.npz')[mode][si]))
            result[seed][mode]=dict(diff=diff,all=metrics(values(ranks[:,k])),novel=metrics(values(ranks[a['repeat'][it[-test_n:]]<0,k])))
            print(city,seed,mode,diff,result[seed][mode]['novel']['HR@1'],flush=True)
    (root/'replay.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    for c in sys.argv[1:] or ['NYC','TKY','CA']:run(c)
