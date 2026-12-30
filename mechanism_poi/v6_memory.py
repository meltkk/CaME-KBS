"""NYC V6. A paired intervention on an extra path memory read, not on a person."""
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from numba import njit, prange, set_num_threads
from v4_train import load_data, groups, tuning_users
from v2_fit import DEV, tensor, stats, scale
from departure_data import dist

OUT=Path("runs/departure_v6/NYC")
SEEDS=(3407,12050,2026)
WIDTH=48

@njit(parallel=True)
def scan(q,u,p,t,h,d,same,cat,xy,ids,off,x,context):
    # Every j is an already completed arrival. No next time, availability
    # or target enters either arm. Prefix includes previous sessions.
    for i in prange(len(q)):
        e=q[i]-1
        a=p[e]
        b=e-1 if e>0 and u[e-1]==u[e] else e
        st=off[i]
        slot={np.int64(ids[k]):k for k in range(st,off[i+1])}
        n=off[i+1]-st
        last=np.full(n,-1)
        dy=np.zeros(n)
        tm=t[e]
        prev_gap=np.log1p(tm-t[b])
        user=u[e]
        j=e
        total=np.zeros(7)
        while j>=0 and u[j]==user:
            idx=slot[p[j]]
            k=idx-st
            row=x[idx]
            age=tm-t[j]
            co=np.cos((h[j]-h[e])*np.pi/12.)
            si=np.sin((h[j]-h[e])*np.pi/12.)
            work=(d[j]<5)==(d[e]<5)
            tight=np.exp(9*(co-1))
            row[0]+=co
            row[1]+=si
            row[2]+=work
            row[3]+=d[j]==d[e]
            row[4]+=tight*(1. if si>=0 else .1)
            row[5]+=np.exp(-age/48.)
            row[6]+=np.exp(-age/(30.*24.))
            row[7]+=e-j<16
            row[8]+=e-j<4
            row[9]+=age<.20
            row[10]+=np.exp(-abs(age-24.)/.75)
            row[11]+=np.exp(-abs(age-168.)/1.5)
            row[12]+=np.exp(-abs(age-24.*round(age/24.))/.25)*(age>4)
            row[13]+=np.exp(-abs(age-168.*round(age/168.))/.5)*(age>4)
            row[14]+=np.exp(2*(np.cos((h[j]-h[e]-6.)*np.pi/12.)-1))*(1 if work else .2)
            row[15]+=np.exp(3*(np.cos((h[j]-h[e]-12.)*np.pi/12.)-1))*(1 if work else .2)
            row[16]+=d[j]>=5
            row[17]+=same[j]
            if last[k]<0:
                dy[k]=age
                row[18]=np.log1p(e-j)
                row[19]=np.log1p(age*60.)
                row[20]=np.log1p(dist(xy,p[j],a)*100.)
                row[21]=d[j]==d[e]
            else:
                delta=t[last[k]]-t[j]
                row[22]+=np.exp(-abs(np.log1p(dy[k])-np.log1p(delta))*3.)
                row[23]+=np.exp(-abs(dy[k]-delta)/1.5)
            last[k]=j
            # Path read. Compare fully observed prior routes to the current
            # incoming route at different temporal and geographic resolutions.
            if j>0 and same[j] and u[j-1]==user:
                z=p[j-1]
                r=j-2 if j>=2 and u[j-2]==user else j-1
                leg=t[j]-t[j-1]
                pre=t[j-1]-t[r]
                clock=np.exp(9*(np.cos((h[j-1]-h[e])*np.pi/12.)-1))
                gap=np.exp(-1.6*abs(prev_gap-np.log1p(pre)))
                wk=1. if (d[j-1]<5)==(d[e]<5) else .10
                suf=0
                while suf<6 and j-1-suf>=0 and u[j-1-suf]==user and p[j-1-suf]==p[e-suf]:
                    suf+=1
                near=1/(1+dist(xy,z,a)*4)
                route=1/(1+dist(xy,p[r],p[b])*3)
                aligned=clock*wk*(.1+.9*gap)
                agewt=np.exp(-age/720.)
                row[24]+=near*aligned
                row[25]+=near*route*aligned
                row[26]+=near*route*agewt
                row[27]+=(cat[z]==cat[a])*aligned
                row[28]+=(cat[z]==cat[a])*(cat[p[r]]==cat[p[b]])*clock
                row[29]+=clock*wk*agewt
                row[30]+=aligned
                row[31]+=np.exp(-age/192.)*near*clock
                row[32]+=leg<.25
                row[33]+=leg>12
                row[34]+=suf>0
                row[35]+=suf>1
                row[36]+=suf>2
                row[37]=max(row[37],suf)
                row[38]+=(suf>0)*(leg<.25)
                row[39]+=(suf>0)*(leg>12)
                row[40]+=(suf>0)*clock*wk
                row[41]+=(suf>0)*gap
                row[42]+=(suf>0)*aligned*agewt
                row[43]+=(suf>0)*(d[j-1]==d[e])
                row[44]+=(suf>0)*clock*gap
                row[45]+=(suf>0)*agewt*route
                row[46]+=(suf>0)*(abs(leg-pre)<.25)
                row[47]+=(suf>0)*(same[j-1]==same[e])*gap*wk
                total[0]+=1
                total[1]+=leg<.25
                total[2]+=leg>12
                total[3]+=clock*wk
                total[4]+=clock*wk*(leg<.25)
                total[5]+=clock*wk*(leg>12)
                total[6]+=age<48
            j-=1
        for k in range(7):
            context[i,k]=np.log1p(total[k])
        context[i,7]=np.log1p((tm-t[b])*60)
        context[i,8]=h[e]/24
        context[i,9]=d[e]/6
        context[i,10]=t[e]-t[b]<.25
        context[i,11]=t[e]-t[b]>12
        for k in range(st,off[i+1]):
            for l in range(48):
                if l<18 or l>21:
                    x[k,l]=np.sign(x[k,l])*np.log1p(abs(x[k,l]))


def cache_features(folder,a):
    path=OUT/f"features_{folder.name}.npz"
    if not path.is_file():
        set_num_threads(5)
        ctx=np.zeros((len(a["q"]),12),'f')
        x=np.zeros((len(a["ids"]),WIDTH),'f')
        scan(*(a[k] for k in "q u p t h d same cat xy ids off".split()),x,ctx)
        assert np.isfinite(x).all()
        np.savez(path,x=x.astype('e'),ctx=ctx)
    with np.load(path) as f:
        return f['x'],f['ctx']


class TwinRead(nn.Module):
    """Shared memory with a separately removable retrieval correction."""
    def __init__(self):
        super().__init__()
        self.ctx=nn.Sequential(nn.Linear(44,128),nn.SiLU(),nn.Linear(128,256))
        self.items=nn.Linear(120,128)
        self.base=nn.Sequential(nn.SiLU(),nn.Dropout(.12),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        self.path=nn.Linear(24,64)
        self.state=nn.Linear(128,64)
        self.mix=nn.Sequential(nn.SiLU(),nn.Dropout(.15),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,g,x):
        bias,gate=self.ctx(g).chunk(2,dim=-1)
        v=self.items(x[...,:120])*(1+.65*gate[:,None].tanh())+bias[:,None]
        frozen=self.base(v).squeeze(-1)
        # Same context & weights, only access to the extra 24 route features changes.
        route=self.path(x[...,120:])
        key=self.state(v)
        both=self.mix(torch.stack([key,key+route],dim=0)).squeeze(-1)
        return frozen+both[0],frozen+both[1]


def features(folder,a,weights=None):
    x,c=cache_features(folder,a)
    context=tensor(np.column_stack((a["G"],np.load(folder/"context.npy"),c)))
    inputs=[np.load(folder/n,mmap_mode='r') for n in ("mem.npy","contrast.npy","matched_v4.npy")]
    def block(s):
        return np.column_stack([inputs[0][s,:40],inputs[1][s],inputs[2][s],x[s]])
    st=a['off']
    train=int((a['s'][a['q']]==0).sum())
    if weights is None:
        mu,sd=stats(tensor(block(slice(0,st[train],13))).float())
        gm,gs=stats(context[:train])
    else:
        mu,sd,gm,gs=[weights[k] for k in ("mu","sd","gm","gs")]
    context=scale(context,gm,gs)
    target=torch.empty((st[-1],144),dtype=torch.float16,device=DEV)
    for k in range(0,len(target),90000):
        s=slice(k,k+90000)
        target[s]=scale(tensor(block(s)),mu,sd).clamp(-10,10).half()
    count,start=tensor(np.diff(st)),tensor(st[:-1])
    def forward(net,i,width):
        axis=torch.arange(width,device=DEV)[None]
        valid=axis<count[i,None]
        pos=(start[i,None]+axis).masked_fill(~valid,0)
        off,on=net(context[i],target[pos].float())
        return off.masked_fill(~valid,-torch.inf),on.masked_fill(~valid,-torch.inf),valid
    return forward,dict(mu=mu,sd=sd,gm=gm,gs=gs)

def train():
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    folder,a=load_data("NYC",False)
    assert a['s'].max()==1
    forward,scaling=features(folder,a)
    split=a['s'][a['q']]
    repeat=a['repeat']
    length=np.diff(a['off'])
    train=list(groups(length,np.flatnonzero((split==0)&(repeat>=0))))
    valid=list(groups(length,np.flatnonzero((split==1)&(repeat>=0)&tuning_users(a['u'][a['q']]))))
    y=tensor(repeat)
    print('features ready',round(time.monotonic()-start,2),flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=TwinRead().to(DEV)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.006)
        best=1e9
        for epoch in range(12):
            net.train()
            batches=[]
            for width,ix,size in train:
                batches.extend((width,i) for i in ix[torch.randperm(len(ix),device=DEV)].split(min(size,1024)))
            for j in torch.randperm(len(batches)).tolist():
                width,i=batches[j]
                off,on,_=forward(net,i,width)
                loss=F.cross_entropy(on,y[i])+.45*F.cross_entropy(off,y[i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
                opt.step()
            net.eval()
            with torch.no_grad():
                v=torch.zeros(2,device=DEV)
                n=0
                for width,ix,size in valid:
                    for i in ix.split(size):
                        off,on,_=forward(net,i,width)
                        v+=torch.stack([F.cross_entropy(z,y[i],reduction='sum') for z in [off,on]])
                        n+=len(i)
                loss=float(v[1]/n)
                print(seed,epoch+1,'loss off/on',np.round((v/n).cpu().numpy(),5),round(time.monotonic()-start,1),flush=True)
                if loss<best:
                    best=loss
                    torch.save(dict(model=net.state_dict(),epoch=epoch+1,seed=seed,**scaling),OUT/f'read_{seed}.pt')


@torch.no_grad()
def memory(folder,a,rows,seed):
    w=torch.load(OUT/f'read_{seed}.pt',weights_only=True,map_location=DEV)
    net=TwinRead().to(DEV)
    net.load_state_dict(w['model'])
    net.eval()
    predict,_=features(folder,a,w)
    length=np.diff(a['off'])[rows]
    first=a['off'][rows[0]]
    assert np.all(np.diff(rows)==1) and rows[-1]==len(a['q'])-1
    flat=tensor(a['ids'][first:].astype('int64'))
    output=torch.full((2,len(rows),len(a['cat'])),-torch.inf,device=DEV)
    start=tensor(a['off'][rows]-first)
    ix=tensor(rows)
    for width,index,size in groups(length,np.arange(len(rows))):
        for r in index.split(size):
            off,on,ok=predict(net,ix[r],width)
            loc=(start[r,None]+torch.arange(width,device=DEV)[None])[ok]
            rr=r[:,None].expand_as(ok)[ok]
            output[:,rr,flat[loc]]=torch.stack([off.log_softmax(1)[ok],on.log_softmax(1)[ok]])
    return output

if __name__=="__main__":
    train()
