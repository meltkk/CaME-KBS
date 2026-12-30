"""NYC V7: predict the next record before and after observing the origin.
The new state increment is predictive. It is not an estimate of a user's
response to forcing them to visit a different place.
"""
from pathlib import Path
import json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from numba import njit
from v4_train import load_data, groups, tuning_users
from v2_fit import tensor, DEV, stats, scale
from v6_memory import cache_features, SEEDS

OUT=Path("runs/departure_v7/NYC")
LENGTH=32
D=64

@njit
def observations(u,p,t,h,d,cat,xy,same):
    # State at index j ends at j. Prefix-scan only, independent of outcome rows.
    n=len(p)
    x=np.zeros((n,25),'f')
    status=np.zeros(n,np.int64)
    distbin=np.zeros(n,np.int64)
    timebin=np.zeros(n,np.int64)
    hist=np.zeros(len(cat),np.int64)
    last=np.full(len(cat),-1)
    for j in range(n):
        if not j or u[j]!=u[j-1]:
            hist[:]=0
            last[:]=-1
            start=j
            count=0
            sessions=0
        z=p[j]
        before=last[z]
        status[j]=2 if before<0 else int(j-before>16)
        if before<0:
            count+=1
        if not same[j]: sessions+=1
        delta=0.
        dist=0.
        row=x[j]
        row[0]=np.sin(np.pi*h[j]/12)
        row[1]=np.cos(np.pi*h[j]/12)
        row[2]=np.sin(np.pi*d[j]/3.5)
        row[3]=np.cos(np.pi*d[j]/3.5)
        row[4]=d[j]>=5
        row[5]=same[j]
        row[6]=np.log1p(hist[z])/3
        row[7]=np.log1p(j-start)/6
        row[8]=(count+1)/(j-start+3)
        row[9]=np.log1p(sessions)/4
        row[10]=np.log1p(t[j]-t[start])/8
        if before>=0:
            row[11]=np.log1p(j-before)/5
            row[12]=np.log1p(t[j]-t[before])/7
        row[13+status[j]]=1.
        if j>start:
            delta=t[j]-t[j-1]
            prev=p[j-1]
            dx=xy[z,0]-xy[prev,0]
            dy=xy[z,1]-xy[prev,1]
            dist=np.hypot(dx,dy)
            row[16]=dx/(dist+.05)
            row[17]=dy/(dist+.05)
            row[18]=np.log1p(dist*10)/5
            row[19]=np.log1p(delta*60)/6
            row[20]=cat[z]==cat[prev]
            row[21]=z==prev
            row[22]=delta<.1
            row[23]=np.log1p(dist/(.02+delta))/5
            row[24]=delta>12
        timebin[j]=int(delta>.1)+int(delta>1)+int(delta>4)+int(delta>12)+int(delta>24)
        distbin[j]=int(dist>.15)+int(dist>1)+int(dist>4)+int(dist>12)
        last[z]=j
        hist[z]+=1
    return x,status,distbin,timebin


class Intent(nn.Module):
    def __init__(self,ncat):
        super().__init__()
        self.ncat=ncat
        self.role=nn.Embedding(ncat,20)
        self.event=nn.Sequential(nn.Linear(45,D),nn.SiLU(),nn.Dropout(.10))
        self.seq=nn.GRU(D,D,batch_first=True)
        self.pre=nn.Sequential(nn.Linear(D,D),nn.LayerNorm(D))
        self.expected=nn.Linear(D,ncat+14)
        self.mix=nn.Linear(2*D+4,D)
        self.change=nn.Sequential(nn.Linear(2*D+4,D),nn.SiLU(),nn.Linear(D,D))
        self.post=nn.LayerNorm(D)
        self.forecast=nn.Linear(D,ncat+14)
        self.context=nn.Linear(44,2*96)
        self.person=nn.Linear(D,2*96,bias=False)
        self.item=nn.Linear(144+20,96)
        self.local=nn.Sequential(nn.SiLU(),nn.Dropout(.12),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.attend=nn.Linear(D,D)
        self.path=nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,1))
        self.strength=nn.Linear(D,1)

    def pieces(self,x):
        return x.split((self.ncat,3,5,6),-1)

    def encode(self,token,cat,valid,obs):
        # Prefix excludes every field of the last event until the update.
        x=self.event(torch.cat([token,self.role(cat)],-1))*valid[...,None]
        seq,_=self.seq(x[:,:-1])
        prior=self.pre(seq[:,-1])
        prediction=self.expected(prior)
        surprise=torch.cat([-piece.log_softmax(-1).gather(1,lab[:,None])
                      for piece,lab in zip(self.pieces(prediction),obs)],1)
        update=torch.cat((prior,x[:,-1],surprise.detach().clamp_max(8)),1)
        gate=torch.sigmoid(self.mix(update))
        posterior=self.post(prior+gate*self.change(update))
        states=torch.stack([prior,posterior])
        return states,self.forecast(states),prediction,seq,gate

    def forward(self,token,cat,valid,obs,position,context,item,cand_cat):
        states,pred,exp,seq,gate=self.encode(token,cat,valid,obs)
        rel=(self.attend(states)[:,:,None]*seq[None]).sum(-1)/8.
        # Votes from episodes with the same candidate in the earlier history.
        # position refers to a visible POI slot, with width used for padding.
        width=item.size(1)
        att=rel.masked_fill(~valid[None,:,:-1],-1.e3).softmax(-1)*valid[None,:,:-1]
        votes=att.new_zeros((2,len(cat),width+1)).scatter_add_(2,position[:,:-1].expand_as(att),att)
        votes=(votes[:,:,:width]*40).log1p()
        z=self.item(torch.cat([item,self.role(cand_cat)],-1))
        b,g=(self.context(context)[None]+self.person(states)).chunk(2,-1)
        rep=z[None]*(1+.60*g.tanh()[:,:,None])+b[:,:,None]
        score=self.local(rep).squeeze(-1)
        cats,reg,rg,wait=self.pieces(pred)
        target_role=cats.log_softmax(-1).gather(2,cand_cat.expand(2,-1,-1))
        direct=torch.stack((target_role.clamp_min(-10),votes,*(item[:,:,k].expand_as(votes)
             for k in [0,2,4,6,8,11,24])),dim=-1)
        score=score+self.path(direct).squeeze(-1)+.5*torch.tanh(self.strength(states))*votes
        return score,pred,exp,gate


class Batch:
    def __init__(self,folder,a,state=None):
        self.a=a
        x,extra=cache_features(folder,a)
        context=tensor(np.column_stack((a['G'],np.load(folder/'context.npy'),extra)))
        src=[np.load(folder/name,mmap_mode='r') for name in ('mem.npy','contrast.npy','matched_v4.npy')]
        def block(s):
            return np.column_stack([src[0][s,:40],src[1][s],src[2][s],x[s]])
        off=a['off']
        train=int((a['s'][a['q']]==0).sum())
        if state is None:
            mu,sd=stats(tensor(block(slice(0,off[train],13))).float())
            gm,gs=stats(context[:train])
        else:
            mu,sd,gm,gs=[state[k] for k in ('mu','sd','gm','gs')]
        self.scaling=dict(mu=mu,sd=sd,gm=gm,gs=gs)
        self.context=scale(context,gm,gs)
        self.x=torch.empty((off[-1],144),dtype=torch.float16,device=DEV)
        for k in range(0,len(self.x),60000):
            s=slice(k,k+60000)
            self.x[s]=scale(tensor(block(s)),mu,sd).half()
        self.cols=tensor(np.diff(off))
        self.off=tensor(off[:-1])
        self.uid=tensor(a['u'])
        self.q=tensor(a['q'])
        self.ids=tensor(a['ids']).long()
        self.p=tensor(a['p']).long()
        self.cat=tensor(a['cat']).long()
        obs=observations(*(a[k] for k in 'u p t h d cat xy same'.split()))
        self.token=tensor(obs[0])
        self.signals=[self.cat[self.p]]+[tensor(v) for v in obs[1:]]
        self.length=np.diff(off)
        self.ncat=int(max(a['cat']))+1

    def predict(self,net,i,w):
        end=self.q[i]-1
        raw=end[:,None]-torch.arange(LENGTH-1,-1,-1,device=DEV)[None]
        loc=raw.clamp_min(0)
        valid=(raw>=0)&(self.uid[loc]==self.uid[end,None])
        mid=self.p[loc]
        span=torch.arange(w,device=DEV)[None]
        ok=span<self.cols[i,None]
        lookup=(self.off[i,None]+span).masked_fill(~ok,0)
        cand=self.ids[lookup]
        pos=((mid[:,:,None]==cand[:,None])&ok[:,None]).float().argmax(2)
        pos=pos.masked_fill(~valid,w)
        y,pred,exp,gate=net(self.token[loc],self.cat[mid],valid,
             [z[end] for z in self.signals],pos,self.context[i],self.x[lookup].float(),self.cat[cand])
        return y.masked_fill(~ok[None],-torch.inf),pred,exp,gate,ok,cand


def train(seeds=SEEDS):
    OUT.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    folder,a=load_data('NYC')
    assert a['s'].max()==1
    data=Batch(folder,a)
    q=a['q']
    label=tensor(a['repeat']).long()
    tr=list(groups(data.length,np.flatnonzero(a['s'][q]==0),budget=31000))
    val=list(groups(data.length,np.flatnonzero((a['s'][q]==1)&tuning_users(a['u'][q])),budget=30000))
    print('observations and features ready',time.monotonic()-t,flush=True)
    for seed in seeds:
        torch.manual_seed(seed)
        model=Intent(data.ncat).to(DEV)
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.008)
        def batchloss(i,w):
            score,pred,exp,_,_,_=data.predict(model,i,w)
            out=data.q[i]
            y=label[i]
            cond=torch.stack([F.cross_entropy(s,y,ignore_index=-1,reduction='sum') for s in score])
            loss=(.34*cond[0]+cond[1])/len(i)
            terms=[]
            for z,arrive,forecast,coef in zip(data.signals,model.pieces(exp),model.pieces(pred),(.16,.48,.12,.10)):
                goal=z[out]
                post=F.cross_entropy(forecast[1],goal)
                pre=F.cross_entropy(forecast[0],goal)
                loss=loss+coef*(post+.5*pre+.4*F.cross_entropy(arrive,z[out-1]))
                terms.append(post.detach()*len(i))
            return loss,torch.stack([cond[1].detach(),*terms])
        best=1e9
        for epoch in range(9):
            if epoch==6: opt.param_groups[0]['lr']=.001
            model.train()
            batches=[]
            for w,index,size in tr:
                batches.extend((w,i) for i in index[torch.randperm(len(index),device=DEV)].split(min(size,768)))
            for j in torch.randperm(len(batches)).tolist():
                w,i=batches[j]
                opt.zero_grad(set_to_none=True)
                loss,_=batchloss(i,w)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
            model.eval()
            with torch.no_grad():
                scores=torch.zeros(5,device=DEV)
                n=0
                for w,index,size in val:
                    for i in index.split(min(size,768)):
                        scores+=batchloss(i,w)[1]
                        n+=len(i)
                values=scores.cpu().numpy()/n
                value=values @ np.array([1,.08,.5,.05,.05])
                print(seed,epoch+1,np.round(values,5),round(time.monotonic()-t,1),flush=True)
                if value<best:
                    best=value
                    torch.save(dict(seed=seed,epoch=epoch+1,ncat=data.ncat,net=model.state_dict(),
                         **data.scaling),OUT/f'intent_{seed}.pt')


@torch.no_grad()
def inference(folder,a,query,seed):
    w=torch.load(OUT/f'intent_{seed}.pt',weights_only=True,map_location=DEV)
    data=Batch(folder,a,w)
    model=Intent(w['ncat']).to(DEV)
    model.load_state_dict(w['net'])
    model.eval()
    out=torch.full((2,len(query),len(a['cat'])),-torch.inf,device=DEV)
    signal=torch.empty((2,len(query),w['ncat']+14),device=DEV)
    ix=tensor(query)
    gates=torch.empty(len(query),device=DEV)
    for width,index,bs in groups(data.length[query],np.arange(len(query)),budget=30000):
        for r in index.split(min(768,bs)):
            score,pred,exp,gate,ok,cand=data.predict(model,ix[r],width)
            row=r[:,None].expand_as(ok)[ok]
            out[:,row,cand[ok]]=score.log_softmax(-1)[:,ok]
            signal[:,r]=torch.cat([x.log_softmax(-1) for x in model.pieces(pred)],2)
            gates[r]=gate.mean(1)
    # Only used by the audit, never passed back to scoring.
    labels=torch.stack([z[data.q[ix]] for z in data.signals],1)
    return out,model.pieces(signal),gates,labels

if __name__=='__main__':
    train()
