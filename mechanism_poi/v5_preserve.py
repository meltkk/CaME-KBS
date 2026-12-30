"""Post-hoc validation diagnostic. Keep ALL V4 novel positions and rerank familiar slots."""
import json
import numpy as np
import torch
from v5_choice import (OUT,DEV,PathChoice,evidence,extract,tuning_users,load_data,tensor,
                       values,metrics,paired,truncated_rank)


def rerank(base,choice,seen,k=20):
    """No target read. Return the top k candidate IDs in policy order."""
    old=base.topk(k,dim=1).indices
    replace=seen.gather(1,old)
    priority=choice.masked_fill(~seen,-torch.inf).topk(k,dim=1).indices
    slot=(replace.long().cumsum(1)-1).clamp_min(0)
    result=torch.where(replace,priority.gather(1,slot),old)
    assert (seen.gather(1,result)==replace).all()
    assert (result.sort(1).values.diff(dim=1)>0).all()
    return result


@torch.no_grad()
def audit(a,folder,rows,seed,check):
    base,group,habit,model=extract(seed,folder,a,rows)
    flow,origin,demand,ctx=evidence(a,folder,rows,model)
    net=PathChoice(ctx.shape[1]).to(DEV)
    net.load_state_dict(torch.load(OUT/f"pilot_{seed}.pt",weights_only=True,map_location=DEV))
    net.eval()
    geo=model.xy
    y=tensor(a['p'][a['q'][rows]])
    record=[]
    for i in tensor(np.flatnonzero(check)).split(384):
        z=origin[i]
        spatial=(geo[z,0:1]-geo[:,0]).hypot(geo[z,1:2]-geo[:,1]).log1p()
        pred=net(base[i],group[i],model.cat,len(model.sizes),ctx[i],demand[i],spatial,
                 habit[i].float(),flow[z].log1p(),flow.T[z].log1p())
        ordered=rerank(base[i],pred,group[i]!=2)
        hit=ordered==y[i,None]
        rank=torch.where(hit.any(1),hit.long().argmax(1)+1,21)
        previous=truncated_rank(base[i],y[i])
        grp=group[i].gather(1,y[i,None]).flatten()
        assert torch.equal(previous[grp==2],rank[grp==2])
        record.append(torch.stack((previous,rank,grp),1))
    return torch.cat(record).cpu().numpy()


def main():
    folder,a=load_data('NYC')
    assert a["s"].max()==1
    rows=np.flatnonzero(a["s"][a["q"]]==1)
    uid=a["u"][a["q"][rows]]
    check=~tuning_users(uid)
    seeds=(3407,12050,2026)
    r=np.array([audit(a,folder,rows,s,check) for s in seeds])
    group=r[0,:,2]
    d=dict(seeds=seeds)
    for k,m in [('all',group>=0),('recent',group==0),('long',group==1),('new',group==2)]:
        old=values(r[:,m,0])
        new=values(r[:,m,1])
        d[k]=dict(v4=metrics(old.mean(0)),protected=metrics(new.mean(0)),
                  delta=paired(new.mean(0),old.mean(0),uid[check][m]),
                  ndcg10_per_seed_delta=(new-old).mean(1)[:,3].tolist())
        print(k,d[k]["delta"]["NDCG@10"],flush=True)
    (OUT/'nyc_preserve.json').write_text(json.dumps(d,indent=2))


if __name__=='__main__':
    main()

