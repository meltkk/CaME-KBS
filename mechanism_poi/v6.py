"""Frozen NYC V6 experiments. Always run from project root with python -B."""
from pathlib import Path
import json,time,itertools,hashlib,argparse
import numpy as np
import torch
from v51 import (V5, PathChoice, evidence, extract, load_data, DEV, tensor, machine,
                 fingerprint as previous_fingerprint, ranks, values, metrics)
from v4_train import tuning_users
from v6_memory import SEEDS, OUT, memory
from v6_explore import scores as peer_scores

LOCK=OUT/"frozen.json"
GAMES=("all","recent","long","new")
# Same weights for all seeds. Validation selection over return blend, exploration
# blend, early utility, novel utility. Compensation is not applied within a group.
GRID=list(itertools.product((.35,.60,.85),(0.,.55,1.),(0.,.075,.15,.225),(0.,.2,.4,.6,.8)))
FOLDER=Path("runs/departure_v4/NYC")
def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()

def stamp():
    manifest=previous_fingerprint()
    previous=json.loads(Path("runs/departure_v51/NYC/frozen.json").read_text())
    if manifest!=previous["fingerprint"]:
        raise ValueError("Earlier checkpoint or code has changed")
    paths=[Path("mechanism_poi")/(s+".py") for s in
           ("v6","v6_explore","v6_memory","check_v6","age_diagnostics")]
    paths.append(Path("runs/departure_v2/NYC/lock.json"))
    for seed in SEEDS:
        paths += [OUT/f'read_{seed}.pt',OUT/'explore'/f'expert_{seed}.pt']
    manifest.update({p.as_posix():digest(p) for p in paths})
    return manifest


@torch.no_grad()
def choice_scores(b,g,hist,model,folder,a,rows,seed):
    flow,origin,demand,ctx=evidence(a,folder,rows,model)
    net=PathChoice(ctx.shape[1]).to(DEV)
    net.load_state_dict(torch.load(V5/f'pilot_{seed}.pt',weights_only=True,map_location=DEV))
    net.eval()
    geo=model.xy
    c=torch.empty_like(b)
    for i in torch.arange(len(b),device=DEV).split(384):
        z=origin[i]
        spatial=(geo[z,0:1]-geo[:,0]).hypot(geo[z,1:2]-geo[:,1]).log1p()
        c[i]=net(b[i],g[i],model.cat,len(model.sizes),ctx[i],demand[i],spatial,
                 hist[i].float(),flow[z].log1p(),flow.T[z].log1p())
    return c


def redistribute(prior,new,weight):
    """Log-linear blend on common support, conserving that set's probability mass."""
    if weight==0:
        return prior
    ok=prior.isfinite()
    if not torch.equal(ok,new.isfinite()) or not ok.any(1).all():
        raise ValueError("Distribution mismatch")
    x=(1-weight)*prior+weight*new if weight<1. else new
    return x.log_softmax(1)+prior.logsumexp(1,keepdim=True)


def prepare_pool(base,choice,g,read,head,peer,configs):
    # Keep the return and discovery masses from V4. Use a bounded V5 residual
    # for relative return probabilities. Keep the non-head discovery tail.
    seen=g!=2
    if seen.gather(1,head).any() or not torch.equal(seen,read.isfinite()):
        raise ValueError("Non-prefix group")
    old=base.masked_fill(~seen,-torch.inf)
    warm=redistribute(old,choice.masked_fill(~seen,-torch.inf),.5)
    novel=base.masked_fill(seen,-torch.inf)
    prior=base.gather(1,head)
    early={}
    for m in set(z[0] for z in configs):
        u=redistribute(warm,read,m)
        early[m]=tuple(u.masked_fill(g!=k,-torch.inf).topk(20,dim=1) for k in (0,1))
    rare={}
    for w in set(z[1] for z in configs):
        p=redistribute(prior,peer,w)
        rare[w]=novel.scatter(1,head,p).topk(20,dim=1)
    return early,rare


def merge(early,rare,cfg):
    m,w,l,e=cfg
    x,y=early[m]
    z=rare[w]
    score=torch.cat([x.values,y.values+l,z.values+e],1)
    items=torch.cat([x.indices,y.indices,z.indices],1)
    top=items.gather(1,score.topk(20,dim=1).indices)
    return top


@torch.no_grad()
def run_seed(folder,a,seed,test,configs):
    begin=time.monotonic()
    rows=np.flatnonzero(a['s'][a['q']]>0)
    take=np.flatnonzero(a['s'][a['q'][rows]]==(2 if test else 1))
    query=rows[take]
    b,g,hist,model=extract(seed,folder,a,rows)
    c=choice_scores(b,g,hist,model,folder,a,rows,seed)
    del hist, model
    read=memory(folder,a,rows,seed)
    head,peer=peer_scores(folder,a,rows,seed)
    grp=[]
    records={}
    def save(key,val):
        records.setdefault(key,[]).append(val.cpu().numpy())
    for i in tensor(take).split(768):
        x,v,t=b[i],c[i],g[i]
        hd,pr=head[i],peer[i]
        best,rare=prepare_pool(x,v,t,read[1,i],hd,pr,configs)
        if test:
            cfg=configs[0]
            m,w,l,e=cfg
            off,raw=prepare_pool(x,v,t,read[0,i],hd,pr,[(m,0.,l,e)])
            save("v6",merge(best,rare,cfg))
            save("control",merge(off,raw,(m,0.,l,e)))
            save("no_read",merge(off,rare,cfg))
            save("no_peer",merge(best,raw,(m,0.,l,e)))
            save("no_bonus",merge(best,rare,(m,w,0.,0.)))
            save("novel_only",rare[w].indices)
            save("novel_control",raw[0.].indices)
        # Labels are gathered after scoring every candidate.
        target=tensor(a['p'][a['q'][rows[i.cpu().numpy()]]])
        grp.append(t.gather(1,target[:,None]).flatten().cpu().numpy())
        save("v4",x.topk(20,dim=1).indices)
        save("v5",v.topk(20,dim=1).indices)
        if not test:
            save("allranks",torch.stack([ranks(merge(best,rare,z),target) for z in configs],1))
    group=np.concatenate(grp)
    assert np.array_equal(group==2,a["repeat"][query]<0)
    out=dict(query=query,uid=a['u'][a['q'][query]],target=a['p'][a['q'][query]],group=group)
    for key,parts in records.items():
        val=np.concatenate(parts).astype('i')
        if key!='allranks':
            assert np.all(np.diff(np.sort(val,axis=1),axis=1)>0)
        out[key]=val
    print(seed,'test' if test else 'dev',len(take),round(time.monotonic()-begin,2),flush=True)
    return out


def rank_np(o,k):
    hit=o[k]==o['target'][:,None]
    return np.where(hit.any(1),hit.argmax(1)+1,21)


def masks(group):
    return [group>=0,group==0,group==1,group==2]


def val_table(results):
    first=results[0]
    group=first['group']
    tune=tuning_users(first['uid'])
    scores=np.stack([values(o['allranks']) for o in results]).mean(0)
    baseline={k:np.mean([values(rank_np(o,k)) for o in results],0) for k in ['v4','v5']}
    def show(z,m):
        return {k:metrics(z[f&m]) for k,f in zip(GAMES,masks(group))}
    report={}
    for label,which in [('dev',tune),('check',~tune),('all',group>=0)]:
        report[label]={k:show(y,which) for k,y in baseline.items()}
        report[label]['options']=[dict(policy=p,scores=show(scores[:,i],which)) for i,p in enumerate(GRID)]
    return report


def select(table):
    dev=table["all"]
    for row in dev['options']:
        dif={k:{m:row['scores'][k][m]-dev['v4'][k][m] for m in dev['v4'][k]} for k in GAMES}
        total,short,long,new=[dif[k] for k in GAMES]
        row["delta"]=dif
        row["eligible"]=bool(total["NDCG@10"]>=0. and total["HR@10"]>=-.10
              and short["NDCG@10"]>=-.60 and long["NDCG@10"]>=0
              and new["NDCG@10"]>=0 and min(long["HR@10"],new["HR@10"])>=0)
        row['merit']=float(total['NDCG@10']+.22*total['HR@10']+.09*total['HR@1']
              +.12*min(long['NDCG@10'],new['NDCG@10'])+.04*min(new['HR@10'],long['HR@10']))
    choices=[row for row in dev['options'] if row['eligible']]
    print("eligible",len(choices),flush=True)
    if not choices:
        return None
    return max(choices,key=lambda z:z['merit'])


def main(test):
    if DEV!='cuda':
        raise RuntimeError('CUDA required')
    meta=machine()
    t0=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    if test:
        lock=json.loads(LOCK.read_text())
        if lock["stamp"]!=stamp():
            raise ValueError("Changed model or source")
        configs=[tuple(lock['selected'])]
        print('LOCK',configs,digest(LOCK),flush=True)
    else:
        if LOCK.exists(): raise FileExistsError("Preserve the frozen run")
        configs=GRID
    folder,a=load_data('NYC',test)
    protocol=json.loads(Path('runs/benchmark/NYC/protocol.json').read_text())
    ready=json.loads((folder/'ready.json').read_text())
    assert all(protocol['sha256'][k]==v for k,v in ready['sha256'].items())
    assert len(a['cat'])==5069 and len(ready["sha256"])==2+int(test)
    results=[run_seed(folder,a,s,test,configs) for s in SEEDS]
    for o in results:
        assert all(np.array_equal(o[k],results[0][k]) for k in ('uid','group','query','target'))
    meta.update(peak_MiB=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-t0)
    if test:
        for s,o in zip(SEEDS,results):
            np.savez(OUT/f'test_{s}.npz',**o)
        info=dict(lock=digest(LOCK),machine=meta,policy=configs[0],inputs=ready["sha256"])
        for k in ("v4","v5","control","no_read","no_peer","no_bonus","v6"):
            per=np.stack([values(rank_np(o,k)) for o in results])
            info[k]={label:metrics(per.mean(0)[m]) for label,m in zip(GAMES,masks(results[0]['group']))}
            print(k,info[k]['all'],flush=True)
        (OUT/'result.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    else:
        tab=val_table(results)
        selected=select(tab)
        (OUT/'development.json').write_text(json.dumps(tab,indent=2,allow_nan=False))
        if selected is None: return
        print(selected,flush=True)
        record=dict(machine=meta,selected=selected['policy'],choice=selected,stamp=stamp(),
                    seeds=SEEDS,grid=len(GRID),inputs=ready['sha256'],development=digest(OUT/'development.json'))
        LOCK.write_text(json.dumps(record,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    main(**vars(p.parse_args()))

