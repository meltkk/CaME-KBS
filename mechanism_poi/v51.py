"""NYC balanced long-memory and discovery policy. Validate -> immutable lock -> test.

The comparison is on all held-out rows with the same V4/V5 scores. Only the
selected policy is evaluated on test. Development labels never enter logits.
"""
import argparse
import hashlib
import itertools
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from v4_data import cache, prepare
from v4_rank import checkpoints
from v5_choice import (ROOT, DEV, PathChoice, evidence, extract, load_data, tensor,
                       values, metrics, paired)
from v51_expert import OUT, SEEDS, conditional
from v5_preserve import rerank

LOCK=OUT/"frozen.json"
NAMES=("all","recent","long","new")
V5=ROOT.parent/"departure_v5"
# w_long, exploration bias, conditional expert mixing. The neutral point is V4.
GRID=list(itertools.product((0.,.12,.24,.36,.5), (0.,.35,.7,1.05,1.4), (0.,.4,.8)))
CITY="NYC"


def fingerprint():
    paths=list(Path("mechanism_poi").glob("v51*.py"))
    for file in ("v4_data","v4_rank","v4_train","v4_memory","v4_semantic","v4_portable",
                 "v5_choice","v5_preserve","departure_data","v3_discovery","v3_replay",
                 "v2_fit","v2_history","departure_results","departure_rank"):
        paths.append(Path("mechanism_poi")/(file+".py"))
    for seed in SEEDS:
        paths.extend(checkpoints(CITY,seed)[1].values())
        paths.extend([V5/f"pilot_{seed}.pt",OUT/f"novel_{seed}.pt",ROOT/CITY/f"policy_{seed}.json"])
    paths.append(Path("runs/benchmark/NYC/protocol.json"))
    return {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def machine():
    return dict(host=platform.node(),platform=platform.platform(),python=platform.python_version(),
                pytorch=str(torch.__version__),device=DEV,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if DEV=="cuda" else None,
                utc=datetime.now(timezone.utc).isoformat())


def components(base,choice,group,head,novel):
    recent=group==0
    long=group==1
    new=group==2
    assert new.gather(1,head).all()
    # A correction for old POIs based on learned V5 context, with bounded magnitude.
    boost=(1.+(choice-base).clamp(-.7,.7))
    # Recompute the discovery distribution among never-seen POIs only.
    prior=base.masked_fill(~new,-torch.inf)
    logmass=prior.logsumexp(1,keepdim=True)
    lift=(novel-(base.gather(1,head)-logmass)).clamp(-2.,2.)
    delta=torch.zeros_like(base).scatter_(1,head,lift)
    # Preserve the V4 novelty mass initially; apply separate ranking utility below.
    propensity=logmass.exp()
    confidence=.65+.35*(propensity/.35).clamp_max(1.)
    return recent,long,new,boost,prior,logmass,delta,confidence


def pools(base,choice,group,head,novel,grid):
    recent,long,new,boost,prior,logmass,delta,confidence=components(base,choice,group,head,novel)
    a=base.masked_fill(~recent,-torch.inf).topk(20,dim=1)
    b={u:(base+u*boost).masked_fill(~long,-torch.inf).topk(20,dim=1) for u in set(z[0] for z in grid)}
    c={}
    for w in set(z[2] for z in grid):
        adjusted=prior+w*delta
        if w:
            adjusted=adjusted-adjusted.logsumexp(1,keepdim=True)+logmass
        c[w]=adjusted.topk(20,dim=1)
    # Exact top-20 merge. Each group outside its first 20 cannot win any slot.
    for u,v,w in grid:
        score=torch.cat([a.values,b[u].values,c[w].values+v*confidence],1)
        idx=torch.cat([a.indices,b[u].indices,c[w].indices],1)
        pos=score.topk(20,dim=1).indices
        yield idx.gather(1,pos)


def ranks(x,target):
    match=x==target[:,None]
    return torch.where(match.any(1),match.long().argmax(1)+1,21)


@torch.no_grad()
def score(folder,a,seed,test,grid):
    t0=time.monotonic()
    rows=np.flatnonzero(a["s"][a["q"]]>0)
    use=np.flatnonzero(a["s"][a["q"][rows]]==(2 if test else 1))
    query=rows[use]
    base,group,habit,model=extract(seed,folder,a,rows)
    flow,origin,demand,ctx=evidence(a,folder,rows,model)
    net=PathChoice(ctx.shape[1]).to(DEV)
    net.load_state_dict(torch.load(V5/f"pilot_{seed}.pt",map_location=DEV,weights_only=True))
    net.eval()
    head,novel=conditional(folder,a,rows,seed)
    geo=model.xy
    saved={k:[] for k in ("v4","v5","v51","protected","no_expert")}
    eval_ranks=[]
    groups_y=[]
    for i in tensor(use).split(384):
        z=origin[i]
        spatial=(geo[z,0:1]-geo[:,0]).hypot(geo[z,1:2]-geo[:,1]).log1p()
        b,g=base[i],group[i]
        choice=net(b,g,model.cat,len(model.sizes),ctx[i],demand[i],spatial,habit[i].float(),
                   flow[z].log1p(),flow.T[z].log1p())
        old=b.topk(20,dim=1).indices
        prev=choice.topk(20,dim=1).indices
        assert torch.isfinite(choice).all()
        if test:
            u,v,w=grid[0]
            final,ablation=list(pools(b,choice,g,head[i],novel[i],[grid[0],(u,v,0.)]))
            saved["v51"].append(final.cpu().numpy())
            saved["protected"].append(rerank(b,choice,g!=2).cpu().numpy())
            saved["no_expert"].append(ablation.cpu().numpy())
        saved["v4"].append(old.cpu().numpy())
        saved["v5"].append(prev.cpu().numpy())
        y=tensor(a["p"][a["q"][rows[i.cpu().numpy()]]])
        groups_y.append(g.gather(1,y[:,None]).flatten().cpu().numpy())
        if not test:
            batch=[ranks(out,y) for out in pools(b,choice,g,head[i],novel[i],grid)]
            # Align the neutral point exactly to the baseline tie break.
            batch[0]=ranks(old,y)
            eval_ranks.append(torch.stack(batch).cpu().numpy())
    target=a["p"][a["q"][query]]
    grp=np.concatenate(groups_y)
    assert np.array_equal(grp==2,a["repeat"][query]<0)
    output=dict(query=query,group=grp,uid=a['u'][a['q'][query]],target=target)
    for key,v in saved.items():
        if v:
            item=np.concatenate(v)
            assert np.all(np.diff(np.sort(item,axis=1),axis=1)>0)
            output[key]=item.astype("i")
    if not test:
        ref=np.load(ROOT/CITY/f"val_{seed}.npz")["selected"]
        output["ranks"]=np.concatenate(eval_ranks,axis=1)
        mismatch=int(sum(ref!=output["ranks"][0]))
        print("V4 val rank mismatch",mismatch,flush=True)
        assert mismatch<=2
    print("seed",seed,"rows",len(target),"seconds",round(time.monotonic()-t0,2),flush=True)
    return output


def measurements(y,order):
    hits=(y[:,None]==order)
    return values(np.where(hits.any(1),hits.argmax(1)+1,21))


def choose(outputs):
    group=outputs[0]["group"]
    mask=[group>=0,group==0,group==1,group==2]
    avg=np.stack([values(o["ranks"]) for o in outputs]).mean(0)
    scores=np.stack([avg[:,m].mean(1) for m in mask],axis=1)
    delta=scores-scores[:1]
    # Focus on both tasks, not just the dominant recent-revisit segment.
    # Overall NDCG & HR@10 guardrails and recent-revisit NDCG guardrail in pp.
    eligible=[]
    table=[]
    for j,(u,v,w) in enumerate(GRID):
        total,short,long,new=delta[j]
        valid=(total[3]>=-.18 and total[1]>=-.35 and total[0]>=-.30 and short[3]>=-1.40
               and min(long[3],new[3],long[1],new[1])>=0.)
        merit=min(long[3],new[3])+.20*(long[3]+new[3])+.30*total[3]+.08*total[1]
        if valid:
            eligible.append((float(merit),j))
        table.append(dict(policy=(u,v,w),eligible=bool(valid),merit=float(merit),
                          scores={k:dict(zip(("HR@1","HR@10","HR@20","NDCG@10","NDCG@20"),m.tolist()))
                                  for k,m in zip(NAMES,scores[j])}))
    _,j=max(eligible)
    return j,table


def compare(outputs):
    group=outputs[0]["group"]
    uid=outputs[0]["uid"]
    for out in outputs:
        for k in ("group","query","uid","target"):
            assert np.array_equal(out[k],outputs[0][k])
    report={}
    for label,mask in zip(NAMES,(group>=0,group==0,group==1,group==2)):
        raw={key:np.stack([measurements(o["target"],o[key])[mask] for o in outputs])
             for key in ("v4","v5","v51","protected","no_expert")}
        mean={k:v.mean(0) for k,v in raw.items()}
        info={k:metrics(v) for k,v in mean.items()}
        info.update(n=int(mask.sum()),users=int(len(np.unique(uid[mask]))),
                    delta={k:paired(mean["v51"],v,uid[mask]) for k,v in mean.items() if k!="v51"},
                    per_seed={k:[metrics(z) for z in v] for k,v in raw.items()})
        report[label]=info
        print(label,info["n"],"vs V4",info["delta"]["v4"]["NDCG@10"],flush=True)
    return report


def main(test):
    start=time.monotonic()
    meta=machine()
    if DEV!="cuda":
        raise RuntimeError("This benchmark was requested on CUDA")
    torch.cuda.reset_peak_memory_stats()
    if test:
        lock=json.loads(LOCK.read_text())
        if lock["fingerprint"]!=fingerprint():
            raise ValueError("Weights or source changed since validation")
        grid=[tuple(lock["selected"])]
        print("LOCK",grid,hashlib.sha256(LOCK.read_bytes()).hexdigest(),flush=True)
    else:
        if LOCK.exists():
            raise FileExistsError("Locked policy already exists. Preserve the original run.")
        grid=GRID
    if not (cache(CITY,test)/"ready.json").exists():
        prepare(CITY,test)
    folder,a=load_data(CITY,test)
    ready=json.loads((folder/"ready.json").read_text())
    if test:
        if not all(ready['sha256'].get(k)==v for k,v in lock['inputs'].items()) or ready['categories']!=lock['categories']:
            raise ValueError("Changed input catalog or files")
    outputs=[score(folder,a,s,test,grid) for s in SEEDS]
    meta.update(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                seconds_including_preparation=time.monotonic()-start)
    if not test:
        j,table=choose(outputs)
        config=dict(machine=meta,inputs=ready['sha256'],categories=ready['categories'],seeds=SEEDS,
                    fingerprint=fingerprint(),selected=GRID[j],entry=j,validation=table[j],baseline=table[0],
                    auxiliary=["protected","no_expert"],grid_size=len(table))
        print(json.dumps(config['validation'],indent=2),flush=True)
        (OUT/"validation.json").write_text(json.dumps(table,indent=2))
        LOCK.write_text(json.dumps(config,indent=2))
    else:
        for seed,out in zip(SEEDS,outputs):
            np.savez(OUT/f"test_{seed}.npz",**out)
        report=compare(outputs)
        report.update(machine=meta,lock_sha256=hashlib.sha256(LOCK.read_bytes()).hexdigest(),
                      data=ready["sha256"],policy=grid[0],seeds=SEEDS)
        (OUT/"result.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test",action="store_true")
    main(**vars(cli.parse_args()))

