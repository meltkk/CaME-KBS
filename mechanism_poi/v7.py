"""NYC V7. Fit -> evaluate V6/V5.1-relative constraints on validation -> freeze -> test.
Start from the project root. A locked policy may be replayed but never reselected.
"""
from pathlib import Path
import argparse,json,time,itertools
import numpy as np
import torch
import v6
from balanced_rank import balanced_scores
from v51 import machine, values, metrics, ranks
from v4_train import load_data,tuning_users
from v2_fit import tensor,DEV
from v7_intent import inference,OUT,SEEDS
import v7_explore

LOCK=OUT/'frozen.json'
OLD=json.loads((v6.OUT/'frozen.json').read_text())
PREVIOUS=json.loads(Path('runs/departure_v51/NYC/frozen.json').read_text())
GRID=list(itertools.product((.25,.50,.75),(.25,.55,.85),(.05,.12,.19),(.30,.55,.75,.95,1.15),(.0,.30,.60)))
LABELS=['all','recent','long','new']
FIELDS=('HR@1','HR@10','HR@20','NDCG@10','NDCG@20')

def stamp():
    d=v6.stamp()
    if d!=OLD['stamp']: raise ValueError('V6 has changed')
    for name in ['v7','v7_intent','v7_explore','check_v7','balanced_rank']:
        path=Path('mechanism_poi')/(name+'.py')
        d[path.as_posix()]=v6.digest(path)
    for path in [*(OUT/f'intent_{s}.pt' for s in SEEDS),OUT/'explore'/'expert.pt',
                 v6.OUT/'frozen.json',Path('runs/departure_v51/NYC/frozen.json')]:
        d[path.as_posix()]=v6.digest(path)
    return d


def combine(p,q,w):
    # Mixture on probabilities so a low V3 tail cannot veto an alternative.
    if not w: return p
    return torch.logaddexp(p+np.log1p(-w),q.log_softmax(1)+p.logsumexp(1,keepdim=True)+np.log(w))


def pool(x,c,g,read,head,peer):
    m,w,_,_=OLD['selected']
    warm=x.masked_fill(g==2,-torch.inf)
    warm=v6.redistribute(warm,c.masked_fill(g==2,-torch.inf),.5)
    warm=v6.redistribute(warm,read,m)
    prior=x.gather(1,head)
    h=v6.redistribute(prior,peer,w)
    cold=x.masked_fill(g!=2,-torch.inf).scatter(1,head,h)
    return warm,cold


def scores(warm,cold,g,read,explore,signal,cat,configs):
    # Intent posterior corrects the V6 mass, at most 2 log units per group.
    # The role correction is small and normalized within the respective subset.
    old=torch.where(g==2,cold,warm)
    groupmass=old.new_zeros(len(g),3).scatter_add_(1,g.long(),old.exp())
    shift=(signal[1]-groupmass.clamp_min(1.e-7).log()).clamp(-2,2)
    catmass=torch.zeros_like(signal[0]).scatter_add_(1,cat.expand_as(g),old.exp())
    adj=.06*(signal[0]-catmass.clamp_min(1.e-6).log()).clamp(-2,2)[:,cat]
    early={}
    for w in set(cfg[0] for cfg in configs):
        personal=v6.redistribute(warm,read+adj,w)
        early[w]=[personal.masked_fill(g!=k,-torch.inf).topk(20,dim=1) for k in [0,1]]
    rare={}
    for w in set(cfg[1] for cfg in configs):
        full=combine(cold,explore.masked_fill(g!=2,-torch.inf),w)
        rare[w]=(full+adj).topk(20,dim=1)
        # Restore the chosen novel mass by subtracting a common normalizer.
        z=rare[w]
        rare[w]=(z.values+cold.logsumexp(1,keepdim=True)-(full+adj).logsumexp(1,keepdim=True),z.indices)
    return early,rare,shift


def merge(pools,config):
    m,w,l,e,d=config
    early,rare,shift=pools
    r,o=early[m]
    n,j=rare[w]
    full=torch.cat((r.values+d*shift[:,0:1],o.values+l+d*shift[:,1:2],n+e+d*shift[:,2:3]),1)
    ids=torch.cat([r.indices,o.indices,j],1)
    return ids.gather(1,full.topk(20,dim=1).indices)


def disable(warm,cold,g,explore,cfg):
    _,w,l,e,_=cfg
    novel=combine(cold,explore.masked_fill(g!=2,-torch.inf),w)
    return torch.where(g==2,novel+e,warm+(g==1)*l).topk(20,dim=1).indices


def aux_scores(sig,lab,gate):
    names=['category','type','distance','interval']
    return dict(mean_gate=float(gate.mean()),**{k:{
         'cross_entropy':(-z.gather(2,lab[None,:,j:j+1].expand(2,-1,1))).mean((1,2)).tolist(),
         'top1':(z.argmax(2)==lab[None,:,j]).float().mean(1).mul(100).tolist()}
         for j,(k,z) in enumerate(zip(names,sig))})


@torch.no_grad()
def seed_run(folder,a,seed,rows,take,explore,test,configs):
    start=time.monotonic()
    query=rows[take]
    idx=tensor(take)
    base,g,hist,model=v6.extract(seed,folder,a,rows)
    choice=v6.choice_scores(base,g,hist,model,folder,a,rows,seed)
    del hist,model
    # The V3 replay needs the entire validation+test tensor for legacy indexing.
    # V7 memory is indexed by actual query indices, never by split-relative offsets.
    base,g,choice=base[idx],g[idx],choice[idx]
    memory=v6.memory(folder,a,rows,seed)[1,idx]
    head,peer=v6.peer_scores(folder,a,rows,seed)
    head,peer=head[idx],peer[idx]
    read,signal,gate,lab=inference(folder,a,query,seed)
    cat=tensor(a['cat'])
    assert torch.equal(read[0].isfinite(),g!=2)
    assert torch.equal(memory.isfinite(),g!=2)
    saved={}
    def save(k,v):
        saved.setdefault(k,[]).append(v.cpu().numpy())
    for i in torch.arange(len(query),device=DEV).split(1024):
        b,c,t,x=base[i],choice[i],g[i],explore[i]
        warm,cold=pool(b,c,t,memory[i],head[i],peer[i])
        m,w,l,e=OLD['selected']
        v6score=torch.where(t==2,cold+e,warm+(t==1)*l)
        v51score=balanced_scores(b,c,t,PREVIOUS['selected'])
        save('v6',v6score.topk(20,dim=1).indices)
        save('v51',v51score.topk(20,dim=1).indices)
        post=scores(warm,cold,t,read[1,i],x,[z[1,i] for z in signal],cat,configs)
        if test:
            cfg=configs[0]
            pre=scores(warm,cold,t,read[0,i],x,[z[0,i] for z in signal],cat,configs)
            save('v7',merge(post,cfg))
            save('pre_only',merge(pre,cfg))
            save('no_intent',disable(warm,cold,t,x,cfg))
            save('novel_only',post[1][cfg[1]][1])
            save('novel_v6',cold.topk(20,dim=1).indices)
            save('new_expert_only',x.masked_fill(t!=2,-torch.inf).topk(20,dim=1).indices)
            fixed=(*cfg[:4],0.)
            save('no_shift',merge(post,fixed))
            off=(cfg[0],0.,*cfg[2:])
            peer_only=scores(warm,cold,t,read[1,i],x,[z[1,i] for z in signal],cat,[off])
            save('no_full',merge(peer_only,off))
            # Factorial cell with both new experts absent, but the same utilities.
            save('neither',disable(warm,cold,t,x,off))
            save('v6_bonuses',merge(post,(cfg[0],cfg[1],l,e,cfg[4])))
            save('bonus_free',merge(post,(cfg[0],cfg[1],0.,0.,cfg[4])))
        # Only now read outcomes for metrics, never to form features.
        y=tensor(a['p'][a['q'][query[i.cpu().numpy()]]])
        save('group',t.gather(1,y[:,None]).flatten())
        save('in_head',(head[i]==y[:,None]).any(1))
        if not test:
            save('grid',torch.stack([ranks(merge(post,cfg),y).byte() for cfg in configs],1))
        else:
            for j,name in enumerate(('category','type','distance','interval')):
                lp=signal[j][:,i]
                goal=lab[i,j][None]
                save('ce_'+name,-lp.gather(2,goal.expand(2,-1)[...,None]).squeeze(2).T)
                save('acc_'+name,(lp.argmax(2)==goal).T)
    o={key:np.concatenate(z) for key,z in saved.items()}
    o.update(query=query,uid=a['u'][a['q'][query]],target=a['p'][a['q'][query]])
    assert np.array_equal(o['group'],lab[:,1].cpu().numpy())
    assert np.array_equal(o['group']==2,a['repeat'][query]<0)
    for key in o:
        if o[key].ndim==2 and key!='grid' and not key.startswith(('ce_','acc_')):
            assert np.all(np.diff(np.sort(o[key],axis=1),axis=1)>0)
            o[key]=o[key].astype('i')
    print('seed',seed,'test' if test else 'dev',round(time.monotonic()-start,1),flush=True)
    return o,aux_scores(signal,lab,gate)


def summarize(outputs,key):
    x=np.mean([values(v6.rank_np(o,key)) for o in outputs],axis=0)
    return {k:metrics(x[m]) for k,m in zip(LABELS,v6.masks(outputs[0]['group']))}


def development(outputs):
    # Evaluate all cells with identical queries across seeds. Equal weighting per query.
    g=outputs[0]['group']
    tune=tuning_users(outputs[0]['uid'])
    baselines={key:summarize(outputs,key) for key in ['v6','v51']}
    detail={k:np.zeros((len(GRID),4,5)) for k in ['overall','tuning','check']}
    for o in outputs:
        for j in range(0,len(GRID),40):
            z=values(o['grid'][:,j:j+40].astype('i'))
            for k,b in [('overall',g>=0),('tuning',tune),('check',~tune)]:
                for pos,gg in enumerate(v6.masks(g)):
                    detail[k][j:j+40,pos]+=z[b&gg].mean(0)/len(outputs)
    table=[]
    for j,config in enumerate(GRID):
        entry={'policy':config}
        for part,arr in detail.items():
            entry[part]={k:dict(zip(FIELDS,v.tolist())) for k,v in zip(LABELS,arr[j])}
        metric=entry['overall']
        def delta(k,field='NDCG@10'):
            return metric[k][field]-baselines['v51' if k=='new' else 'v6'][k][field]
        # Two explicit targets. Keep the exact selection decision if the intersection is empty.
        margins=[delta('all'),delta('new'),delta('new','HR@10'),delta('all','HR@10')+.2,
                 delta('long')+.30,delta('recent')+.40]
        merit=(delta('all')+.20*delta('all','HR@10')+.1*delta('all','HR@1')+
               .20*delta('new')+.065*delta('new','HR@10')+.055*delta('long'))
        penalty=sum(max(0.,-d) for d in margins)
        entry.update(eligible=min(margins)>=0,merit=merit,violation=penalty)
        table.append(entry)
    valid=[z for z in table if z['eligible']]
    best=max(valid or table,key=lambda z:z['merit']-1.5*z['violation'])
    return dict(selected=best,feasible=len(valid),options=table,baselines=baselines)


def main(test,lock_dev):
    if DEV!='cuda': raise RuntimeError("CUDA required")
    start=time.monotonic()
    dev=machine()
    torch.cuda.reset_peak_memory_stats()
    if test:
        record=json.loads(LOCK.read_text())
        if stamp()!=record['stamp']: raise ValueError('V7 inputs changed since development')
        configs=[tuple(record['policy'])]
        print('LOCK',configs,v6.digest(LOCK),flush=True)
    else:
        if LOCK.exists(): raise FileExistsError("Preserve the frozen V7 run")
        configs=GRID
    folder,a=load_data("NYC",test)
    files=json.loads((folder/'ready.json').read_text())['sha256']
    protocol=json.loads(Path('runs/benchmark/NYC/protocol.json').read_text())['sha256']
    assert len(files)==2+int(test) and all(protocol[k]==v for k,v in files.items())
    rows=np.flatnonzero(a['s'][a['q']]>0)
    take=np.flatnonzero(a['s'][a['q'][rows]]==(2 if test else 1))
    # The exploration expert has no dependence on other inference rows.
    # Calculate just the requested rows, once for all three seeds.
    expert=v7_explore.scores(folder,a,rows[take],3407)
    print('expert ready',len(take),round(time.monotonic()-start,1),flush=True)
    out=[]
    diag=[]
    for seed in SEEDS:
        candidate,sig=seed_run(folder,a,seed,rows,take,expert,test,configs)
        out.append(candidate)
        diag.append(sig)
    for o in out:
        assert all(np.array_equal(out[0][k],o[k]) for k in ('query','uid','target','in_head','group'))
    dev.update(peak_MiB=torch.cuda.max_memory_allocated()/2**20,seconds=time.monotonic()-start)
    if test:
        for seed,o in zip(SEEDS,out):
            for name,path in [('v6',v6.OUT),('v51',Path('runs/departure_v51/NYC'))]:
                with np.load(path/f'test_{seed}.npz') as ref:
                    assert np.array_equal(o['query'],ref['query'])
                    assert np.array_equal(v6.rank_np(o,name),v6.rank_np(dict(ref),name))
            np.savez(OUT/f'test_{seed}.npz',**o)
        result=dict(machine=dev,sha256=v6.digest(LOCK),policy=configs[0],
                    inputs=files,seeds=SEEDS,aux=diag)
        for key in ('v51','v6','no_intent','pre_only','no_full','no_shift','neither','v6_bonuses','bonus_free','v7'):
            result[key]=summarize(out,key)
            print(key,result[key]['all'],flush=True)
        (OUT/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    else:
        r=development(out)
        rec=dict(machine=dev,inputs=files,policy=r['selected']['policy'],seeds=SEEDS,aux=diag,
                 choices=len(GRID),feasible=r['feasible'],selected=r['selected'],baselines=r['baselines'])
        print('feasible',rec['feasible'],rec['policy'],rec['selected']['overall'],flush=True)
        print('references',r['baselines'],flush=True)
        (OUT/'development.json').write_text(json.dumps(r,indent=2,allow_nan=False))
        if lock_dev:
            rec.update(stamp=stamp(),development=v6.digest(OUT/'development.json'))
            LOCK.write_text(json.dumps(rec,indent=2,allow_nan=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    split=cli.add_mutually_exclusive_group()
    split.add_argument('--lock-dev',action='store_true')
    split.add_argument('--test',action='store_true')
    main(**vars(cli.parse_args()))

