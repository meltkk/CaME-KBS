"""Assemble matched-seed and user-cluster diagnostics. No cross-paper significance tests."""
import json
import numpy as np
import pandas as pd
from departure_data import OUT,REF

SEEDS=[3407,12050,2026]
VARIANTS=['simple','nodirect','plain','shift','counts','matched']
METRICS=['HR@1','HR@10','HR@20','NDCG@10','NDCG@20']
def values(r):
    return np.stack([r<=1,r<=10,r<=20,(r<=10)/np.log2(1.+r),(r<=20)/np.log2(1.+r)],axis=-1)*100

def paired(a,b,user):
    # Cluster sandwich for the event-weighted paired mean; seeds averaged per query first.
    delta=a-b
    mean=delta.mean(0)
    _,grp=np.unique(user,return_inverse=True)
    z=np.stack([np.bincount(grp,weights=v) for v in (delta-mean).T])
    n=z.shape[1]
    se=np.sqrt((z*z).sum(1)*n/(n-1))/len(delta)
    return dict(zip(METRICS,np.stack([mean,mean-1.96*se,mean+1.96*se],1).tolist()))

def metrics(x):
    return dict(zip(METRICS,x.mean(0).tolist()))

def summarize(city):
    out=OUT/city
    a={}
    for k in VARIANTS:
        ranks=[]
        for seed in SEEDS:
            with np.load(out/f'{k}_{seed}.npz') as f:
                m=[f[z] for z in ['uid','q','freq','rep']]
                if ranks or a:assert all(np.array_equal(v,w) for v,w in zip(m,base))
                base=m
                ranks.append(f['r'])
        a[k]=values(np.array(ranks))
    uid,q,freq,rep=base
    x=a['matched']
    avg={k:v.mean(0) for k,v in a.items()}
    print(city,'N',len(q),'users',len(set(uid)))
    result={'n':len(q),'users':len(set(uid)),'mean':{k:metrics(v) for k,v in avg.items()},
           'std':dict(zip(METRICS,x.mean(1).std(0,ddof=1).tolist())),
           'by_seed':{seed:metrics(x[i]) for i,seed in enumerate(SEEDS)}}
    with np.load(out/'data.npz') as f:
        t=f['t']
        qtest=f['s'][f['q']]==2
        first=f['off'][:-1][qtest]
        hist=np.load(out/'mem.npy',mmap_mode='r')
        support=hist[first,32:34].astype('f')
        both=(support>=np.float16(np.log(2))).all(1)
        mask={'all':np.ones(len(uid),bool),'unseen':freq==0,'tail':freq<=1,'novel':rep<0,
              'return':rep>=0,'unseen_novel':(rep<0)&(freq==0),'gap_gt5min':t[q]-t[q-1]>5/60,
              'both_support_ge1':both,'weak_support':~both,'strict_time':t[q]>t[q-1]}
    result['groups']={}
    for name,sub in mask.items():
        result['groups'][name]={'n':int(sub.sum()),'matched':metrics(avg['matched'][sub]),
            'delta':{k:paired(avg['matched'][sub],v[sub],uid[sub]) for k,v in avg.items() if k!='matched'}}
    print(pd.DataFrame(result['mean']).T.round(3))
    for name in ['unseen','novel','unseen_novel']:
        print(name,np.round(list(result['groups'][name]['matched'].values()),3))
    for k,ci in result['groups']['all']['delta'].items():
        print('vs',k,'HR1/NDCG10',np.round(ci['HR@1'],3),np.round(ci['NDCG@10'],3))
    for name in ['both_support_ge1','weak_support','strict_time']:
        sg=result['groups'][name]
        print(name,sg['n'],'over counts HR1',np.round(sg['delta']['counts']['HR@1'],3),'NDCG10',np.round(sg['delta']['counts']['NDCG@10'],3))
    if city!='CA':
        data=REF/'results'
        ref=pd.read_csv(data/'main_results.csv')
        ref=ref[(ref.city==city)&(ref.method=='RECAP')].set_index('seed').loc[SEEDS,METRICS]*100
        result['author']={'overall':ref.mean().to_dict(),'std':ref.std().to_dict(),
            'paired_seed_deltas_only':(pd.DataFrame(x.mean(1),index=SEEDS,columns=METRICS)-ref).to_dict('index')}
        sub=pd.read_csv(data/'tail_unseen.csv')
        result['author']['edge']=(sub[(sub.city==city)&(sub.method=='RECAP')].drop(columns=['city','method','seed']).mean()*100).to_dict()
        print('author',ref.mean().round(3).to_dict())
    if city=='NYC':
        with np.load(OUT/'ref_NYC_3407'/'ranks.npz') as f:
            assert np.array_equal(f['uid'],uid) and np.array_equal(f['q'],q) and np.array_equal(f['freq'],freq)
            ref=values(f['r'])
        result['local']={name:{'ref':metrics(ref[sub]),'our':metrics(x[0,sub]),
            'delta':paired(x[0,sub],ref[sub],uid[sub])} for name,sub in mask.items()}
        print('local',result['local']['all']['delta'])
        print('first visits',result['local']['novel'])
    return result

if __name__=='__main__':
    data={k:summarize(k) for k in ['NYC','TKY','CA']}
    (OUT/'comparison.json').write_text(json.dumps(data,indent=2))
