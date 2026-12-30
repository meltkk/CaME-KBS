"""Single top-20 evaluator for CaME, controls and reruns. Column unit: percentage point."""
import numpy as np
import csv,json,sys
from pathlib import Path
fields=['HR@1','HR@10','HR@20','NDCG@10','NDCG@20']
models=['RECAP','K1-POI','RepeatNet']
controls={'no_intent':'State scorer','pre_only':'Arrival update','no_full':'Catalog expert','bonus_free':'Offsets','neither':'State and catalog','off':'Choice scorer'}
def measure(top,y):
 assert top.shape==(len(y),20) and (top>=0).all()
 assert (np.diff(np.sort(top,axis=1),axis=1)>0).all()
 r=np.where(top==y[:,None],np.arange(1,21),21).min(1)
 return np.column_stack([r==1,r<=10,r<=20,(r<=10)/np.log2(r+1.),(r<=20)/np.log2(r+1.)])*100
def paired(uid,diff,seed=20261229,mask=None):
 # One row per test query, already averaged over matched seeds.
 _,i=np.unique(uid,return_inverse=True)
 if mask is None:mask=np.ones(len(uid),dtype=bool)
 n=np.bincount(i,weights=mask.astype(float));x=np.zeros((len(n),diff.shape[1]))
 np.add.at(x,i,diff*mask[:,None])
 rng=np.random.default_rng(seed)
 sims=[]
 for _ in range(40):
  ids=rng.integers(len(n),size=(100,len(n)))
  freq=np.zeros_like(ids,dtype=float)
  np.add.at(freq,(np.arange(100)[:,None],ids),1)
  sims.append((freq@x)/(freq@n)[:,None])
 return np.quantile(np.concatenate(sims),[.025,.975],axis=0)
def smoke():
 top=np.tile(np.arange(20),(4,1))
 y=np.array([0,9,19,24]);x=measure(top,y)
 np.testing.assert_allclose(x.mean(0)[:3],[25,50,75])
 assert np.allclose(paired(np.array([2,2,4,6]),x-x),0)
 np.testing.assert_allclose(paired(np.array([2,2,4,6]),np.ones_like(x)*3),3)
 print('smoke test passed')
def save(name,cols,items):
 with (h/name).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(cols);w.writerows(items)
def generate(allow_incomplete=False):
 published=[]
 for fn in ('main_results.csv','extra_baselines.csv'):
  published.extend(csv.DictReader((repo/'results'/fn).open(encoding='utf-8-sig')))
 rows=[];raw=[];breakdown=[];misses=[]
 for c in cities:
  base=root/('runs/official_ca/runs' if c=='CA' else 'runs')
  a=np.load(base/'departure_v4'/c/'through_test/data.npz')
  ix=np.flatnonzero(a['s'][a['q']]==2)
  q=a['q'][ix];y=a['p'][q];uid=a['u'][q];freq=a['freq'][ix]
  first=a['repeat'][ix]<0
  mats={}
  for seed,tag in zip(seeds,['','_12050','_2026']):
   x=np.load(base/'departure_v7/NYC'/f'test_{seed}.npz' if c=='NYC' else base/'cross'/c/f'predictions{tag}.npz')
   np.testing.assert_array_equal(x['group']==2,first)
   joint=(x['v7']==y[:,None]).any(1)
   novel=(x['novel_only']==y[:,None]).any(1)
   assert not (first&joint&~novel).any()
   misses.append([c,seed,first.sum(),(first&~novel).sum(),(first&novel&~joint).sum(),(first&joint).sum()])
   target=h/'CaME'/c
   target.mkdir(parents=True,exist_ok=True)
   np.savez(target/f'{seed}.npz',top=x['v7'],target=x['target'],q=a['q'][x['query']])
   for method in ['CaME']+models:
    p=h/method/c/f'{seed}.npz'
    if allow_incomplete and not p.exists():continue
    z=np.load(p)
    np.testing.assert_array_equal(q,z['q'])
    np.testing.assert_array_equal(y,z['target'])
    assert z['top'].max()<len(a['cat'])
    mats.setdefault(method,[]).append(measure(z['top'],y))
   for k,label in controls.items():
    if k=='off':
     z=np.load(root/'output/CaME/review/bypass'/f'{c}_{seed}.npz')
     np.testing.assert_array_equal(z['query'],ix)
     v=z['top']
    else:v=x[k]
    mats.setdefault(label,[]).append(measure(v,y))
   path=h/(f'separated_{seed}.npz' if c=='NYC' else f'separated_{c}_{seed}.npz')
   if path.exists():
    z=np.load(path)
    np.testing.assert_array_equal(z['query'],ix)
    mats.setdefault('Disjoint search',[]).append(measure(z['v7'],y))
  for method,vals in mats.items():
   if len(vals)!=3:
    assert allow_incomplete
    continue
   m=np.mean(vals,0);full=np.mean(mats['CaME'],0)
   d=full-m
   ci=paired(uid,d)
   for seed,v in zip(seeds,vals):raw.append([c,method,seed,*v.mean(0)])
   for name,mask in [('First',first),('Return',~first),('Tail',freq<=1),('Unseen',freq==0)]:
    diff=d[mask,2:3]
    lo,hi=paired(uid,d[:,2:3],mask=mask).ravel() if method in models+['Disjoint search'] else ('','')
    breakdown.append([c,method,name,mask.sum(),m[mask,2].mean(),diff.mean(),lo,hi])
   for j,k in enumerate(fields):
    pub=[100*float(o[k]) for o in published if o['city']==c and o['method']==method]
    if method in models:assert len(pub)==3
    score=m[:,j].mean()
    rows.append([c,method,k,score,np.mean(pub) if pub else '',score-np.mean(pub) if pub else '',full[:,j].mean(),d[:,j].mean(),*ci[:,j]])
   print(c,method,np.round(m.mean(0),3))
 save('paired.csv',['dataset','method','metric','observed','released','observed_minus_released','CaME','gain','lo','hi'],rows)
 save('seeds.csv',['dataset','method','seed',*fields],raw)
 save('groups.csv',['dataset','method','subset','n','HR@20','gain','lo','hi'],breakdown)
 save('discovery.csv',['dataset','seed','first','ordering','displaced','hit'],misses)
if __name__=='__main__':
 if '--smoke' in sys.argv:smoke()
 else:
  from audit import root,repo,h,seeds,cities
  generate('--partial' in sys.argv)
