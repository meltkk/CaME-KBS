"""Prefix-only departing context and matched alternatives for full-vocabulary POI ranking.
Run as a script from the project root. All derived arrays are local work products.
"""
from pathlib import Path
import hashlib, json, os, sys, time
import numpy as np
import pandas as pd
from numba import njit

REF=Path(os.getenv('RECAP_ROOT','research/mobility_dynamics/impulse/orbit/public_eval/RECAP'))
OUT=Path('runs/benchmark')
EXPECTED={'CA':(9756,176176,14575,10434),'NYC':(5069,95215,10640,10309),'TKY':(7836,303110,36303,35329)}

def read(city, *, include_test=True, category_names=None):
    if city in EXPECTED:
        files=[REF/'data'/city/(s+'.csv') for s in (['train','val','test'] if include_test else ['train','val'])]
        dfs=[pd.read_csv(f) for f in files]
        for d in dfs: d['local_time']=pd.to_datetime(d.local_time,utc=True)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    df=pd.concat([v.assign(s=i) for i,v in enumerate(dfs)],ignore_index=True)
    df['poi']=df.POI_id.astype(str)
    df['who']=df.user_id.astype(str)
    train=df[df.s==0]
    meta=(train.sort_values(['user_id','trajectory_id','local_time'],kind='stable')
          .groupby('poi',sort=True)[['latitude','longitude','POI_catid_code']].first())
    df=df.sort_values(['who','s','local_time'],kind='stable').reset_index(drop=True)
    p=meta.index.get_indexer(df.poi)
    u=pd.Index(sorted(train.who.unique())).get_indexer(df.who)
    assert min(p)>=0 and min(u)>=0
    s=df.s.to_numpy('i')
    traj=pd.factorize(df.trajectory_id)[0]
    t=(df.local_time-df.local_time.min()).dt.total_seconds().to_numpy(float)/3600
    hour=df.local_time.dt.hour.to_numpy(float)+df.local_time.dt.minute.to_numpy(float)/60+df.local_time.dt.second.to_numpy(float)/3600
    dow=df.local_time.dt.weekday.to_numpy('i')
    assert ((np.diff(t)>=0)|(np.diff(u)!=0)).all()
    same=np.r_[False,(u[1:]==u[:-1])&(traj[1:]==traj[:-1])]
    # Require the same split and trajectory for all three datasets.
    eligible=same & np.r_[False,s[1:]==s[:-1]]
    q=np.flatnonzero(eligible)
    q=q[np.argsort(s[q],kind='stable')]
    cat=pd.factorize(meta.POI_catid_code,sort=True)[0]
    if category_names is not None:
        labels=train.groupby("POI_catid_code").POI_catname.first()
        category_names.extend(str(labels.loc[k]).strip().casefold()
                              for k in sorted(meta.POI_catid_code.unique()))
    xy=meta[['latitude','longitude']].to_numpy(float).copy()
    xy[:,1]*=np.cos(np.deg2rad(xy[:,0].mean()))
    xy*=111.
    n=len(cat)
    edges=np.bincount((p[q-1]*n+p[q])[s[q]==0],minlength=n*n).reshape(n,n)
    freq=edges[p[q-1],p[q]].astype('i')
    sizes=[n]+np.bincount(s[q]).tolist()
    ns=4 if include_test else 3
    if city in EXPECTED: assert tuple(sizes)==EXPECTED[city][:ns],sizes
    else: assert sizes[2:]==[18299,12791][:ns-2] and n==9689
    print(city,'vocab and queries',sizes,'unseen',sum((s[q]==2)&(freq==0)),flush=True)
    return dict(u=u,p=p,s=s,same=same,t=t,h=hour,d=dow,cat=cat,xy=xy,q=q,freq=freq),hashes

@njit
def dist(xy,i,j):
    return np.hypot(xy[i,0]-xy[j,0],xy[i,1]-xy[j,1])

@njit
def sizes_by_query(u,p,q,n):
    seen=np.full(n,-1)
    pos=np.full(len(p),0)
    k=0
    for i in range(len(p)):
        if not i or u[i]!=u[i-1]: k=0
        j=p[i]
        if seen[j]!=u[i]: k+=1
        seen[j]=u[i]
        pos[i]=k
    offsets=np.zeros(len(q)+1,np.int64)
    for i in range(len(q)): offsets[i+1]=offsets[i]+pos[q[i]-1]
    return offsets

P=48
@njit
def make(u,p,s,same,t,h,d,cat,xy,q,offset,ids,X,G):
    n=len(cat)
    buf=np.zeros((n,24))
    idx=np.full(n,-1)
    # Per source, scan completed events backwards. The only access to p[target]
    # is after feature creation, outside this function.
    for i in range(len(q)):
        c=q[i]-1
        a=p[c]
        b=c-1 if c>0 and u[c-1]==u[c] else c
        last=offset[i]
        tot=0.
        exact=0.
        prox=0.
        shift=0.
        same_t=0.
        other_t=0.
        step=0
        run=0
        j=c
        while j>=0 and u[j]==u[c]:
            z=p[j]
            if idx[z]<0:
                idx[z]=last
                ids[last]=z
                last+=1
                for k in range(24): buf[z,k]=0
                buf[z,0]=j
                if step<10: run+=1
            m=buf[z]
            m[1]=j
            m[2]+=1.
            dt=t[c]-t[j]
            cos=np.cos((h[c]-h[j])*np.pi/12)
            w=np.exp(4*(cos-1))
            m[3]+=np.exp(-dt/6.)
            m[4]+=np.exp(-dt/168.)
            m[5]+=w
            if d[j]==d[c]:m[6]+=w
            m[7]+=np.exp(5*(np.cos((h[c]-h[j]+1)*np.pi/12)-1))
            if (d[j]<5)==(d[c]<5):m[8]+=w
            if j<c and same[j+1] and p[j+1]==a: m[9]+=1.
            if same[j]:
                l=j-1
                z0=p[l]
                tot+=1.
                wk=1. if (d[c]<5)==(d[l]<5) else .3
                tm=np.cos((h[l]-h[c])*np.pi/12)
                intensity=wk*np.exp(4*(tm-1))
                # Same user's comparable completed departures. A 12h-shifted
                # alternative uses identical geography and day-type weights.
                spatial=.15+.85/(1+dist(xy,z0,a)/2)
                if z0==a:
                    exact+=1.
                    m[10]+=1.
                    m[11]+=intensity
                    same_t+=intensity
                    if m[10]==1.: m[12]=1/(1+dt/168)
                    if l>0 and same[l] and same[c] and p[l-1]==p[b]: m[13]+=1.
                    if (d[c]<5)==(d[l]<5):m[14]+=1.
                else:
                    q0=intensity*spatial
                    q1=wk*np.exp(4*(-tm-1))*spatial
                    prox+=q0
                    shift+=q1
                    m[15]+=q0
                    m[16]+=q1
                    m[17]+=intensity
                    other_t+=intensity
                if cat[z0]==cat[a]:m[18]+=1.
                if z0==p[b]:m[19]+=1.
                m[20]+=1.
                if z0==a and j>0: m[21]+=np.exp(-dt/168)
            if j<c and p[j+1]==a and same[j+1] and dt<168:m[22]+=1.
            if j<c and cat[p[j+1]]==cat[a] and same[j+1]:m[23]+=1.
            step+=1
            j-=1
        assert last==offset[i+1]
        g=G[i]
        g[0]=np.log1p(step)
        g[1]=np.log1p(last-offset[i])
        g[2]=g[1]-g[0]
        g[3]=np.log1p(buf[a,2])
        g[4]=np.log1p(exact)
        g[5]=np.log1p(t[c]-t[b])
        g[6]=np.log1p(dist(xy,a,p[b]))
        g[7]=run/10.
        g[8]=np.sin(h[c]*np.pi/12)
        g[9]=np.cos(h[c]*np.pi/12)
        g[10]=d[c]>=5
        g[11]=same[c]
        g[12]=np.log1p(t[c]-t[j+1])
        g[13]=np.log1p(buf[p[b],2])
        g[14]=np.log1p(tot)
        g[15]=a==p[b]
        for k in range(offset[i],last):
            z=ids[k]
            idx[z]=-1
            m=buf[z]
            x=X[k]
            r=int(m[0])
            dt=t[c]-t[r]
            x[0]=np.log1p(m[2])
            x[1]=m[2]/step
            x[2]=np.log1p(dt)
            x[3]=np.log1p((t[r]-t[int(m[1])])/24)
            x[4]=np.log1p(dist(xy,a,z))
            x[5]=np.log1p(m[18])
            x[6]=np.log1p(m[10])
            x[7]=m[10]/max(1.,exact)
            x[8]=np.log1p(c-r)
            x[9]=z==a
            x[10]=z==p[b]
            x[11]=cat[z]==cat[a]
            x[12]=np.log1p(dist(xy,p[b],z))
            x[13]=np.log1p(m[9])
            x[14]=np.log1p(m[19])
            x[15]=np.log1p(m[20])
            for l in range(6):x[16+l]=np.log1p(m[l+3])
            x[22]=np.cos((h[c]-h[r])*np.pi/12)
            x[23]=np.sin((h[c]-h[r])*np.pi/12)
            x[24]=np.log1p(m[11])
            x[25]=m[12]
            x[26]=np.log1p(m[13])
            x[27]=np.log1p(m[14])
            x[28]=np.log1p(m[21])
            x[29]=np.log1p(m[22])
            x[30]=np.log1p(m[23])
            x[31]=m[10]/max(1.,m[20])
            for variant in range(2):
                near=prox if variant==0 else shift
                weighted=m[15+variant]
                prior=(m[20]+.5)/(tot+.5*(last-offset[i]))
                comparison=(weighted+2*prior)/(near+2)
                treated=(m[11]+2*comparison)/(same_t+2)
                w0=32+variant*8
                x[w0]=np.log1p(near)
                x[w0+1]=np.log1p(same_t)
                x[w0+2]=np.log1p(weighted)
                x[w0+3]=np.log(comparison)
                x[w0+4]=np.log(treated/comparison)
                x[w0+5]=np.log(((m[10]+2*comparison)/(exact+2))/comparison)
                x[w0+6]=np.log((weighted+2*prior)/((near+2)*prior))
                x[w0+7]=(same_t/(same_t+2))*(near/(near+2))
    return

def prepare(city):
    t0=time.time()
    out=OUT/city
    out.mkdir(parents=True,exist_ok=True)
    a,hashes=read(city)
    q=a['q']
    off=sizes_by_query(a['u'],a['p'],q,len(a['cat']))
    print(city,'memory entries',off[-1],'max',np.diff(off).max(),flush=True)
    ids=np.zeros(off[-1],dtype='i')
    X=np.empty((len(ids),P),np.float32)
    G=np.zeros((len(q),16),np.float32)
    make(*(a[k] for k in ['u','p','s','same','t','h','d','cat','xy','q']),off,ids,X,G)
    # Supervision and subgroup identifiers are stored separately from the predictors.
    y=a['p'][q]
    loc=np.flatnonzero(ids==np.repeat(y,np.diff(off)))
    row=np.searchsorted(off,loc,side='right')-1
    repeat=np.full(len(q),-1)
    repeat[row]=loc-off[row]
    test=a['s'][q]==2
    stats=dict(sha256=hashes,test_size=int(test.sum()),revisit=int((test&(repeat>=0)).sum()),
               train_unseen=int((test&(a['freq']==0)).sum()),sizes=np.bincount(a['s'][q]).tolist())
    print(city,stats,flush=True)
    for j in range(0,len(X),500000):assert np.isfinite(X[j:j+500000]).all()
    np.save(out/'mem.npy',X.astype(np.float16))
    np.savez(out/'data.npz',**a,off=off,ids=ids,G=G,repeat=repeat)
    (out/'protocol.json').write_text(json.dumps(stats,indent=2))
    print('prepared',city,round(time.time()-t0,1),flush=True)

if __name__=='__main__':
    for city in sys.argv[1:] or ['NYC','TKY','CA']:prepare(city)
