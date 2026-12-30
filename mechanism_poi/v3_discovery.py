"""Cross-fitted aggregate evidence. Every previously unvisited POI has a positive score.
For rank <=20, tail logsumexp and its best 20 suffice to merge with neural logits exactly.
"""
import sys,time
import numpy as np
from numba import njit,prange,set_num_threads
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from departure_data import OUT

K=192
V2=OUT.parent/"departure_v2"
set_num_threads(5)

@njit(parallel=True)
def features(which,rows,off,ids,p,q,h,cat,dist,pop,visits,flows,co,hours,catflow,prior,head,tail,feats,extra,stats,hops,catpop,sim,rec,novtrans):
    for ii in prange(len(which)):
        i=which[ii]
        r=rows[i,0]
        end=q[r]-1
        a=p[end]
        hist=ids[off[r]:off[r+1]]
        b=hist[min(1,len(hist)-1)]
        v=prior[a].copy()
        cats=np.zeros(len(catflow))
        for j in hist:
            v[j]=0.
            cats[cat[j]]+=1
        # Cohort conditioned mobility: give alternative origins and two-hop paths a vote.
        v+=.25*prior[b]+.12*prior[hist[min(2,len(hist)-1)]]
        for j in hist:v[j]=0.
        base=extra[r]
        for k0 in range(10):
            base[k0]=stats[a,k0]
        base[10]=np.log1p(pop[a])
        base[11]=np.log1p(visits[a])
        base[12]=np.log1p(v.sum())
        base[13]=np.log1p(v.max())
        base[14]=np.log1p(pop[b])
        base[15]=np.log1p(visits[b])
        # Only cache expensive exploration scores on its training subset; gate sees all rows.
        i=rows[i,1]
        if i<0:continue
        # Retain the original 128, reserve another 64 for personal activity regions.
        best=np.empty(K+20,np.int64)
        b0=np.argpartition(-v,128)[:128]
        best[:128]=b0[np.argsort(-v[b0])]
        disc=np.zeros(len(v),np.float32)
        for pos in range(min(len(hist),48)):
            z=hist[pos]
            for jj in range(len(v)):
                disc[jj]+=sim[z,jj]
        for z in hist:disc[z]=0.
        for z in b0:disc[z]=0.
        for jj in range(len(v)):
            disc[jj]*=1+np.sqrt(v[jj])
        side=np.argpartition(-disc,64)[:64]
        best[128:K]=side[np.argsort(-disc[side])]
        for k in range(K):
            j=best[k]
            head[i,k]=j
            x=feats[i,k]
            x[0]=np.log(v[j])
            v[j]=0.
            x[1]=np.log1p(dist[a,j]*10)
            x[2]=np.log1p(dist[b,j]*10)
            x[3]=np.log1p(pop[j])
            x[4]=np.log1p(visits[j])
            x[5]=np.log1p(flows[a,j])
            x[6]=np.log1p(flows[j,a])
            x[7]=np.log1p(co[a,j])
            x[8]=np.log1p(co[b,j])
            x[9]=np.log1p(cats[cat[j]])
            x[10]=cat[a]==cat[j]
            x[11]=cat[b]==cat[j]
            x[12]=np.log1p(catflow[cat[a],cat[j]])
            x[13]=np.log1p(flows[b,j])
            x[14]=np.log1p(pop[a])
            x[15]=np.log1p(visits[a])
            slot=int(h[end])//3
            x[16]=np.log1p(hours[slot,j])
            x[17]=np.log1p(hours[(slot+1)%8,j])
            x[18]=np.log1p(hours[(slot+7)%8,j])
            min_d=100000.
            support=0.
            dens=0.
            swift=0.
            clock=0.
            align=0.
            close=0.
            category=0.
            maxsim=0.
            peak=0.
            mass=0.
            heading=0.
            if dist[a,j]>.02 and dist[a,b]>.02:
                heading=(dist[b,j]**2-dist[a,b]**2-dist[a,j]**2)/(2*dist[a,j]*dist[a,b])
            for pos in range(len(hist)):
                z=hist[pos]
                rate=rec[off[r]+pos]
                near=1/(.2+dist[z,j])
                dens+=near
                close+=rate[0]*near
                swift+=rate[1]*near
                clock+=rate[2]*near
                if cat[z]==cat[j]:
                    align+=rate[2]
                    category+=rate[0]
                w=sim[z,j]
                mass+=w
                peak=max(peak,w)
                maxsim=max(maxsim,co[z,j]/(1+pop[z]))
                min_d=min(min_d,dist[z,j])
                support+=co[z,j]/(1+pop[z])
            x[19]=np.log1p(min_d*10)
            x[20]=np.log1p(support)
            x[21]=np.log1p(len(hist))
            x[22]=np.sin(h[end]*np.pi/12)
            x[23]=np.cos(h[end]*np.pi/12)
            x[24]=np.log1p(1000*hops[a,j])
            x[25]=np.log1p(1000*hops[b,j])
            x[26]=np.log1p(catpop[cat[j]])
            x[27]=np.log1p(catflow[cat[b],cat[j]])
            x[28]=np.log1p(dist[a,b])
            x[29]=np.log1p(100*flows[a,j]/(1+co[a,j]))
            x[30]=np.log1p(100*co[a,j]/(1+pop[j]))
            x[31]=np.log1p(100*support/(1+pop[j]))
            x[32]=np.log1p(pop[b])
            x[33]=np.log1p(co[a,b])
            x[34]=np.log1p(flows[b,a])
            x[35]=np.log1p(flows[j,b])
            x[36]=stats[j,2]
            x[37]=stats[j,3]
            x[38]=stats[j,6]
            x[39]=stats[j,7]
            x[40]=np.log1p(dens)
            x[41]=np.log1p(close)
            x[42]=np.log1p(swift)
            x[43]=np.log1p(clock)
            x[44]=np.log1p(category)
            x[45]=np.log1p(align)
            x[46]=np.log1p(mass)
            x[47]=np.log1p(peak)
            x[48]=heading
            x[49]=maxsim
            x[50]=np.log1p(novtrans[a,j])
            x[51]=np.log1p(novtrans[j,a])
            x[52]=np.log1p(novtrans[b,j])
            x[53]=np.log1p(novtrans[j,b])
            x[54]=k>=128
            x[55]=stats[a,1]
        # This normalizer includes ALL unvisited POIs outside the neural head.
        rem=np.argpartition(-v,20)[:20]
        best[K:]=rem[np.argsort(-v[rem])]
        tail[i,0]=np.log(v.sum())
        for k in range(20):
            tail[i,1+k]=np.log(v[best[K+k]])
            tail[i,21+k]=best[K+k]

def run(city, *, source=None, dest=None, eval_only=False):
    start=time.time()
    out=OUT/city if source is None else source
    with np.load(out/'data.npz') as f:
        u,p,s,q,h,xy,cat,off,ids,repeat=[f[k] for k in 'u p s q h xy cat off ids repeat'.split()]
    # Conditional novelty loss is only fitted to positive examples of exploration.
    # All validation/test queries get both branches, regardless of their label.
    rows=np.flatnonzero(s[q]!=0) if eval_only else np.flatnonzero((s[q]!=0)|(repeat<0))
    dest=V2/city if dest is None else dest
    dest.mkdir(parents=True,exist_ok=True)
    extra=np.zeros((len(q),16),'f')
    lookup=np.full(len(q),-1,dtype=int)
    lookup[rows]=np.arange(len(rows))
    table=np.column_stack((np.arange(len(q)),lookup))
    n=len(cat)
    head=np.empty((len(rows),K),dtype='i')
    tail=np.empty((len(rows),41),dtype='f')
    X=np.empty((len(rows),K,56),dtype='f')
    rec=np.expm1(np.load(out/'mem.npy',mmap_mode='r')[:,[0,17,18]].astype('f'))
    D=cdist(xy,xy).astype('f')
    folds=np.random.default_rng(501).permutation(u.max()+1)%4
    fold=np.where(s[q]==0,folds[u[q]],4)
    for f in ([4] if eval_only else range(5)):
        # No contribution of the fitted query's user to aggregate transition,
        # co-visitation, time or frequency tables during training.
        ok=(s==0)&(folds[u]!=f)
        inc=csr_matrix((np.ones(ok.sum(),dtype='f'),(u[ok],p[ok])),shape=(int(u.max()+1),n))
        inc.data[:]=1.
        pop=np.asarray(inc.sum(axis=0)).ravel()
        co=(inc.T@inc).toarray()
        visits=np.bincount(p[ok],minlength=n)
        hours=np.zeros((8,n),'f')
        np.add.at(hours,((h[ok]//3).astype(int),p[ok]),1.)
        pair=q[ok[q]]
        flows=np.zeros((n,n),'f')
        np.add.at(flows,(p[pair-1],p[pair]),1.)
        catflow=np.zeros((cat.max()+1,cat.max()+1),'f')
        np.add.at(catflow,(cat[p[pair-1]],cat[p[pair]]),1.)
        flowsp=csr_matrix(flows)
        prob=flowsp.multiply(1/(1+flows.sum(1,keepdims=True))).tocsr()
        hops=(prob@prob).toarray()
        catpop=np.bincount(cat[p[ok]])
        stats=np.zeros((n,10),'f')
        tr=ok[q]
        for z,loc in enumerate([p[pair-1],p[pair],cat[p[pair-1]],cat[p[pair]]]):
            ne=np.bincount(loc,weights=repeat[tr]<0,minlength=n)
            total=np.bincount(loc,minlength=n)
            ii=np.arange(n) if z<2 else cat
            stats[:,z*2]=np.log1p(total[ii])
            stats[:,z*2+1]=(ne[ii]+1)/(total[ii]+3)
        stats[:,8]=np.log1p((flows>0).sum(1))
        stats[:,9]=np.log1p(flows.max(1))
        prior=np.empty_like(D)
        for j in range(0,n,256):
            sl=slice(j,j+256)
            prior[sl]=(.4+pop+5*co[sl]+16*flows[sl]+6*flows.T[sl]+120*hops[sl])/(.22+D[sl])**1.6
        novtrans=np.zeros_like(D)
        newpair=pair[repeat[tr]<0]
        np.add.at(novtrans,(p[newpair-1],p[newpair]),1.)
        sim=np.empty_like(D)
        for j in range(0,n,256):
            sl=slice(j,j+256)
            sim[sl]=(.01+pop**.5)/(1+D[sl])**1.5+20*co[sl]**2/((1+pop[sl,None])*(1+pop))
        features(np.flatnonzero(fold==f),table,off,ids,p,q,h,cat,D,pop,visits,flows,co,hours,catflow,prior,head,tail,X,extra,stats,hops,catpop,sim,rec,novtrans)
        del prior,co,flows,hops,sim,novtrans
        print(city,'aggregate fold',f,round(time.time()-start,1),flush=True)
    assert np.isfinite(tail).all()
    for b0 in range(0,len(X),5000):assert np.isfinite(X[b0:b0+5000]).all()
    assert np.isfinite(extra).all()
    np.savez(dest/'discovery.npz',extra=extra,rows=rows,head=head,tail=tail,X=X.astype(np.float16))
    print(city,'novel branch queries',len(rows),flush=True)

if __name__=='__main__':
    for city in sys.argv[1:] or ['NYC','TKY','CA']:run(city)




