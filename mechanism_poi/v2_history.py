"""Evidence for two alternative departures with pre-arrival context, plus recent exploration.
All comparisons are within observed user histories. No claim of ignorability."""
import sys,time
import numpy as np
from numba import njit
from departure_data import OUT,dist
V2=OUT.parent/'departure_v2'

@njit
def build(u,p,t,h,d,cat,same,xy,q,off,ids,novel,extra,X):
    accum=np.zeros((len(cat),8))
    for i in range(len(q)):
        c=q[i]-1
        b=c-1 if c>0 and u[c]==u[c-1] else c
        a=p[c]
        g=extra[i]
        g[0]=novel[c]
        g[1]=novel[b]
        n=0
        gaps=np.log1p(t[c]-t[b])
        total=np.zeros(2)
        sq=np.zeros(2)
        pre=np.zeros(2)
        j=c
        shortest=1.e6
        while j>=0 and u[j]==u[c]:
            age=t[c]-t[j]
            if n<5:g[2]+=novel[j]/5
            if n<20:g[3]+=novel[j]/20
            if age<=48:
                g[4]+=novel[j]
                g[5]+=1
            if j<c:
                if p[j]!=a:shortest=min(shortest,dist(xy,p[j],a))
                if p[j]==a:
                    g[6]+=novel[j+1]
                    g[7]+=1
                if cat[p[j]]==cat[a]:
                    g[8]+=novel[j+1]
                    g[9]+=1
            # Match departures by pre-arrival evidence. The trip into the origin
            # must itself have a strictly earlier observation. Outcome is j+1.
            if j<c and b<c and t[c]>t[b] and j>0 and u[j-1]==u[c] and same[j+1] and t[j-1]<t[j]<t[j+1]:
                arm=int(p[j]!=a)
                before=p[j-1]
                spatial=1/(1+dist(xy,before,p[b])/1.5)
                temp=np.exp(3*(np.cos((h[c]-h[j])*np.pi/12)-1))
                lag=np.exp(-abs(np.log1p(t[j]-t[j-1])-gaps))
                weight=temp*(.25+.75*spatial)*(.4+.6*lag)
                if (d[c]<5)!=(d[j]<5):weight*=.4
                if cat[before]!=cat[p[b]]:weight*=.6
                total[arm]+=weight
                sq[arm]+=weight**2
                pre[arm]+=weight*(before==p[b])
                accum[p[j+1],arm]+=weight
                accum[before,arm+2]+=weight
                if before==p[b]:accum[p[j+1],arm+4]+=weight
            n+=1
            j-=1
        g[10]=(g[4]+1)/(g[5]+2)
        g[11]=(g[6]+1)/(g[7]+2)
        g[12]=(g[8]+1)/(g[9]+2)
        g[13]=np.log1p(min(shortest,50.))
        g[14]=np.log1p(dist(xy,a,p[b]))
        g[15]=np.log1p(n)
        for l in range(4,10):g[l]=np.log1p(g[l])
        ess=total**2/(sq+1.e-9)
        rel=(total[0]/(1+total[0]))*(total[1]/(1+total[1]))
        imbalance=abs(pre[0]/(total[0]+.01)-pre[1]/(total[1]+.01))
        for k in range(off[i],off[i+1]):
            z=ids[k]
            r=accum[z]
            x=X[k]
            x[0]=np.log1p(total[0])
            x[1]=np.log1p(total[1])
            x[2]=np.log1p(ess[0])
            x[3]=np.log1p(ess[1])
            x[4]=imbalance
            x[5]=rel
            x[6]=np.log1p(r[0])
            x[7]=np.log1p(r[1])
            x[8]=np.log1p(r[4])
            x[9]=np.log1p(r[5])
            for m in range(2):
                # Forward destination vs pre-departure outcome (diagnostic control).
                base=(r[2*m+1]+.25)/(total[1]+1.)
                x[10+m]=np.log((r[2*m]+base)/((total[0]+1.)*base))
            accum[z,:]=0.
def run(city):
    t0=time.time()
    with np.load(OUT/city/'data.npz') as f:a=dict(f)
    p,u,q=a['p'],a['u'],a['q']
    novel=np.zeros(len(p),'f')
    novel[np.unique(u*len(a['cat'])+p,return_index=True)[1]]=1
    extra=np.zeros((len(q),16),'f')
    x=np.empty((len(a['ids']),12),'f')
    build(*(a[k] for k in 'u p t h d cat same xy q off ids'.split()),novel,extra,x)
    assert np.isfinite(x).all()
    out=V2/city
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/'context.npy',extra)
    np.save(out/'contrast.npy',x.astype('e'))
    print(city,len(x),time.time()-t0,flush=True)

if __name__=='__main__':
    for c in sys.argv[1:] or ['NYC','TKY','CA']:run(c)
