# K1-POI adapter for the CaME query indices. Requires the original K1 repository.
from audit import repo,root,h,seeds
import sys, torch, time, random, os
from torch.nn import functional as F
import numpy as np
torch.set_num_threads(3)
BASE=repo.parent
def set_seed(seed):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
def arrays():
    return dict(np.load((root/('runs/official_ca/runs' if city=='CA' else 'runs'))/'departure_v4'/city/'through_test/data.npz'))
def rows(a,i):
    return a['q'][a['s'][a['q']]==i]-1
sys.path.insert(0,str(BASE/'k1-poi'))
import train_self_attn_with_window_input as k
def prep(seed):
    a=arrays()
    u=a['u']+1
    p=a['p']+1
    tod=a['h']/24
    ll=a['xy']/111.
    ll[:,1]/=np.cos(np.deg2rad(ll[:,0].mean()))
    train={}
    for i in np.flatnonzero(a['s']==0):
        lat,lon=ll[p[i]-1]
        train.setdefault(str(u[i]),[]).append(dict(poi_id=str(p[i]),lat=float(lat),lon=float(lon),tod=float(tod[i])))
    nu,nv=int(u.max())+1,len(ll)+1
    tables=k.build_st_prior_tables(train_split=train,user2idx={str(i):i for i in range(1,nu)},
        poi2idx={str(i):i for i in range(1,nv)},seed=seed)
    tables.to(device='cuda',dtype=torch.float32)
    # Each location uses its train metadata. Grid extrema are identical to scanning all train events.
    assert len(np.unique(p[a['s']==0]))==len(ll)
    loc=torch.tensor(ll,dtype=torch.float32)
    seq={1:k._SeqTensors(torch.arange(1,nv),None,loc[:,0],loc[:,1],None,None,None)}
    meta=k._build_geo_cell_meta(seq,[500,1000,2000])
    gx,gy=k._precompute_geo_cell_ids_by_user(seq,meta)[1]
    model=k.NextPOIWindowSelfAttn(num_users=nu,num_pois=nv,num_cats=int(a['cat'].max()+2),window_size=1,
        d_model=128,nhead=4,num_layers=2,dropout=0.1,embedding_dropout=0.4,output_dropout=0.3,
        norm_first=True,poi_emb_dim=128,cat_emb_dim=32,user_emb_dim=256,use_poi_embedding_contrastive_learning=True,
        poi_embedding_contrastive_learning_proj_dim=128,use_mlp_for_cl_instead_of_simple_proj=False,
        use_tod_slot_embedding=True,tod_slot_scales=[6,12,24],tod_slot_emb_dim=64,use_geo_cell_embedding=True,
        geo_cell_sizes_m=meta.cell_sizes_m,geo_cell_grid_w=meta.grid_w_list,geo_cell_grid_h=meta.grid_h_list,
        geo_cell_emb_dim=64,use_user_emb=True,use_cat_emb=False,use_positional_encoding=True,
        classifier_token_position='first',pad_idx=0).cuda()
    slots=np.rint(tod*86400).astype('i8')[:,None]*np.array([6,12,24])//86400+1
    def bundle(i):
        r=rows(a,i)
        src=p[r]-1
        return [torch.as_tensor(x,device='cuda') for x in (r,u[r],p[r,None],slots[r,None],gx[src,None],gy[src,None],
            tod[r].astype('f'),loc[src],p[r+1])]
    return model,tables,bundle(0),bundle(1),bundle(2)
def contrast(net,h,z,y):
    # Project the shared catalogue once, then gather the exact same top-200 negatives.
    ids=z.topk(200,dim=1).indices
    ids[:,-1]=torch.where((ids==y[:,None]).any(1),ids[:,-1],y)
    pos=(ids==y[:,None]).long().argmax(1)
    q=F.normalize(net.poi_ecl_user_proj(h),dim=1)
    keys=F.normalize(net.poi_ecl_poi_proj(net.poi_embedding.weight),dim=1)
    return F.cross_entropy((q@keys.T).gather(1,ids)/.07,pos)
@torch.no_grad()
def validate(net,tables,va,export=None):
    net.eval()
    base,rr=[],[]
    total=0.
    for idx in torch.arange(len(va[0]),device='cuda').split(512):
        r,u,p,t,gx,gy,tod,ll,y=[b[idx] for b in va]
        s=net(u,p,None,t,gx,gy); s[:,0]=-torch.inf
        cand,v=k.rerank_topk(logits=s,user_idx=u,query_tod=tod,last_lat=ll[:,0],last_lon=ll[:,1],
            has_last=torch.ones_like(u,dtype=torch.bool),tables=tables,candidate_k=200,lambda_time=.3,
            lambda_user=.5,lambda_dist=.5,sigma_min_km=.5,tau_km=tables.tau_p75_km)
        hit=(cand==y[:,None])
        truth=(hit*v).sum(1,keepdim=True)
        rank=1+((v>truth)|((v==truth)&(cand<y[:,None]))).sum(1)
        total=total+(hit.any(1)/rank).sum()
        if export:
            rr.append(cand.gather(1,v.argsort(1,descending=True)[:,:20])-1)
    if export:
        top=torch.cat(rr).cpu().numpy()
        assert top.min()>=0
        np.savez(out/f'{export}.npz',top=top,q=va[0].cpu().numpy()+1,target=va[-1].cpu().numpy()-1)
    return float(total)/len(va[0])
def train(seed):
    set_seed(seed)
    net,tables,tr,va,te=prep(seed)
    print('K1-POI',seed,len(tr[0]),len(va[0]),tables.tau_p75_km,sum(p.numel() for p in net.parameters()),flush=True)
    opt=torch.optim.Adam(net.parameters(),lr=k.LR,weight_decay=k.WEIGHT_DECAY,fused=True)
    best=-1.
    path=out/f'k1_{seed}.pt'
    if not (out/f'{seed}.done').exists():
        for epoch in range(k.NUM_EPOCHS):
            start=time.perf_counter()
            net.train()
            total=torch.zeros((),device='cuda')
            for index,idx in enumerate(torch.randperm(len(tr[0])).cuda().split(k.BATCH_SIZE)):
                r,u,p,t,gx,gy,_,_,y=[b[idx] for b in tr]
                z,h=net(u,p,None,t,gx,gy,return_user_out=True)
                cl=contrast(net,h,z,y)
                if not epoch and not index:
                    ref,_=net.compute_poi_embedding_contrastive_learning_loss(user_out=h[:64],logits_poi=z[:64],
                        target_poi=y[:64],top_k_candidates=200,temperature=.07,normalize_embeddings=True,
                        force_label_into_candidates_strategy='replace_lowest',negative_source='topk')
                    alt=contrast(net,h[:64],z[:64],y[:64])
                    torch.testing.assert_close(alt,ref,rtol=1e-5,atol=1e-6)
                    params=[h,net.poi_embedding.weight,net.poi_ecl_poi_proj.weight,net.poi_ecl_user_proj.weight]
                    for g,g0 in zip(torch.autograd.grad(alt,params,retain_graph=True),torch.autograd.grad(ref,params,retain_graph=True)):
                        torch.testing.assert_close(g,g0,rtol=2e-4,atol=1e-6)
                    print('contrastive loss and gradient check',float(ref),float(alt),flush=True)
                loss=F.cross_entropy(z,y)+cl
                opt.zero_grad()
                loss.backward()
                opt.step()
                total+=loss.detach()*len(idx)
            mrr=validate(net,tables,va)
            if mrr>best:
                best=mrr
                torch.save(dict(model=net.state_dict(),epoch=epoch),path)
            print(epoch,float(total)/len(tr[0]),mrr,best,round(time.perf_counter()-start,3),flush=True)
        (out/f'{seed}.done').write_text(str(best))
    ck=torch.load(path,map_location='cuda',weights_only=True)
    net.load_state_dict(ck['model'])
    print('best',ck['epoch'],validate(net,tables,te,seed))

if __name__=='__main__':
    for city in sys.argv[1:] or ['NYC','CA','TKY']:
        out=h/'K1-POI'/city
        out.mkdir(exist_ok=True,parents=True)
        for seed in seeds:
            if not (out/f'{seed}.npz').exists():
                print(city,seed,time.ctime())
                train(seed)
