"""Inference audit. Run with the original project environment. No checkpoint or policy writes."""
import sys,os,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[3]
out=Path(__file__).resolve().parent/'bypass'
out.mkdir(exist_ok=True)
if len(sys.argv)==1:
    for c in ('NYC','TKY','CA'):
        for s in (3407,12050,2026):
            if not (out/f'{c}_{s}.npz').exists():
                subprocess.run([sys.executable,'-Bu',str(Path(__file__).resolve()),c,str(s)],check=True)
    sys.exit()
city,seed=sys.argv[1],int(sys.argv[2])
print(city,seed,flush=True)
os.chdir(root if city!='CA' else root/'runs/official_ca')
sys.path.insert(0,str(Path('mechanism_poi').resolve()))
home=Path('runs/cross')/city
if city!='NYC':sys.path.insert(0,str(home.resolve()))
import v7,v6,torch,numpy as np
torch.set_num_threads(4)
torch.set_grad_enabled(False)
if city!='NYC':v6.V5=home
folder,a=v7.load_data(city,True)
rows=np.flatnonzero(a['s'][a['q']]>0)
take=np.flatnonzero(a['s'][a['q'][rows]]==2)
query=rows[take]
ref=np.load(Path(f'runs/departure_v7/NYC/test_{seed}.npz') if city=='NYC' else home/('predictions.npz' if seed==3407 else f'predictions_{seed}.npz'))
assert np.array_equal(query,ref['query'])
cfg=tuple(json.loads(Path('runs/departure_v7/NYC/frozen.json').read_text())['policy'])
assert cfg==(.50,.55,.12,.55,0)
exp=v7.v7_explore.scores(folder,a,query,seed).cpu()
idx=v7.tensor(take)
base,g,hist,model=v6.extract(seed,folder,a,rows)
exact=v6.choice_scores(base,g,hist,model,folder,a,rows,seed)[idx].cpu()
base,g=base[idx].cpu(),g[idx].cpu()
del model,hist
memory=v6.memory(folder,a,rows,seed)[1,idx].cpu()
head,peer=v6.peer_scores(folder,a,rows,seed)
head,peer=head[idx].cpu(),peer[idx].cpu()
read,sig,_,_=v7.inference(folder,a,query,seed)
read=read[1].cpu()
sig=[s[1].cpu() for s in sig]
device='cuda' if city=='NYC' else 'cpu'
cat=torch.as_tensor(a['cat'],device=device).long()
full=[];off=[]
for i in torch.arange(len(query)).split(128):
    def arg(x):return x[i].to(device)
    b,t,mem=arg(base),arg(g),arg(memory)
    w,e=v7.pool(b,arg(exact),t,mem,arg(head),arg(peer))
    # Skip the entire PathChoice interpolation. Keep the memory and peer routes.
    bypass=v6.redistribute(b.masked_fill(t==2,-torch.inf),mem,v7.OLD['selected'][0])
    for warm,dst in [(w,full),(bypass,off)]:
        pools=v7.scores(warm,e,t,arg(read),arg(exp),[arg(s) for s in sig],cat,[cfg])
        dst.append(v7.merge(pools,cfg).cpu().numpy())
def rank(top):
    hit=top==ref['target'][:,None]
    return np.where(hit.any(1),hit.argmax(1)+1,21)
full,off=np.concatenate(full),np.concatenate(off)
assert np.array_equal(rank(full),rank(ref['v7']))
assert np.all(np.diff(np.sort(off,axis=1),axis=1)>0)
n=int((full!=ref['v7']).any(1).sum())
print('reference list differences',n,'rank differences 0','bypass changes',int((off!=full).any(1).sum()),flush=True)
np.savez_compressed(out/f'{city}_{seed}.npz',uid=ref['uid'],group=ref['group'],query=query,full=rank(full),off=rank(off),listdiff=n,top=off)
