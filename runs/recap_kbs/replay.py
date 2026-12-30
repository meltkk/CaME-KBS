from audit import *
import sys,torch
sys.path.insert(0,str(repo))
from data import CheckinData
from train_scorer import RevisitSet,final_ranks,scorer_log_probs,RevisitScorer,Backbone
from utils import load_config,group_metrics
@torch.no_grad()
def check(city):
 base=root/('runs/official_ca/runs' if city=='CA' else 'runs')
 src=repo
 cfg=load_config(repo/'configs'/(city.lower()+'.yaml'))
 d=CheckinData(src/cfg['data']['dir'],cfg['data']['window'],cfg['data']['history_cap'])
 a=np.load(base/'departure_v4'/city/'through_test/data.npz')
 z=d.splits['test']
 idx=np.flatnonzero(a['s'][a['q']]==2)
 q=a['q'][idx]
 for name,v,w in [('uid',z.user,a['u'][q]),('src',z.src,a['p'][q-1]),('target',z.label,a['p'][q]),('freq',z.freq,a['freq'][idx])]:
  print(city,name,int((v.numpy()!=w).sum()),flush=True)
  np.testing.assert_array_equal(v.numpy(),w)
 for seed in seeds:
  folder=(root/'runs/benchmark' if city=='NYC' else h)/f'ref_{city}_{seed}'
  core=torch.load(folder/'backbone.pt',map_location='cpu',weights_only=True)
  state=torch.load(folder/'scorer.pt',map_location='cpu',weights_only=True)
  m=Backbone(d,cfg['backbone'])
  m.load_state_dict(core['model'])
  m.graph_scale=core['graph_scale']
  rs=RevisitSet(z,state['mean'].numpy(),state['std'].numpy())
  net=RevisitScorer(rs.x.shape[1],cfg['scorer']['hidden'])
  net.load_state_dict(state['model'])
  net.cuda().eval()
  m.cuda().eval()
  rank=final_ranks(m,z,rs,scorer_log_probs(net,rs,'cuda'),cfg['scorer']['lam'],'cuda')
  assert group_metrics(rank,z.freq)==json.loads((folder/'metrics.json').read_text())['test']
  if (folder/'ranks.npz').exists():
   saved=np.load(folder/'ranks.npz')['r']
   print(city,seed,'rank changes',[(int(j),int(saved[j]),int(rank[j])) for j in np.flatnonzero(rank.numpy()!=saved)])
   np.testing.assert_array_equal(np.minimum(rank.numpy(),21),np.minimum(saved,21))
  else:np.savez(folder/'ranks.npz',r=rank.numpy(),q=q,uid=z.user.numpy(),freq=z.freq.numpy())
  print(city,seed,'exact test match',len(rank),flush=True)
if __name__=='__main__':
 for c in sys.argv[1:] or cities:check(c)
