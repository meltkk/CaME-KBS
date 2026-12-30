"""Export full-catalog top 20 from the frozen RECAP checkpoints. No test-time tuning."""
from replay import repo,root,h,seeds,cities,torch,sys,CheckinData,RevisitSet,RevisitScorer,scorer_log_probs,load_config,np,json
from train_scorer import load_backbone,core_logits,final_scores,revisit_bonus
@torch.no_grad()
def export(city):
 cfg=load_config(repo/'configs'/(city.lower()+'.yaml'))
 src=repo
 data=CheckinData(src/cfg['data']['dir'],cfg['data']['window'],cfg['data']['history_cap'])
 z=data.splits['test']
 out=h/'RECAP'/city
 out.mkdir(exist_ok=True,parents=True)
 for seed in seeds:
  folder=(root/'runs/benchmark' if city=='NYC' else h)/f'ref_{city}_{seed}'
  m=load_backbone(data,cfg,folder/'backbone.pt','cuda')
  state=torch.load(folder/'scorer.pt',map_location='cpu',weights_only=True)
  rs=RevisitSet(z,state['mean'].numpy(),state['std'].numpy())
  net=RevisitScorer(rs.x.shape[1],cfg['scorer']['hidden'])
  net.load_state_dict(state['model'])
  lp=scorer_log_probs(net.cuda().eval(),rs,'cuda')
  tops=[]
  for ix,logits in core_logits(m,z,'cuda'):
   ids,_,mask=rs.gather(ix.numpy())
   scores=final_scores(logits,ids.cuda(),revisit_bonus(lp[ix].cuda(),mask.cuda()),cfg['scorer']['lam'])
   tops.append(scores.topk(20,1).indices.cpu().numpy())
  top=np.concatenate(tops)
  t=z.label.numpy()
  rank=np.min(np.where(top==t[:,None],np.arange(1,21),21),axis=1)
  saved=np.load(folder/'ranks.npz')
  np.testing.assert_array_equal(rank,np.minimum(saved['r'],21))
  np.savez(out/f'{seed}.npz',top=top,target=t,q=saved['q'])
  print(city,seed,len(t),'ranks verified',flush=True)
if __name__=='__main__':
 for c in sys.argv[1:] or cities:export(c)
