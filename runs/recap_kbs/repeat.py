"""RepeatNet (Ren et al. 2019, equations 2-12). Session = same trajectory and split."""
from audit import h,root,seeds,cities
import torch, time, sys
import numpy as np
from torch import nn
class RepeatNet(nn.Module):
 def __init__(self,n,d=100):
  super().__init__()
  self.emb=nn.Embedding(n,d)
  self.rnn=nn.GRU(d,d,batch_first=True)
  self.drop=nn.Dropout(.25)
  self.W=nn.Linear(d,d*3,bias=False)
  self.U=nn.Linear(d,d*3,bias=False)
  self.v=nn.Parameter(torch.randn(3,d)/d**.5)
  self.mode=nn.Linear(d,2,bias=False)
  self.explore=nn.Linear(2*d,n,bias=False)
 def forward(self,x,l):
  hs=self.rnn(self.drop(self.emb(x)))[0]
  last=hs[torch.arange(len(l),device=x.device),l-1]
  valid=torch.arange(x.size(1),device=x.device)[None,:]<l[:,None]
  a=(self.W(hs)+self.U(last)[:,None,:]).view(len(l),x.size(1),3,-1).tanh()
  w=(a*self.v).sum(-1).masked_fill(~valid[:,:,None],-torch.inf).softmax(1).transpose(1,2)
  c=w@hs
  gate=self.mode(c[:,0]).softmax(1)
  logits=self.explore(torch.cat((last,c[:,2]),1))
  rep=torch.zeros_like(logits).scatter_add_(1,x,w[:,1])
  seen=torch.zeros_like(logits).scatter_add_(1,x,valid.float())>0
  return gate[:,:1]*rep+gate[:,1:]*logits.masked_fill(seen,-torch.inf).softmax(1)
def run(city,seed):
 torch.manual_seed(seed)
 out=h/'RepeatNet'/city
 out.mkdir(exist_ok=True,parents=True)
 if (out/f'{seed}.npz').exists():return
 a=dict(np.load((root/('runs/official_ca/runs' if city=='CA' else 'runs'))/'departure_v4'/city/'through_test/data.npz'))
 p,q,s=a['p'],a['q'],a['s']
 starts=np.maximum.accumulate(np.where(a['same'] & np.r_[False,s[1:]==s[:-1]],0,np.arange(len(p))))
 lens=q-starts[q]
 assert lens.min()>=1
 data=torch.tensor(p,device='cuda')
 model=RepeatNet(len(a['cat'])).cuda()
 opt=torch.optim.Adam(model.parameters(),lr=.001,fused=True)
 batches=[]
 for part in range(3):
  groups=[]
  for width in (4,8,16,32,64,128,256,512,1024,2048):
   ix=np.flatnonzero((s[q]==part)&(lens<=width)&(lens>(width//2 if width>4 else 0)))
   if not len(ix):continue
   groups.append((torch.tensor(ix,device='cuda'),int(lens[ix].max())))
  assert sum(len(g[0]) for g in groups)==sum(s[q]==part)
  batches.append(groups)
 def pack(part):
  blocks=[]
  for ids,w in batches[part]:
   if not part:ids=ids[torch.randperm(len(ids),device='cuda')]
   blocks.extend((i,w) for i in ids.split(min(512,32768//w)))
  if not part:np.random.default_rng(seed+ep).shuffle(blocks)
  for i,w in blocks:
   l=length[i]
   j=torch.arange(w,device='cuda')[None,:]
   x=data[query[i,None]-l[:,None]+torch.minimum(j,l[:,None]-1)]
   yield i,model(x,l),data[query[i]]
 query=torch.tensor(q,device='cuda')
 length=torch.tensor(lens,device='cuda')
 best=-1
 print(city,seed,time.ctime())
 for ep in range(20):
  model.train()
  for i,probs,y in pack(0):
   loss=-probs.gather(1,y[:,None]).clamp_min(1e-30).log().mean()
   opt.zero_grad(set_to_none=True)
   loss.backward()
   nn.utils.clip_grad_norm_(model.parameters(),5.)
   opt.step()
  with torch.no_grad():
   model.eval()
   hits=sum((z.argmax(1)==y).sum() for i,z,y in pack(1)).item()
   if hits>best:
    best=hits
    torch.save(dict(model=model.state_dict(),epoch=ep),out/f'{seed}.pt')
   print(city,seed,ep,hits,best,time.ctime())
 model.load_state_dict(torch.load(out/f'{seed}.pt',weights_only=True)['model'])
 with torch.no_grad():
  ix=[];top=[]
  for i,z,y in pack(2):
   torch.testing.assert_close(z.sum(1),torch.ones(len(i),device='cuda'),atol=1e-5,rtol=1e-5)
   ix.append(i);top.append(z.topk(20,1).indices)
  np.savez(out/f'{seed}.npz',top=torch.cat(top)[torch.cat(ix).argsort()].cpu().numpy(),q=q[s[q]==2],target=p[q[s[q]==2]])
if __name__=='__main__':
 torch.set_num_threads(3)
 for c in sys.argv[1:] or cities:
  for seed in seeds:run(c,seed)
