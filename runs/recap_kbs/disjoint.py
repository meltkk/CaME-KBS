"""Post hoc NYC validation-user separation for the final grid only."""
from audit import root, h, seeds, np, json
import os,sys,torch,warnings
os.chdir(root)
sys.path.insert(0,str(root/'mechanism_poi'))
import v7
torch.set_num_threads(3)
torch.set_grad_enabled(False)
def evaluate(test,cfg):
 folder,a=v7.load_data("NYC",test)
 rows=np.flatnonzero(a['s'][a['q']]>0)
 take=np.flatnonzero(a['s'][a['q'][rows]]==(2 if test else 1))
 expert=v7.v7_explore.scores(folder,a,rows[take],3407)
 return [v7.seed_run(folder,a,s,rows,take,expert,test,cfg)[0] for s in seeds]
dev=evaluate(False,v7.GRID)
mask=~v7.tuning_users(dev[0]['uid'])
assert mask.sum()==4309
assert not set(dev[0]['uid'][mask]) & set(dev[0]['uid'][~mask])
whole=v7.development(dev)
assert list(whole['selected']['policy'])==json.loads(v7.LOCK.read_text())['policy']
with warnings.catch_warnings():
 # The diagnostic "tuning" slice is empty by construction. Selection only reads the overall slice.
 warnings.simplefilter("ignore",RuntimeWarning)
 sub=v7.development([{k:v[mask] for k,v in o.items()} for o in dev])
cfg=sub['selected']['policy']
report=dict(calibration_queries=int((~mask).sum()),search_queries=int(mask.sum()),search_users=len(set(dev[0]['uid'][mask])),original=whole['selected']['policy'],selected=cfg,feasible=sub['feasible'],validation=sub['selected']['overall'])
print(report,flush=True)
(h/'selection.json').write_text(json.dumps(report,indent=2))
if cfg!=whole['selected']['policy']:
 torch.cuda.empty_cache()
 outputs=evaluate(True,[cfg])
 for seed,o in zip(seeds,outputs):
  np.savez(h/f'separated_{seed}.npz',**{k:o[k] for k in ['query','uid','target','group','v7']})
else:
 outputs=[dict(np.load(v7.OUT/f'test_{s}.npz')) for s in seeds]
report['test']=v7.summarize(outputs,'v7')
(h/'separation.json').write_text(json.dumps(report,indent=2))
print(report['test'])

