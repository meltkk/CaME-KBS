from audit import *
import sys,torch
sys.path.insert(0,str(root/'runs/kbs_fill'))
import fill
city=sys.argv[1]
assert city in ('CA','TKY')
fill.BLS=root
base=fill.setup(city)
fill.bind_city(city,base)
import v7, v7_intent, v7_explore
torch.set_grad_enabled(False)
torch.set_num_threads(4)
v7_intent.OUT,v7_explore.OUT,paths=fill.frozen_paths(city,base)
cfg=tuple(json.loads((h/'selection.json').read_text())['selected'])
folder,a=v7.load_data(city,True)
rows=np.flatnonzero(a['s'][a['q']]==2)
expert=v7_explore.scores(folder,a,rows,3407)
for seed in seeds:
 out=h/f'separated_{city}_{seed}.npz'
 if out.exists():continue
 o=fill.score_seed(city,folder,a,seed,expert,cfg,True)[0]
 ref=np.load(paths[seed])
 for key in ['query','uid','target','group']:np.testing.assert_array_equal(o[key],ref[key])
 np.savez(out,**{k:o[k] for k in ['query','uid','target','group','v7']})
 print(city,seed,fill.summarize_runs([o]))

