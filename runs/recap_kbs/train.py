import os,sys,json,time,hashlib,subprocess,shutil
from pathlib import Path
from importlib.metadata import version
home=Path(__file__).resolve().parent
root=home.parents[1]
repo=root/'research/mobility_dynamics/impulse/orbit/public_eval/RECAP'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 print('PID',os.getpid(),flush=True)
 files=['model.py','data.py','utils.py','train_backbone.py','train_scorer.py']
 for city in ('NYC','CA','TKY'):
  source=repo
  protocol=json.loads((root/'config'/f'{city}.json').read_text())
  inputs={f:sha(repo/f) for f in files+['configs/'+city.lower()+'.yaml']}
  for f,h in protocol['sha256'].items():
   rel='data/'+city+'/'+f
   assert sha(source/rel)==h
   inputs[rel]=h
  for seed in (3407,12050,2026):
   folder=(root/'runs/benchmark' if city=='NYC' else home)/f'ref_{city}_{seed}'
   folder.mkdir(exist_ok=True,parents=True)
   for stage,pt,result in [('train_backbone','backbone.pt','backbone_metrics.json'),('train_scorer','scorer.pt','metrics.json')]:
    meta=folder/(stage+'.json')
    if meta.exists():
     record=json.loads(meta.read_text())
     assert record['inputs']==inputs and record['weights']==sha(folder/pt) and record['metrics']==sha(folder/result)
     continue
    assert not (folder/pt).exists() and not (folder/result).exists()
    cmd=[sys.executable,'-B','-u',str(repo/(stage+'.py')),'--config',str(repo/'configs'/(city.lower()+'.yaml')),'--seed',str(seed),'--run',str(folder),'--device','cuda']
    start=time.time()
    print(time.ctime(),city,seed,stage,flush=True)
    with (folder/(stage+'.log')).open('a',encoding='utf8') as log:
     subprocess.run(cmd,cwd=source,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1'},check=True)
    assert json.loads((folder/result).read_text())['test']['overall']['count']==protocol['test_size']
    meta.write_text(json.dumps(dict(seed=seed,inputs=inputs,elapsed=time.time()-start,weights=sha(folder/pt),metrics=sha(folder/result),versions={n:version(n) for n in ['torch','pandas','numpy','pyyaml']}),indent=2))
 print('complete',time.ctime(),flush=True)
if __name__=='__main__':run()
