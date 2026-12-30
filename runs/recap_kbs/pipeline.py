"""Run in a clean checkout. Never replace an existing recorded experiment."""
import sys,os,json,shutil,subprocess,hashlib
from pathlib import Path
from audit import root,h,repo,seeds,cities
os.chdir(root)
os.environ['RECAP_ROOT']=str(repo)
os.environ['PYTHONUTF8']='1'
def invoke(base,script,*args):
 print(base,script,args,flush=True)
 subprocess.run([sys.executable,'-Bu',str(script),*args],cwd=base,check=True)
def train(c):
 ca=c=='CA'
 base=root/'runs/official_ca' if ca else root
 if ca:
  shutil.copytree(root/'mechanism_poi',base/'mechanism_poi',dirs_exist_ok=True)
  for v in ('v51','v6','v7'):
   dest=base/f'runs/departure_{v}/NYC'
   dest.mkdir(exist_ok=True,parents=True)
   shutil.copyfile(root/f'runs/departure_{v}/NYC/frozen.json',dest/'frozen.json')
  (base/'data').mkdir(exist_ok=True)
  shutil.copytree(repo/'data/CA',base/'data/CA',dirs_exist_ok=True)
  os.environ['RECAP_ROOT']=str(base)
 else:os.environ['RECAP_ROOT']=str(repo)
 def call(stage,*args):
  invoke(base,f'mechanism_poi/{stage}.py',*args)
 path=base/'runs/departure_v2'/c
 path.mkdir(exist_ok=True,parents=True)
 mode='base' if c=='NYC' else 'gated'
 (path/'lock.json').write_text(json.dumps(dict(selected=[mode,0.])))
 for stage in ('departure_data','v2_history','v2_explore'):call(stage,c)
 subprocess.run([sys.executable,'-B','-c',f"import sys;sys.path.insert(0,'mechanism_poi');import v2_fit;v2_fit.run('{c}',['aux','{mode}'])"],cwd=base,check=True)
 for stage in ('v3_discovery','v3_fit'):call(stage,c)
 if c=='NYC':
  call('v4',c)
  for stage in ('v5_choice','v51_expert','v51','v6_memory','v6_explore','v6','v7_intent','v7_explore'):call(stage)
  call('v7','--lock-dev')
  call('v4',c,'--stage','test')
  for stage in ('v51','v6','v7'):call(stage,'--test')
 else:
  for seed in seeds:
   os.environ['CITY_SEED']=str(seed)
   call('cross_city',c)
def preflight():
 for city in cities:
  expected=json.loads((root/'config'/f'{city}.json').read_text())
  for name,digest in expected['sha256'].items():
   path=repo/'data'/city/name
   if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'Split differs: {path}')
 print('All 9 split files verified')
if __name__=='__main__':
 stage=sys.argv[1]
 preflight()
 if stage=='check':sys.exit()
 if stage=='came':
  for c in (sys.argv[2:] or cities):
   if c not in cities:raise ValueError(c)
   base=root/('runs/official_ca' if c=='CA' else '.')
   if (base/'runs/benchmark'/c/'protocol.json').exists():raise FileExistsError('Run training in a fresh checkout')
   train(c)
 elif stage=='sensitivity':
  invoke(root,root/'output/CaME/review/choice_bypass.py')
  invoke(root,h/'disjoint.py')
  for city in ['TKY','CA']:invoke(root,h/'transfer.py',city)
 elif stage=='baselines':
  for script in ['train','replay','export_recap','k1','repeat']:invoke(root,h/(script+'.py'))
 elif stage=='evaluate':invoke(root,h/'evaluate.py')
 else:raise ValueError(stage)
