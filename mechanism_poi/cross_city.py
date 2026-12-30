"""City-specific training with policy coefficients transferred from NYC."""
from pathlib import Path
import sys,json,subprocess,os
city=sys.argv[1]
assert city in ('CA','TKY')
home=Path('runs/cross')/city
home.mkdir(parents=True,exist_ok=True)
src=Path('mechanism_poi')
def adapt(name):
    s=(src/(name+'.py')).read_text(encoding='utf8')
    if name in ['v5_choice','v6_memory','v6_explore','v7_intent','v7_explore']:
        s=s.replace('NYC',city)
    if name=='v5_choice':
        s=s.replace('self.entity[:,j][g]','torch.where(g==0,self.entity[0,j],torch.where(g==1,self.entity[1,j],self.entity[2,j]))')
        s=s.replace('OUT=ROOT.parent/"departure_v5"',f'OUT=Path("runs/cross/{city}")')
    if name=='v6_memory':
        s=s.replace('st[-1],144),dtype=torch.float16,device=DEV','st[-1],144),dtype=torch.float16,device="cpu"').replace('target[pos].float()', 'target[pos.cpu()].to(DEV).float()').replace('10).half()','10).half().cpu()')
    if name=='v7_intent':
        s=s.replace('off[-1],144),dtype=torch.float16,device=DEV','off[-1],144),dtype=torch.float16,device="cpu"').replace('self.x[lookup].float()','self.x[lookup.cpu()].to(DEV).float()')
    if name=='v7_explore':
        s=s.replace('assert len(rows)==22322','assert len(rows)>0').replace('BATCH = 160','BATCH = 64')
        s=s.replace('blocks.append((r,x.cpu(),y,enc.attr))','''dest=OUT/("chunk%d.npy"%len(blocks))
            np.save(dest,x.cpu().numpy())
            blocks.append((r,dest,y,enc.attr))''').replace('x = raw.cuda()','x = gpu(np.load(raw))')
    if name=='v7':
        s=s.replace("v6.OUT/'frozen.json'","Path('runs/departure_v6/NYC/frozen.json')")
        s=s.replace('base,g,choice=base[idx],g[idx],choice[idx]','base,g,choice=base[idx].cpu(),g[idx].cpu(),choice[idx].cpu()').replace('seed)[1,idx]','seed)[1,idx].cpu()')
        s=s.replace('cat=tensor(a[\'cat\'])','read=read.cpu()\n    signal=[z.cpu() for z in signal]\n    lab=lab.cpu()\n    head,peer=head.cpu(),peer.cpu()\n    cat=torch.as_tensor(a["cat"]).long()')
        s=s.replace('torch.arange(len(query),device=DEV).split(1024)','torch.arange(len(query)).split(128)').replace('y=tensor(a[\'p\'][a[\'q\'][query[i.cpu().numpy()]]])','y=torch.as_tensor(a["p"][a["q"][query[i.numpy()]]]).long()')
    (home/(name+'.py')).write_text(s,encoding='utf8')

if len(sys.argv)==2:
    for name in ['v5_choice','v6_memory','v6_explore','v7_intent','v7_explore','v7']:
        adapt(name)
    for stage in ['base','choice','head','peer','memory','intent','catalog','testcache','evaluate']:
        print(city,stage,flush=True)
        subprocess.run([sys.executable,'-Bu',__file__,city,stage],check=True)
    sys.exit()

stage=sys.argv[2]
sys.path.insert(0,str(home.resolve()))
import numpy as np,torch
torch.set_num_threads(4)
from v4_data import prepare,cache,ROOT
from v4_train import load_data
path=ROOT/city
seed=int(os.environ.get('CITY_SEED','3407'))
assert seed in (3407,12050,2026)
tag='' if seed==3407 else '_'+str(seed)
if stage=='base':
    if not (path/f'policy_{seed}.json').exists():
        subprocess.run([sys.executable,'-Bu','mechanism_poi/v4.py',city,'--seeds',str(seed)],check=True)
elif stage=='choice':
    import v5_choice as ch
    if not (home/f'pilot_{seed}.pt').exists():
        folder,a=load_data(city)
        rows=np.flatnonzero(a['s'][a['q']]==1)
        ch.run(seed,a,folder,rows,ch.tuning_users(a['u'][a['q'][rows]]))
elif stage=='head':
    import v3_discovery
    dest=Path('runs/departure_v51')/city/'train'
    if not (dest/'discovery.npz').exists():
        v3_discovery.run(city,source=cache(city,False),dest=dest)
elif stage=='peer':
    import v6_explore as peer
    peer.SEEDS=(seed,)
    if not (peer.OUT/f'expert_{seed}.pt').exists(): peer.train(load_data(city)[1])
elif stage=='memory':
    import v6_memory as mem
    mem.SEEDS=(seed,)
    if not (home/f'memory{tag}.done').exists():
        mem.train()
        (home/f'memory{tag}.done').touch()
elif stage=='intent':
    import v7_intent as intent
    if not (home/f'intent{tag}.done').exists():
        intent.train((seed,))
        (home/f'intent{tag}.done').touch()
elif stage=='catalog':
    import v7_explore as exp
    exp.OUT.mkdir(parents=True,exist_ok=True)
    if not (home/'catalog.done').exists():
        exp.train(load_data(city)[1])
        (home/'catalog.done').touch()
elif stage=='testcache':
    if not (cache(city,True)/'ready.json').exists():prepare(city,True)
elif stage=='evaluate':
    import v7,v6,v7_explore as exp
    v6.V5=home
    folder,a=load_data(city,True)
    rows=np.flatnonzero(a['s'][a['q']]>0)
    take=np.flatnonzero(a['s'][a['q'][rows]]==2)
    policy=json.loads(Path('runs/departure_v7/NYC/frozen.json').read_text())['policy']
    expert=exp.scores(folder,a,rows[take],seed).cpu()
    o,aux=v7.seed_run(folder,a,seed,rows,take,expert,True,[tuple(policy)])
    np.savez(home/f'predictions{tag}.npz',**o)
    info={k:v7.summarize([o],k) for k in ['v51','v6','v7','no_intent','no_full','pre_only','neither']}
    info.update(city=city,policy=policy,seed=seed,aux=aux,n=len(take))
    (home/f'result{tag}.json').write_text(json.dumps(info,indent=2))
    print(info['v7'])
