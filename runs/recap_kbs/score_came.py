"""Score archived CaME predictions, independently of all comparison models."""
import argparse
import csv
from pathlib import Path
import numpy as np
from audit import root,cities,seeds
from evaluate import measure,fields

def evaluate_came(workspace, rebuilt=None):
    report=[]
    for city in cities:
        base=workspace/('runs/official_ca/runs' if city=='CA' else 'runs')
        with np.load(base/'departure_v4'/city/'through_test/data.npz') as a:
            if rebuilt is not None:
                with np.load(rebuilt/city/'data.npz') as fresh:
                    for key in ('q','u','p','s','cat','repeat'):
                        np.testing.assert_array_equal(a[key],fresh[key],err_msg=f'{city}: {key}')
            q=a['q']
            ix=np.flatnonzero(a['s'][q]==2)
            target=a['p'][q[ix]]
            first=a['repeat'][ix]<0
            users=a['u'][q[ix]]
            n=len(a['cat'])
        missed=displaced=0
        values=[]
        for seed in seeds:
            suffix='' if seed==3407 else '_'+str(seed)
            path=(base/'departure_v7/NYC'/f'test_{seed}.npz' if city=='NYC'
                  else base/'cross'/city/f'predictions{suffix}.npz')
            with np.load(path) as pred:
                np.testing.assert_array_equal(pred['query'],ix)
                np.testing.assert_array_equal(pred['target'],target)
                np.testing.assert_array_equal(pred['group']==2,first)
                np.testing.assert_array_equal(pred['uid'],users)
                top=pred['v7']
                novel=pred['novel_only']
                if novel.max()>=n:
                    raise ValueError(f'Invalid unvisited POI in {path}')
                within=measure(novel,target)[:,2]>0
                if top.max()>=n:
                    raise ValueError(f'Invalid POI in {path}')
                metrics=measure(top,target)
                joint=metrics[:,2]>0
                if np.any(joint & first & ~within):
                    raise ValueError(f'Inconsistent first-visit ranks in {path}')
                missed+=int((first & ~joint).sum())
                displaced+=int((first & ~joint & within).sum())
                scores=np.r_[metrics.mean(0),metrics[first,2].mean(),metrics[~first,2].mean()]
                values.append(scores)
                report.append([city,seed,len(ix),*scores])
        print(f'{city} displaced / missed first visits across seeds: {displaced}/{missed}')
        report.append([city,'mean',len(ix),*np.mean(values,axis=0)])
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,default=root)
    parser.add_argument('--output',type=Path,default=Path('came_scores.csv'))
    parser.add_argument('--rebuilt',type=Path,help='Directory of independently rebuilt region/data.npz files')
    args=parser.parse_args()
    report=evaluate_came(args.workspace,args.rebuilt)
    with args.output.open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['city','seed','queries',*fields,'first_HR@20','return_HR@20'])
        writer.writerows(report)
    for row in report:
        if row[1]=='mean':
            print(row[0],row[2],np.round(row[3:],4))
