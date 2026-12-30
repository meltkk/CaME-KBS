"""Audit three frozen NYC Top-20 exports against reconstructed user prefixes.

No training, policy selection or score imports. The equal-slot probes hold all
positions and identities of previous visits fixed, replacing only the previously
unseen candidates by their order in V7's novel_only lists. Observed next events
are unchanged. No counterfactual user choice is inferred.

Use --self-test for a purely synthetic, in-memory check without file I/O.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import age_diagnostics as age, v51_verify as verify
else:
    import age_diagnostics as age
    import v51_verify as verify


V6 = Path("runs/departure_v6/NYC")
OUTPUT = Path("runs/departure_v7/NYC")
MODELS = ("v51","v6","no_intent","pre_only","v7")
HISTORICAL = ("v51","v6")
TYPES = ("recent","long","new")
FIELDS = ("query","uid","target","group")
require = verify.require


def inspect_exports(v51,v6,v7,truth):
    """All IDs and ordering are checked independently for each seed."""
    n = len(truth["query"])
    for model,src in (("v51",v51),("v6",v6),("v7",v7)):
        for key in FIELDS:
            # Earliest exports carry only the query index and group.
            if model=="v51" and key in ("target","uid") and key not in src:
                continue
            require(key in src, f"{model} missing {key}")
            field = verify.integer(src[key],(n,),key)
            require(np.array_equal(field,truth[key]),f"{model} mismatched {key}")
    raw = dict(v51=v51["v51"],v6=v6["v6"],v7=v7["v7"],pre_only=v7["pre_only"],
               no_intent=v7["no_intent"],novel_only=v7["novel_only"])
    for name,items in raw.items():
        verify.ranks_from_top(items,truth,name)
    return raw


def replace_new(items,types,novel):
    """Inputs [query, seed, 20]. No target, target type or outcome is used."""
    mask = types==2
    order = np.maximum(mask.cumsum(axis=2)-1,0)
    return np.where(mask,np.take_along_axis(novel,order,axis=2),items)


def exposure(types,hits,group,k):
    """Exposure on all lists in this stratum, pooled over queries and seeds."""
    out = {}
    for g,name in enumerate(TYPES):
        keep = types[:,:,:k]==g
        slots = keep.sum(axis=(0,2))
        matched = (keep & hits[:,:,:k]).sum(axis=(0,2))
        eligible = int((group==g).sum())
        out[name] = dict(
            slots_by_seed=slots.tolist(), hits_by_seed=matched.tolist(),
            slots_per_list=float(slots.mean()/len(group)),
            lists_with_group_pct=float(100*keep.any(2).mean()),
            hits_per_100_slots=float(100*matched.sum()/slots.sum()) if slots.sum() else None,
            hits_per_100_queries=float(100*matched.mean()/len(group)),
            **{f"target_group_hr{k}_pct":float(100*matched.mean()/eligible) if eligible else None})
    require(np.isclose(sum(x["slots_per_list"] for x in out.values()),k),"Invalid slot counts")
    return out


def score(top,truth,name):
    rs = np.stack([verify.ranks_from_top(x,truth,name) for x in top.transpose(1,0,2)])
    return verify.values(rs)


def summarize(data,truth,exports,draws=verify.DRAWS):
    require(len(exports)==len(verify.SEEDS),"Need all paired seeds")
    order = MODELS+("novel_only",)
    top = {m:np.stack([e[m] for e in exports],axis=1).astype(np.int64,copy=False) for m in order}
    lag,ta,oa,slot = age.replay(data,truth,np.stack([top[k] for k in order],axis=2))
    types = {m:slot[:,:,j] for j,m in enumerate(order)}
    group = truth["group"]
    require(np.all(types["novel_only"]==2),"novel_only contains a previously seen POI")
    y = truth["target"][:,None,None]
    swaps = {}
    for m in HISTORICAL+("v7",):
        swaps[m] = replace_new(top[m],types[m],top["novel_only"])
        known = types[m]!=2
        require(np.array_equal(swaps[m][known],top[m][known]),"Revisit identity changed")
    # Independently validate every substituted list, including all 20 slot types.
    _,_,_,actual_slots = age.replay(data,truth,np.stack(list(swaps.values()),axis=2))
    for index,model in enumerate(swaps):
        require(np.array_equal(types[model],actual_slots[:,:,index]),"Slot assignment changed")
    values = {m:score(top[m],truth,m) for m in order}
    swapped = {m:score(swaps[m],truth,"same_slots_"+m) for m in HISTORICAL}
    for m in HISTORICAL:
        require(np.array_equal(swapped[m][:,group!=2],values[m][:,group!=2]),
                f"Equal-slot substitution changed a revisit rank in {m}")
    hits = {m:top[m]==y for m in MODELS}
    for m in MODELS:
        require(np.all(~hits[m] | (types[m]==group[:,None,None])),f"{m} slot labels disagree")
    target30 = ta>=30*24-1e-8
    origin30 = oa>=30*24-1e-8
    masks = dict(all=group>=0,recent=group==0,long=group==1,new=group==2,revisit=lag>0,
                 target_ge30d=target30,target_ge30d_lag_gt16=target30 & (lag>16),
                 origin_ge30d=origin30,origin_ge30d_lag_gt16=origin30 & (lag>16))
    result = dict(
        city="NYC", split="test", seeds=verify.SEEDS, catalog=truth["catalog"], models=MODELS,
        n=len(group),users=int(len(np.unique(truth["uid"]))),time_ties=truth["tied_times"],
        window_events=16,ranking="Top-20 positions with list order breaking ties. Misses rank 21. "
                                 "Metrics in percent. Same observed next record for all policies.",
        groups="Recent: last 16 observations. Long: earlier visits only. New: absent from prefix. "
               "Overlapping age diagnostics compare the last visit to the target with the target "
               "or origin clock in cached t (24 hours per day). No future clock enters ranking.",
        delta_definition="V7 minus reference in percentage points [estimate, lower, upper].",
        slot_definition="Positions pooled over seeds in each stratum. Within same_slots, delta "
                        "is the V7 novel_only replacement minus the given historical list, "
                        "keeping each exact slot type and every revisit POI. No target-based "
                        "filtering when replacing. Results concern recorded outcomes only.",
        novel_definition="new.novel_only ranks within unseen candidates conditional on a true "
                         "first visit. Diagnostic only. Replaying V7's own new slots checks "
                         "agreement, but full and restricted lists may follow different orders.",
        v7_self_replay_mismatched_rows_by_seed=(swaps["v7"]!=top["v7"]).any(2).sum(0).tolist(),
        bootstrap_draws=draws,bootstrap_seed=verify.BOOTSTRAP_SEED,
        interval="Paired percentile 95% intervals. Average seeds per query before resampling "
                 "represented users with replacement in each stratum, retaining all their queries. "
                 "Shared draws across contrasts. No multiplicity or training uncertainty correction.")
    for i,(label,mask) in enumerate(masks.items()):
        uid = truth["uid"][mask]
        info = dict(n=len(uid),users=int(len(np.unique(uid))))
        result[label] = info
        if not len(uid):
            continue
        def boot(x):
            rng = np.random.default_rng([verify.BOOTSTRAP_SEED,i])
            return verify.bootstrap(uid,x.mean(0),rng,draws)
        scores = {m:values[m][:,mask] for m in MODELS}
        info.update({m:verify.metrics(x.mean(0)) for m,x in scores.items()})
        info["delta"] = {}
        info["per_seed_delta"] = {}
        for m in MODELS[:-1]:
            diff = scores["v7"]-scores[m]
            info["delta"][m] = boot(diff)
            info["per_seed_delta"][m] = [verify.metrics(x) for x in diff]
        info["top1_hits_by_seed"] = {m:(x[:,:,0]>0).sum(1).tolist() for m,x in scores.items()}
        if label=="new":
            info["novel_only"] = verify.metrics(values["novel_only"][:,mask].mean(0))
        for k in (10,20):
            batch = {}
            for m in MODELS:
                batch[m] = exposure(types[m][mask],hits[m][mask],group[mask],k)
                count = sum(v["hits_per_100_queries"] for v in batch[m].values())
                require(np.isclose(count,info[m][f"HR@{k}"]),f"{m} exposure mismatch")
            info[f"top{k}"] = batch
        info["same_slots"] = {}
        for m in HISTORICAL:
            edited = swapped[m][:,mask]
            diff = edited-scores[m]
            meta = dict(metrics=verify.metrics(edited.mean(0)),delta=boot(diff),
                        per_seed_delta=[verify.metrics(v) for v in diff],
                        rows_changed_by_seed=(swaps[m][mask]!=top[m][mask]).any(2).sum(0).tolist())
            for k in (10,20):
                st = exposure(types[m][mask],swaps[m][mask]==y[mask],group[mask],k)
                meta[f"top{k}_new"] = st["new"]
                require(st["new"]["slots_by_seed"]==info[f"top{k}"][m]["new"]["slots_by_seed"],
                        "Exposure not held fixed")
            info["same_slots"][m] = meta
    return result


def main():
    paths = [verify.DATA]
    exports = []
    with np.load(verify.DATA,allow_pickle=False) as data:
        truth = verify.reconstruct(data)
        require(truth["catalog"]==5069 and len(truth["query"])==10309,"Wrong NYC protocol")
        for seed in verify.SEEDS:
            a,b,c = [folder/f"test_{seed}.npz" for folder in (verify.OUTPUT,V6,OUTPUT)]
            with np.load(a,allow_pickle=False) as old, np.load(b,allow_pickle=False) as mid, \
                 np.load(c,allow_pickle=False) as new:
                exports.append(inspect_exports(old,mid,new,truth))
            paths.extend([a,b,c])
        result = summarize(data,truth,exports)
    result["sha256"] = {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    path = OUTPUT/"verified.json"
    path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    for k,info in result.items():
        if isinstance(info,dict) and "delta" in info:
            print(k,info["n"],"V7 - V6 NDCG@10",info["delta"]["v6"]["NDCG@10"])
    print(path)


def self_test():
    p = np.r_[np.arange(17),1,2,0,19,19,20,1]
    j = np.arange(len(p))
    same = ~np.isin(j,[0,16,22])
    data = dict(p=p,u=(j>=22).astype(int),s=np.where(j>=16,2,0),same=same,
                t=j*48.,q=np.flatnonzero(same),cat=np.arange(72))
    truth = verify.reconstruct(data)
    require(truth["group"].tolist()==[0,0,1,2,0,2],"Group reconstruction")
    fields = {k:truth[k] for k in FIELDS}
    x = np.tile(np.arange(20,40),(6,1))
    x[2,:3] = [0,1,2]  # previous visits cannot be moved
    novel = np.tile(np.arange(40,60),(6,1))
    novel[3,0] = 19
    novel[5,0] = 1
    y = x.copy()
    y[3,0] = 19
    old = dict(query=truth["query"],group=truth["group"],v51=x)
    mid = dict(fields,v6=x)
    new = dict(fields,pre_only=x,no_intent=x,v7=y,novel_only=novel)
    alt = inspect_exports(old,mid,new,truth)
    null = inspect_exports(old,mid,dict(new,v7=x),truth)
    out = summarize(data,truth,[null,alt,alt],draws=128)
    json.dumps(out,allow_nan=False)
    require(out["target_ge30d"]["n"]==3 and out["target_ge30d_lag_gt16"]["n"]==1,"Age labels")
    require(out["long"]["delta"]["v6"]["HR@1"]==[0.,0.,0.],"Null difference")
    require(np.isclose(out["new"]["delta"]["v51"]["HR@10"][0],100/3),"Seed weighting")
    require(out["new"]["novel_only"]["HR@1"]==100.,"Unseen eligibility")
    for ref in HISTORICAL:
        swapped = out["new"]["same_slots"][ref]
        require(swapped["delta"]["HR@10"]==[100.,100.,100.],"Equal-slot gain")
        require(swapped["metrics"]["HR@1"]==50.,"Unchanged known first slot")
        require(swapped["top10_new"]["slots_by_seed"]==[19]*3,"Bad slot preservation")
        require(out["revisit"]["same_slots"][ref]["delta"]["NDCG@10"]==[0.,0.,0.],"Revisit drift")
    for bad in (dict(new,v7=x*0),dict(new,target=truth["target"][::-1]),
                dict(new,pre_only=x+100),dict(new,query=truth["query"][::-1])):
        try:
            inspect_exports(old,mid,bad,truth)
        except ValueError:
            continue
        raise AssertionError("Corrupt export accepted")
    fake = novel.copy()
    fake[0,0]=0
    try:
        wrong = inspect_exports(old,mid,dict(new,novel_only=fake),truth)
        summarize(data,truth,[wrong]*3,draws=64)
    except ValueError as exc:
        require("previously seen" in str(exc),"Unexpected validation failure")
    else:
        raise AssertionError("Prior visit accepted as new")
    print("Synthetic V7 checks passed")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test",action="store_true")
    if cli.parse_args().self_test:
        self_test()
    else:
        main()

