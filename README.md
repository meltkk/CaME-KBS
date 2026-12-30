# CaME

CaME separates ranking unvisited destinations from allocating positions in a joint next-POI list. Its personal reader ranks previously visited places. Its exploration reader learns from personal first visits. The full recorded prefix determines membership in each set.

## Start here

Use a clean checkout, Python 3.12.12 and a CUDA-capable GPU for training. Commands below run from the repository root. The smoke test needs no data or GPU. The supplementary experiments used PyTorch 2.5.1 with CUDA 12.1 on an RTX 4060. The earlier CaME training record lists NumPy 2.4.4. The environment file pins the rerun version 2.3.5. Numeric results may vary with the software stack.

```sh
python -m pip install -r requirements.txt
python -B smoke.py
```

## Inputs

Obtain the original Foursquare NYC and TKY records and GETNext Gowalla-CA files under their respective providers' terms. Follow the [pinned preprocessing instructions](https://github.com/NiallLDY/RECAP/tree/96b661851c693e335726e1d5de06478ecc916e28) for all three regions. Put the resulting train.csv, val.csv and test.csv under the matching RECAP/data/NYC, RECAP/data/TKY and RECAP/data/CA folders. Preserve the files byte for byte. The config directory records the SHA-256 digests, counts and selected weights. The checker stops on mismatches, including line-ending changes.

```sh
git clone https://github.com/NiallLDY/RECAP.git research/mobility_dynamics/impulse/orbit/public_eval/RECAP
git -C research/mobility_dynamics/impulse/orbit/public_eval/RECAP checkout 96b661851c693e335726e1d5de06478ecc916e28
```

## Reproduce CaME

The external repository supplies the preprocessing protocol and split files. CaME training and scoring require no baseline training, weights or prediction files. After data preparation, run these steps in order. Use a separate checkout for each new experiment. Local training produces large feature caches. The pipeline intentionally stops if a previous training directory exists.

```sh
python -B runs/recap_kbs/pipeline.py check
python -B runs/recap_kbs/pipeline.py came
python -B runs/recap_kbs/score_came.py
```

The last command writes came_scores.csv with per-seed and mean scores in percent. It checks the test event indices and targets before scoring.

For debugging, start with `pipeline.py came NYC` and subsequently use `pipeline.py came TKY CA`. The NYC step must run first because it selects fusion parameters for all regions. A fresh validation search can select a different policy. Check the selected parameters against config/v7.json before comparing numbers.

## Checking a run

The private ranking files contain the joint top 20 (`v7`) and the unvisited top 20 (`novel_only`). Look under `runs/departure_v7/NYC/test_{seed}.npz`, `runs/cross/TKY/predictions{suffix}.npz` and `runs/official_ca/runs/cross/CA/predictions{suffix}.npz`. The suffix is empty for 3407, then `_12050` or `_2026`. Keep the matching `departure_v4/{region}/through_test/data.npz` under the same runs root.

We checked a fresh clone in a separate environment on the original machine. We rebuilt queries from all nine split files and scored nine archived rankings. This checks preprocessing and evaluation. It does not verify full retraining on an independent machine. See [the run log](results/replay.txt) and [expected aggregate scores](results/came_scores.csv). Compare means numerically after retraining. The file hash identifies this particular replay.

To repeat the check, use a **second** clean checkout with prepared splits. Set the workspace argument to your completed training checkout. The preparation command writes feature caches, so keep it separate from training.

```sh
python -B smoke.py
python -B runs/recap_kbs/pipeline.py check
python -B mechanism_poi/departure_data.py NYC TKY CA
python -B runs/recap_kbs/score_came.py --workspace PATH_TO_TRAINING_CHECKOUT --rebuilt runs/benchmark
```

The scorer compares the reconstructed user, POI, split, query, category and repeat arrays with the training archive. It checks query identities, users, destinations, first-visit labels and both top-20 lists. The displacement fraction pools first-visit misses over seeds. Its numerator counts missed targets present in the unvisited top 20.

## Optional comparison experiments

Skip this section to reproduce CaME alone. The older comparison scripts cover RECAP, K1-POI and RepeatNet.

```sh
git clone https://github.com/XZJIsme/k1-poi.git research/mobility_dynamics/impulse/orbit/public_eval/k1-poi
git -C research/mobility_dynamics/impulse/orbit/public_eval/k1-poi checkout 234bf2cef65d06746e0ec324a788ef770eb2fd58
python -B runs/recap_kbs/pipeline.py baselines
python -B runs/recap_kbs/pipeline.py sensitivity
python -B runs/recap_kbs/pipeline.py evaluate
```

## Experiments

- `mechanism_poi/departure_data.py` builds the within-split trajectory queries. Every target has a preceding event. The split contains 10,309, 35,329 and 10,434 test queries for NYC, TKY and CA.
- `v7_intent.py` updates the traveler's state. `v7_explore.py` trains the catalog expert. `v7.py` combines the two readers and merges the lists. Earlier stages build the base, history, choice and peer scores. The three ranking seeds 3407, 12050 and 2026 share one catalog expert per region trained with seed 3407.
- `runs/recap_kbs/train.py` invokes the upstream RECAP implementation. `replay.py` and `export_recap.py` verify ranks and export top-20 lists. `k1.py` uses the K1-POI model and reranker with the origin clock, top-200 reranking and selection by validation MRR@200. `repeat.py` implements the session model from [Ren et al.](https://arxiv.org/abs/1812.02646) with three attention pools and recommendation loss. Its session prefix resets at trajectory and split boundaries. K1-POI and RepeatNet are protocol adaptations. Their training settings can differ from the benchmark.
- `disjoint.py` repeats only the final NYC grid search using validation users outside the calibration set. `transfer.py` transfers those coefficients to TKY and CA. The original fitted scorers remain fixed. This is a post hoc sensitivity check.
- `evaluate.py` checks the target IDs and event indices, then calculates hit rates and single-relevance NDCG from the same ranked lists. Gains are CaME minus comparator. Component rows report CaME minus the control that removes or replaces the named component. The arrival control uses the prior state. The state control also removes the associated category correction. Interactions make the differences nonadditive.
- The bootstrap averages matched seed differences within each query, resamples users with replacement 4,000 times (seed 20261229), and keeps the query weighting. Subsets use the same user draws. Intervals are pointwise and conditional on the trained models. No confidence interval is inferred from released means.

## Output and access

The optional comparison evaluator writes seeds.csv, paired.csv and groups.csv in runs/recap_kbs. Aggregate tables are in results. Each generated file under runs/recap_kbs/MODEL/REGION/SEED.npz holds top (ordered zero-based POIs), q (event index) and target (next POI). The matching through_test/data.npz supplies user IDs and visit status. The model name is CaME, RECAP, K1-POI or RepeatNet.

The public release excludes raw records, query-level lists, caches and trained checkpoints. Aligned location predictions and identifiers could reveal individual travel patterns. The project does not redistribute the underlying check-ins or user-specific parameters. Authorized data holders can generate these artifacts locally. The MIT license covers the authors' code. Upstream projects and datasets retain their own terms.
