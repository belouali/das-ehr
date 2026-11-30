#!/usr/bin/env python
"""Best and worst random sets in MIMIC-IV.

Target, candidates, model inputs and the 200 random sets are those of `38_iecv.py mimic --measure mean` (same
random stream, so the same sets). For each outcome the MIMIC-IV stays are split 50/50 within outcome class. The
random set whose model has the highest AUROC on the first half and the set with the lowest are scored on the second
half, with the 10 nearest candidates by mean DAS and by the membership model. The reference is the mean AUROC of the
200 random sets on that half, with 2,000 bootstrap resamples of the half within outcome class.

Writes <results>/site_selection/best_worst_draws_mimic.parquet (best_worst_draws_mimic_with_medication.parquet with
--sample with_medication). scripts/pool_gains.py turns the draws into estimates and 95% CIs.

Usage (from paper/): python scripts/59_best_worst_random_sets_mimic.py [--sample with_medication]
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("iecv", HERE / "38_iecv.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

SELECTED = ["near_mean", "near_membership"]
DRAWS = []


def score_halves(task, ti, arms, P, ym, seed):
    rng = np.random.default_rng([seed, 5900, ti])
    pos, neg = rng.permutation(np.flatnonzero(ym == 1)), rng.permutation(np.flatnonzero(ym == 0))
    first = np.sort(np.r_[pos[: len(pos) // 2], neg[: len(neg) // 2]])     # chooses the best and worst random sets
    second = np.sort(np.r_[pos[len(pos) // 2:], neg[len(neg) // 2:]])      # scores every set
    keep = [i for i, a in enumerate(arms) if a.startswith("rand_") or a in SELECTED]
    arms, P = [arms[i] for i in keep], P[keep]
    ri = [i for i, a in enumerate(arms) if a.startswith("rand_")]
    auc_first = np.array([roc_auc_score(ym[first], P[i, first]) for i in ri])
    best, worst = ri[int(np.argmax(auc_first))], ri[int(np.argmin(auc_first))]
    arms2 = arms + ["set_best", "set_worst"]
    P2 = np.vstack([P[:, second], P[best, second], P[worst, second]])
    point, rmean, rauc, draws, auc0, table = M.score_target(arms2, P2, ym[second], M.N_BOOT["mimic"], rng)
    DRAWS.append(table.assign(task=task))
    print(pd.DataFrame([dict(task=task, arm=a, auroc=point[a], random_mean=rmean, gain=point[a] - rmean,
                             lo=np.percentile(draws[a], 2.5), hi=np.percentile(draws[a], 97.5)) for a in point])
          .round(4).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", choices=["all", "with_medication"], default="all")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    M.mimic_run(argparse.Namespace(config="configs/external.yaml", measure="mean", sample=a.sample, jobs=a.jobs,
                                   separate_stays=False, split=0), on_predictions=score_halves)
    res = M.setup()[2]
    tag = "" if a.sample == "all" else "_with_medication"
    pd.concat(DRAWS).to_parquet(res / M.RUN / f"best_worst_draws_mimic{tag}.parquet", index=False)


if __name__ == "__main__":
    main()
