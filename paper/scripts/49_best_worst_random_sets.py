#!/usr/bin/env python
"""Best and worst random sets in eICU.

Targets, candidates, model inputs and training sets are those of `38_iecv.py loop`. For each target and outcome, the
target's ICU stays are split 50/50 within outcome class. Of 200 random sets of 10 candidates, the set whose model
has the highest AUROC on the first half and the set with the lowest are scored on the second half. The 10 nearest
candidates by mean DAS and by the membership model are scored on the same half. The reference is the mean AUROC of
the 200 random sets on that half, with 1,000 bootstrap resamples of the half within outcome class.

Writes <results>/site_selection/best_worst_targets_<sample>.csv (one row per target and outcome; the run resumes
from it) and best_worst_draws_<sample>/. scripts/pool_gains.py pools them.

Usage (from paper/): python scripts/49_best_worst_random_sets.py [--sample with_medication]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("iecv", HERE / "38_iecv.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

SELECTED = ["near_mean", "near_membership"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", choices=["all", "with_medication"], default="all")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    cfg, st, res, rowlevel = M.setup()
    out_dir = res / M.RUN
    out_dir.mkdir(exist_ok=True)
    study = pd.read_csv(res / "study_hospitals.csv")
    e, XM, Y, rows_of, V, no_med = M.load_eicu(cfg, rowlevel)
    X24 = M.first_day_inputs(XM, e, rowlevel)
    XDIS = M.discharge_inputs(XM, e, M.FLAGS, e.los_d)
    if args.sample == "with_medication":
        study = study[~study.no_medication]
    members = study.hospitalid.to_numpy()
    das_ok = set().union(*[set(V[c].index) for c in M.CONDITIONS])
    out = out_dir / f"best_worst_targets_{args.sample}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["target", "task"])
    keys = set(zip(done.target, done.task))
    seed = int(st["seed"]) + 4900
    scode = {"all": 1, "with_medication": 2}[args.sample]
    for t in members:
        if all((t, k) in keys for k in M.TASKS):
            continue
        pool = np.array([h for h in members[members != t] if h in das_ok])
        rt = rows_of[t]
        tvec = {c: V[c].loc[t].to_numpy(float) for c in M.CONDITIONS if t in V[c].index}
        ang = M.das_rankings(V, tvec, pool)
        cs = Parallel(n_jobs=args.jobs)(delayed(M.membership_c)(XM[rows_of[h]], XM[rt], int(st["seed"]) + int(h)) for h in pool)
        sets = M.make_sets(ang, pd.Series(cs, index=pool))
        sets = {k: sets[k] for k in SELECTED if k in sets}
        rows = []
        for ti, task in enumerate(M.TASKS):
            if (t, task) in keys:
                continue
            if task in M.ELIG:
                el = M.ELIG[task]
                rtk, rows_k, Xk = rt[el[rt]], {h: rows_of[h][el[rows_of[h]]] for h in pool}, XDIS
            else:
                rtk, rows_k, Xk = rt, rows_of, X24
            y, yt = Y[task], Y[task][rtk]
            row = dict(target=t, task=task, sample=args.sample, stays=len(rtk), events=int(yt.sum()), pool=len(pool))
            rng = np.random.default_rng([seed, scode, ti, int(t)])
            pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
            if len(pos) < 2 or len(neg) < 2:
                rows.append({**row, "skipped": "fewer than 2 events or non-events"})
                continue
            pos, neg = rng.permutation(pos), rng.permutation(neg)
            first = np.sort(np.r_[pos[: len(pos) // 2], neg[: len(neg) // 2]])     # chooses the best and worst random sets
            second = np.sort(np.r_[pos[len(pos) // 2:], neg[len(neg) // 2:]])      # scores every set
            rand = [rng.choice(pool, M.K, replace=False) for _ in range(M.N_RAND)]
            jobs = M.training_rows(sets, rand, rows_k)
            fits = Parallel(n_jobs=args.jobs, batch_size=8)(delayed(M.fit_one)(Xk, y, r, Xk[rtk]) for _, r in jobs)
            ok = [i for i, f in enumerate(fits) if f is not None]
            arms = [jobs[i][0] for i in ok]
            P = np.vstack([fits[i] for i in ok])
            ri = [i for i, a in enumerate(arms) if a.startswith("rand_")]
            auc_first = np.array([roc_auc_score(yt[first], P[i, first]) for i in ri])
            best, worst = ri[int(np.argmax(auc_first))], ri[int(np.argmin(auc_first))]
            arms2 = arms + ["set_best", "set_worst"]
            P2 = np.vstack([P[:, second], P[best, second], P[worst, second]])
            point, rmean, rauc, draws, auc0, table = M.score_target(arms2, P2, yt[second], M.N_BOOT["eicu"], rng)
            dd = out_dir / f"best_worst_draws_{args.sample}"
            dd.mkdir(exist_ok=True)
            table.to_parquet(dd / f"{t}_{task}.parquet", index=False)
            row.update(random_auc=rmean, random_sd=rauc.std())
            for a in point:
                row.update({f"{a}_auc": point[a], f"{a}_gain": point[a] - rmean, f"{a}_se": draws[a].std(ddof=1)})
            rows.append(row)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(out, index=False, float_format="%.6f")
        print(f"target {t} done ({done.target.nunique()}/{len(members)})", flush=True)


if __name__ == "__main__":
    main()
