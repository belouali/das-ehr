#!/usr/bin/env python
"""Training-site selection: leave one hospital out in eICU, and MIMIC-IV as an external target.

  hospitals  The study hospitals: eICU hospitals with at least 100 model-eligible ICU stays and a DAS for at least
             one condition. Writes <results>/study_hospitals.csv. The column no_medication marks the hospitals with
             no medication record.
  loop       Each study hospital is the target once. The other study hospitals are its candidates. Candidates are
             ranked by mean DAS, by each condition's DAS, and by a case-mix membership model. For each ranking the
             10 nearest and the 10 farthest candidates form a training set. By mean DAS the candidates after the 10
             nearest also form consecutive bands of 10. The reference is 200 random sets of 10 candidates. Each set
             trains one model on all model-eligible ICU stays of its 10 hospitals. Every model is scored on the
             target's stays, with 1,000 bootstrap resamples of those stays within outcome class. The random sets
             are resampled in each draw.
  mimic      The same with MIMIC-IV as the one target, the study hospitals as candidates, one ranking measure and
             2,000 resamples.

--sample with_medication keeps the hospitals with medication records, as targets and as candidates.
--separate-stays takes the target's DAS and its membership reference from a random half of its stays and scores the
models on the other half. --split 0 to 4 gives five different halves.

Outputs, in <results>/site_selection (with --separate-stays, in its subfolder separate_stays_<split>):
  targets_<sample>.csv          one row per target and outcome: stays, events, each set's AUROC, gain and standard error
  draws_<sample>/               one file per target and outcome: each set's AUROC and the random mean, per bootstrap draw
  set_aurocs_<sample>.csv       the AUROC of every set, the random sets included
  mimic_<measure>.csv, draws_mimic_<measure>/, set_aurocs_mimic_<measure>.csv, mimic_relatedness_<measure>.csv
These files have a row per hospital. Keep them private. scripts/pool_gains.py pools them.

Usage (from paper/):
  python scripts/38_iecv.py hospitals
  python scripts/38_iecv.py loop  [--sample with_medication] [--separate-stays --split 0]
  python scripts/38_iecv.py mimic [--measure diabetes] [--sample with_medication] [--separate-stays]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline as scaled_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from m1_model import C_M1, design_columns
from p0_model import make_pipeline

_spec = importlib.util.spec_from_file_location("s02", HERE / "02_das_external.py")
s02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s02)

CONDITIONS = ["diabetes", "hypertension", "chf", "af"]
FLAGS = [f"{c}_{s}" for c in CONDITIONS for s in ("D", "H", "M")]
TASKS_24H = ["mortality", "A3_los_gt7d", "A6_hospital_los_gt14d", "A7_los_gt5d"]   # predicted 24 hours after ICU admission
TASKS = TASKS_24H + ["icu_readmit"]                                               # predicted at the end of the ICU episode
MIMIC_TASK = {"mortality": "death", "A3_los_gt7d": "los_gt7d", "A6_hospital_los_gt14d": "hosp_los_gt14d",
              "A7_los_gt5d": "los_gt5d"}
K = 10              # hospitals in a training set
MIN_STAYS = 100     # model-eligible ICU stays needed by a study hospital
MIN_HALF = 50       # separate stays: model-eligible stays a target needs in each half
RARE_MIN = 10       # a binary predictor present in fewer training stays is left out of that model
N_RAND = 200        # random sets per target
N_BOOT = {"eicu": 1000, "mimic": 2000}
RUN = "site_selection"
SEED_LOOP, SEED_MIMIC, SEED_HALVES = 2, 9, 2026   # fixed offsets that keep the random streams of the steps apart
ELIG = {}           # outcome -> stays that can have it (ICU readmission: alive at the end of the ICU episode)


def setup(config="configs/external.yaml"):
    """Configuration, site-selection settings, results folder and stay-level folder."""
    cfg_path = Path(os.environ.get("EHRDOC_CONFIG", config)).resolve()
    cfg = yaml.safe_load(open(cfg_path))
    base = cfg_path.parent.parent
    st = yaml.safe_load(open(base / "configs" / "screen_settings.yaml"))["S_site_selection_iecv"]
    res = base / cfg["paths"]["results"]
    res.mkdir(exist_ok=True)
    return cfg, st, res, Path(cfg["paths"]["rowlevel"])


def load_eicu(cfg, rowlevel):
    """eICU model-eligible stays (e), patient covariates (XM), outcomes (Y), row numbers per hospital, documentation
    vectors per condition (V) and the hospitals with no medication record."""
    E = cfg["paths"]["eicu"]
    e = pd.read_parquet(rowlevel / "eicu_m1_features.parquet")
    flags = pd.read_parquet(rowlevel / "eicu_flags.parquet")
    e = e.merge(flags[["patientunitstayid", "any_M"] + FLAGS], on="patientunitstayid", how="left")
    e[FLAGS + ["any_M"]] = e[FLAGS + ["any_M"]].fillna(0).astype(float)
    pt = duckdb.execute(f"""SELECT patientunitstayid, unitdischargeoffset / 1440.0 AS los_d,
                                   (hospitaldischargeoffset - hospitaladmitoffset) / 1440.0 AS hosp_los_d
                            FROM '{E}/patient.parquet'""").df()
    e = e.merge(pt, on="patientunitstayid", how="left")
    assert e[["death", "los_d", "hosp_los_d"]].notna().all().all()
    n0 = len(e)
    episode = pd.read_parquet(rowlevel / "eicu_icu_episode.parquet")
    e = e.merge(episode[["patientunitstayid", "episode_d", "episode_alive", "readmit_after"]], on="patientunitstayid", how="left")
    assert len(e) == n0 and e.episode_d.notna().all()
    e["unit_los_d"] = e.los_d
    e["los_d"] = e.episode_d   # ICU length of stay is the length of the continuous ICU episode
    Y = {"mortality": e.death.to_numpy(int), "A3_los_gt7d": (e.los_d > 7).to_numpy(int),
         "A6_hospital_los_gt14d": (e.hosp_los_d > 14).to_numpy(int), "A7_los_gt5d": (e.los_d > 5).to_numpy(int),
         "icu_readmit": e.readmit_after.to_numpy(int)}
    ELIG["icu_readmit"] = e.episode_alive.to_numpy(bool)
    XM = e[design_columns()].to_numpy(float)
    hid = e.hospitalid.to_numpy()
    rows_of = {h: np.flatnonzero(hid == h).astype(np.int32) for h in np.unique(hid)}
    V = documentation_vectors(flags, cfg["das"]["min_records_per_hospital"])
    no_med = set(e.groupby("hospitalid").any_M.max().loc[lambda s: s == 0].index)
    return e, XM, Y, rows_of, V, no_med


def documentation_vectors(flags, min_stays):
    """Per condition, each hospital's shares of stays in the seven lobes of the D, H, M Venn diagram. A hospital
    needs at least min_stays stays with evidence of the condition."""
    V = {}
    for cond in CONDITIONS:
        cnt = s02.hospital_counts(flags, s02.lobe_codes(flags, cond, ("D", "H", "M")), 7)
        cnt = cnt[cnt.sum(axis=1) >= min_stays]
        V[cond] = cnt.div(cnt.sum(axis=1), axis=0)
    return V


def first_day_inputs(XM, e, rowlevel):
    """Model inputs for the 24-hour outcomes: patient covariates and the evidence flags recorded by 24 hours."""
    f24 = pd.read_parquet(rowlevel / "eicu_flags_24h.parquet")
    g = e[["patientunitstayid"]].merge(f24, on="patientunitstayid", how="left")
    assert (g.patientunitstayid.to_numpy() == e.patientunitstayid.to_numpy()).all()
    return np.hstack([XM, g[FLAGS].fillna(False).astype(float).to_numpy()])


def discharge_inputs(X, d, flags, los_d):
    """Model inputs for ICU readmission: patient covariates, evidence flags and log ICU length of stay."""
    return np.hstack([X, d[flags].to_numpy(float), np.log1p(np.asarray(los_d, float))[:, None]])


def das_rankings(V, target_vecs, cand):
    """Angles (degrees) of candidate hospitals to the target, per condition and their mean."""
    ang = {}
    for cond in CONDITIONS:
        tv = target_vecs.get(cond)
        if tv is None:
            continue
        c = np.array([h for h in cand if h in V[cond].index])
        if len(c) >= 2 * K:
            ang[cond] = pd.Series(s02.angles(V[cond].loc[c].to_numpy(float), tv), index=c)
    if ang:
        m = pd.concat(ang.values(), axis=1).mean(axis=1, skipna=True)
        if len(m) >= 2 * K:
            ang["mean"] = m
    return ang


def membership_c(Xp, Xt, seed):
    """Case-mix membership: cross-validated c-statistic of a model that separates a candidate's stays (1) from the
    target's stays (0) on the patient covariates. A low value means a similar case mix."""
    X = np.vstack([Xp, Xt])
    y = np.r_[np.ones(len(Xp)), np.zeros(len(Xt))]
    keep = X.std(axis=0) > 0
    model = scaled_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    p = cross_val_predict(model, X[:, keep], y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def make_sets(ang, memb):
    """Training sets of K hospitals: nearest and farthest by every ranking, and by mean DAS the bands of K after the
    nearest K (band02 holds ranks 11 to 20, and so on; the last band also takes the remainder)."""
    sets = {}
    for name, a in list(ang.items()) + ([("membership", memb)] if memb is not None else []):
        sets[f"near_{name}"] = a.sort_values(kind="stable").index[:K].to_numpy()
        sets[f"far_{name}"] = a.sort_values(ascending=False, kind="stable").index[:K].to_numpy()
    if "mean" in ang:
        order = ang["mean"].sort_values(kind="stable").index.to_numpy()
        nb = len(order) // K
        for k in range(1, nb):
            sets[f"band{k + 1:02d}"] = order[k * K:(k + 1) * K if k < nb - 1 else len(order)]
    return sets


def training_rows(sets, rand, rows_of):
    """(set name, training rows) for the selected sets and the random sets: all stays of the set's hospitals."""
    out = [(name, np.concatenate([rows_of[h] for h in hs])) for name, hs in sets.items()]
    out += [(f"rand_{i}", np.concatenate([rows_of[h] for h in hs])) for i, hs in enumerate(rand)]
    return out


def fit_one(X, y, rows, Xt):
    """Predictions for Xt from a logistic regression trained on rows. Binary predictors present in fewer than
    RARE_MIN training stays are left out. Returns None when the training outcome has one class."""
    if y[rows].min() == y[rows].max():
        return None
    Xr, Xt = X[rows].copy(), Xt.copy()
    n_pos = Xr.sum(axis=0)
    rare = ((Xr == 0) | (Xr == 1)).all(axis=0) & (n_pos > 0) & (n_pos < RARE_MIN)
    Xr[:, rare] = 0
    Xt[:, rare] = 0
    return make_pipeline(C_M1).fit(Xr, y[rows]).predict_proba(Xt)[:, 1].astype(np.float32)


def presort(P):
    """Sort order and tie-group ids of each prediction vector (rows of P)."""
    order = np.argsort(P, axis=1, kind="stable")
    Ps = np.take_along_axis(P, order, axis=1)
    new = np.ones_like(Ps, dtype=bool)
    new[:, 1:] = Ps[:, 1:] != Ps[:, :-1]
    gid = np.cumsum(new, axis=1) - 1
    return order, gid


def weighted_auc(order, gid, y, w):
    """AUROC of every row for labels y and case weights w (ties count one half)."""
    m, n = order.shape
    ws, ys = w[order], y[order]
    off = (np.arange(m) * n)[:, None]
    flat = (gid + off).ravel()
    wn = np.bincount(flat, (ws * (1 - ys)).ravel(), minlength=m * n).reshape(m, n)
    wp = np.bincount(flat, (ws * ys).ravel(), minlength=m * n).reshape(m, n)
    below = np.cumsum(wn, axis=1) - wn
    W1, W0 = (w * y).sum(), (w * (1 - y)).sum()
    return (wp * (below + 0.5 * wn)).sum(axis=1) / (W1 * W0)


def score_target(arms, P, yt, n_boot, rng):
    """AUROC of every set at the target, and the bootstrap.

    arms names the rows of P (predictions for the target's stays); random sets are named rand_<i>. Each bootstrap draw
    resamples the target's stays within outcome class and resamples the random sets. Returns the AUROC of each
    selected set, the mean AUROC of the random sets, the AUROC of each random set, the draws of each selected set's
    gain (its AUROC minus the mean of the resampled random sets), the AUROC of every row, and a table with one row
    for the estimate (draw -1) and one per draw: the random mean (rmean) and each selected set's AUROC (auc_<set>)."""
    order, gid = presort(P)
    names = np.array(arms)
    is_rand = np.char.startswith(names.astype(str), "rand_")
    sel = [a for a in dict.fromkeys(names[~is_rand])]
    idx_of = {a: np.flatnonzero(names == a) for a in sel}
    ridx = np.flatnonzero(is_rand)
    rec = []

    def record(b, auc, ri):
        rec.append(dict(draw=b, rmean=auc[ri].mean(), **{f"auc_{a}": auc[idx_of[a]].mean() for a in sel}))

    auc0 = weighted_auc(order, gid, yt, np.ones(len(yt)))
    point, rmean = {a: auc0[idx_of[a]].mean() for a in sel}, auc0[is_rand].mean()
    record(-1, auc0, ridx)
    pos, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    draws = {a: np.empty(n_boot) for a in sel}
    for b in range(n_boot):
        w = np.zeros(len(yt))
        np.add.at(w, rng.choice(pos, len(pos)), 1)
        np.add.at(w, rng.choice(neg, len(neg)), 1)
        aucb = weighted_auc(order, gid, yt, w)
        rb_idx = rng.choice(ridx, len(ridx))
        record(b, aucb, rb_idx)
        rb = aucb[rb_idx].mean()
        for a in sel:
            draws[a][b] = aucb[idx_of[a]].mean() - rb
    table = pd.DataFrame(rec).astype({c: "float32" for c in rec[0] if c != "draw"})
    return point, rmean, auc0[is_rand], draws, auc0, table


def run_folder(res, args):
    out = res / RUN
    out.mkdir(exist_ok=True)
    if args.separate_stays:
        out = out / f"separate_stays_{args.split}"
        out.mkdir(exist_ok=True)
    return out


def cmd_hospitals(args):
    cfg, st, res, rowlevel = setup(args.config)
    e, XM, Y, rows_of, V, no_med = load_eicu(cfg, rowlevel)
    size = pd.Series({h: len(r) for h, r in rows_of.items()})
    das_ok = set().union(*[set(V[c].index) for c in CONDITIONS])
    region = duckdb.execute(f"SELECT hospitalid, region FROM '{cfg['paths']['eicu']}/hospital.parquet'").df() \
        .set_index("hospitalid").region.replace({"nan": np.nan})
    t = pd.DataFrame({"hospitalid": sorted(h for h in size[size >= MIN_STAYS].index if h in das_ok)})
    t["region"] = t.hospitalid.map(region).fillna("unknown")
    t["stays"] = t.hospitalid.map(size)
    t["no_medication"] = t.hospitalid.isin(no_med)
    t.to_csv(res / "study_hospitals.csv", index=False)
    print(f"study hospitals: {len(t)} ({int(t.stays.sum()):,} stays); with medication records {int((~t.no_medication).sum())}, "
          f"with none {int(t.no_medication.sum())}")


def cmd_loop(args):
    cfg, st, res, rowlevel = setup(args.config)
    study = pd.read_csv(res / "study_hospitals.csv")
    e, XM, Y, rows_of, V, no_med = load_eicu(cfg, rowlevel)
    if args.sample == "with_medication":
        study = study[~study.no_medication]
    members = study.hospitalid.to_numpy()
    das_ok = set().union(*[set(V[c].index) for c in CONDITIONS])
    X24 = first_day_inputs(XM, e, rowlevel)
    XDIS = discharge_inputs(XM, e, FLAGS, e.los_d)
    seed = int(st["seed"])
    if args.separate_stays:
        # every eICU stay falls at random in half 0 (describes the target) or half 1 (evaluates the models)
        E = cfg["paths"]["eicu"]
        ids = duckdb.execute(f"SELECT patientunitstayid FROM '{E}/patient.parquet' ORDER BY 1").df()
        ids["half"] = np.random.default_rng(seed + SEED_HALVES + 1000 * args.split).integers(0, 2, len(ids))
        half_of = e[["patientunitstayid"]].merge(ids, on="patientunitstayid", how="left").half.to_numpy()
        fl = pd.read_parquet(rowlevel / "eicu_flags.parquet").merge(ids, on="patientunitstayid", how="left")
        VT = documentation_vectors(fl[fl.half == 0], cfg["das"]["min_records_per_hospital"])
        ref_rows = {h: r[half_of[r] == 0] for h, r in rows_of.items()}
        eval_rows = {h: r[half_of[r] == 1] for h, r in rows_of.items()}
        members = np.array([h for h in members if len(ref_rows[h]) >= MIN_HALF and len(eval_rows[h]) >= MIN_HALF
                            and any(h in VT[c].index for c in CONDITIONS)])
        print(f"{len(members)} targets with at least {MIN_HALF} model-eligible stays in each half and a DAS", flush=True)
    out_dir = run_folder(res, args)
    out = out_dir / f"targets_{args.sample}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["target", "task"])
    done_keys = set(zip(done.target, done.task))
    scode = {"all": 1, "with_medication": 2}[args.sample]
    for t in members:
        if all((t, task) in done_keys for task in TASKS):
            continue
        pool = np.array([h for h in members[members != t] if h in das_ok])
        rt = eval_rows[t] if args.separate_stays else rows_of[t]
        rt_ref = ref_rows[t] if args.separate_stays else rt
        VS = VT if args.separate_stays else V
        tvec = {c: VS[c].loc[t].to_numpy(float) for c in CONDITIONS if t in VS[c].index}
        ang = das_rankings(V, tvec, pool)
        cs = Parallel(n_jobs=args.jobs)(delayed(membership_c)(XM[rows_of[h]], XM[rt_ref], seed + int(h)) for h in pool)
        sets = make_sets(ang, pd.Series(cs, index=pool))
        rows = []
        for ti, task in enumerate(TASKS):
            if (t, task) in done_keys:
                continue
            if task in ELIG:
                el = ELIG[task]
                rtk, rows_k, Xk = rt[el[rt]], {h: rows_of[h][el[rows_of[h]]] for h in pool}, XDIS
            else:
                rtk, rows_k, Xk = rt, rows_of, X24
            y, yt = Y[task], Y[task][rtk]
            row = dict(target=t, task=task, sample=args.sample, stays=len(rtk), events=int(yt.sum()), pool=len(pool))
            if len(yt) == 0 or yt.min() == yt.max():
                rows.append({**row, "skipped": "no events or no non-events"})
                continue
            rng = np.random.default_rng([seed, SEED_LOOP, scode, ti, int(t)])
            rand = [rng.choice(pool, K, replace=False) for _ in range(N_RAND)]
            jobs = training_rows(sets, rand, rows_k)
            fits = Parallel(n_jobs=args.jobs, batch_size=8)(delayed(fit_one)(Xk, y, r, Xk[rtk]) for _, r in jobs)
            ok = [i for i, f in enumerate(fits) if f is not None]
            arms = [jobs[i][0] for i in ok]
            P = np.vstack([fits[i] for i in ok])
            point, rmean, rauc, draws, auc0, table = score_target(arms, P, yt, N_BOOT["eicu"], rng)
            dd = out_dir / f"draws_{args.sample}"
            dd.mkdir(exist_ok=True)
            table.to_parquet(dd / f"{t}_{task}.parquet", index=False)
            sa = out_dir / f"set_aurocs_{args.sample}.csv"
            pd.DataFrame(dict(target=t, task=task, set=arms, auroc=auc0, train_stays=[len(jobs[i][1]) for i in ok])).to_csv(
                sa, mode="a", header=not sa.exists(), index=False, float_format="%.6f")
            row.update(random_auc=rmean, random_sd=rauc.std(), random_sets=len(rauc))
            for a in point:
                row.update({f"{a}_auc": point[a], f"{a}_gain": point[a] - rmean, f"{a}_se": draws[a].std(ddof=1),
                            f"{a}_hospitals": ";".join(map(str, sets[a]))})
            rows.append(row)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(out, index=False, float_format="%.6f")
        print(f"target {t} done ({done.target.nunique()}/{len(members)})", flush=True)


def mimic_outcome(task, m, M):
    """Outcome for the MIMIC-IV stays, in the row order of m."""
    if task == "death":
        q = (f"SELECT i.stay_id, a.hospital_expire_flag AS v "
             f"FROM '{M}/icu/icustays.parquet' i JOIN '{M}/hosp/admissions.parquet' a USING (hadm_id)")
        v = m[["stay_id"]].merge(duckdb.execute(q).df(), on="stay_id", how="left").v
        assert v.notna().all()
        return v.to_numpy(int)
    if task in ("los_gt7d", "los_gt5d"):
        q, lim = f"SELECT stay_id, los AS v FROM '{M}/icu/icustays.parquet'", int(task[6])
    else:
        q = (f"SELECT i.stay_id, date_diff('second', a.admittime, a.dischtime) / 86400.0 AS v "
             f"FROM '{M}/icu/icustays.parquet' i JOIN '{M}/hosp/admissions.parquet' a USING (hadm_id)")
        lim = 14
    v = m[["stay_id"]].merge(duckdb.execute(q).df(), on="stay_id", how="left").v
    assert v.notna().all()
    return (v > lim).to_numpy(int)


def mimic_run(args, on_predictions=None):
    """MIMIC-IV as the target. The models for the 24-hour outcomes use the patient covariates. The readmission
    models add the four medication flags and log ICU length of stay. MIMIC-IV diagnosis codes and past history have
    no times, so the other flags are not model inputs here. With on_predictions, every outcome's predictions are
    passed to that function and nothing is written."""
    cfg, st, res, rowlevel = setup(args.config)
    tag = f"_{args.measure}" + ("_with_medication" if args.sample == "with_medication" else "")
    out_dir = run_folder(res, args)
    study = pd.read_csv(res / "study_hospitals.csv")
    e, XM, Y, rows_of, V, no_med = load_eicu(cfg, rowlevel)
    M = cfg["paths"]["mimic"]
    seed = int(st["seed"])
    m = pd.read_parquet(rowlevel / "mimic_m1_features.parquet")
    mf = pd.read_parquet(rowlevel / "mimic_flags.parquet")
    mh = pd.read_parquet(rowlevel / "mimic_history_flags.parquet")
    dm = [f for f in FLAGS if not f.endswith("_H")]
    hf = [f for f in FLAGS if f.endswith("_H")]
    m = m.merge(mf[["stay_id"] + dm], on="stay_id", how="left").merge(mh[["stay_id"] + hf], on="stay_id", how="left")
    m[FLAGS] = m[FLAGS].fillna(0).astype(float)
    flagsM = mf[["stay_id"] + dm].merge(mh[["stay_id"] + hf], on="stay_id")
    if args.separate_stays:
        ids = np.sort(mf.stay_id.to_numpy())
        ref_ids = set(ids[np.random.default_rng(seed + SEED_HALVES + 1000 * args.split).integers(0, 2, len(ids)) == 0])
        XMm_ref = m.loc[m.stay_id.isin(ref_ids), design_columns()].to_numpy(float)
        m = m[~m.stay_id.isin(ref_ids)].reset_index(drop=True)
        flagsM = flagsM[flagsM.stay_id.isin(ref_ids)]
        print(f"MIMIC-IV: DAS from {len(ref_ids):,} stays, evaluation on {len(m):,} other stays", flush=True)
    XMm = m[design_columns()].to_numpy(float)
    flagsM = flagsM.assign(hospitalid=-1)
    tvec = {}
    for cond in CONDITIONS:
        cnt = s02.hospital_counts(flagsM, s02.lobe_codes(flagsM, cond, ("D", "H", "M")), 7)
        tvec[cond] = (cnt.iloc[0] / cnt.iloc[0].sum()).to_numpy(float)
    if args.sample == "with_medication":
        study = study[~study.no_medication]
    das_ok = set().union(*[set(V[c].index) for c in CONDITIONS])
    pool = np.array([h for h in study.hospitalid.to_numpy() if h in das_ok])
    q = duckdb.execute(f"""SELECT i.stay_id, i.outtime, i.los, a.deathtime,
                                  EXISTS (SELECT 1 FROM '{M}/icu/icustays.parquet' j
                                          WHERE j.hadm_id = i.hadm_id AND j.intime > i.outtime AND EXISTS (
                                              SELECT 1 FROM '{M}/hosp/transfers.parquet' t   -- a stay outside the ICU, other than the recovery room or discharge lounge, between the two ICU stays
                                              WHERE t.hadm_id = i.hadm_id AND t.intime >= i.outtime - INTERVAL 1 MINUTE AND t.intime < j.intime
                                                AND t.eventtype <> 'discharge' AND t.careunit IS NOT NULL AND t.careunit NOT IN ('PACU', 'Discharge Lounge'))) AS readmit
                           FROM '{M}/icu/icustays.parquet' i JOIN '{M}/hosp/admissions.parquet' a USING (hadm_id)""").df()
    q = m[["stay_id"]].merge(q, on="stay_id", how="left")
    assert q.los.notna().all()
    elig_m = (q.deathtime.isna() | (q.deathtime > q.outtime)).to_numpy()   # alive at ICU discharge
    readmit_m = q.readmit.to_numpy(int)
    med = [f for f in FLAGS if f.endswith("_M")]
    XD, XDm = discharge_inputs(XM, e, med, e.los_d), discharge_inputs(XMm, m, med, q.los)
    ang = das_rankings(V, tvec, pool)
    cs = Parallel(n_jobs=args.jobs, batch_size=4)(delayed(membership_c)(XM[rows_of[h]], XMm_ref if args.separate_stays else XMm, seed + 7 + int(h))
                                                  for h in pool)
    memb = pd.Series(cs, index=pool)
    if on_predictions is None:
        pd.DataFrame({"hospitalid": pool, "membership_c": cs, **{f"das_{k}": ang[k].reindex(pool).values for k in ang}}).round(5) \
            .to_csv(out_dir / f"mimic_relatedness{tag}.csv", index=False)
    sets = make_sets({args.measure: ang[args.measure]}, memb)
    out = []
    for ti, task in enumerate(TASKS):
        rng = np.random.default_rng([seed, SEED_MIMIC, ti])
        if task in ELIG:
            el = ELIG[task]
            y, ym = Y[task], readmit_m[elig_m]
            rows_k, Xk, Xmk = {h: rows_of[h][el[rows_of[h]]] for h in pool}, XD, XDm[elig_m]
        else:
            y, ym = Y[task], mimic_outcome(MIMIC_TASK[task], m, M)
            rows_k, Xk, Xmk = rows_of, XM, XMm
        rand = [rng.choice(pool, K, replace=False) for _ in range(N_RAND)]
        jobs = training_rows(sets, rand, rows_k)
        fits = Parallel(n_jobs=args.jobs, batch_size=8)(delayed(fit_one)(Xk, y, r, Xmk) for _, r in jobs)
        ok = [i for i, f in enumerate(fits) if f is not None]
        arms = [jobs[i][0] for i in ok]
        P = np.vstack([fits[i] for i in ok])
        if on_predictions is not None:
            on_predictions(task, ti, arms, P, ym, seed)
            continue
        point, rmean, rauc, draws, auc0, table = score_target(arms, P, ym, N_BOOT["mimic"], rng)
        dd = out_dir / f"draws_mimic{tag}"
        dd.mkdir(exist_ok=True)
        table.to_parquet(dd / f"{task}.parquet", index=False)
        sa = out_dir / f"set_aurocs_mimic{tag}.csv"
        pd.DataFrame(dict(task=task, set=arms, auroc=auc0, train_stays=[len(jobs[i][1]) for i in ok])).to_csv(
            sa, mode="a", header=not sa.exists(), index=False, float_format="%.6f")
        for a in point:
            out.append(dict(task=task, arm=a, auroc=point[a], random_mean=rmean, random_sd=rauc.std(),
                            gain=point[a] - rmean, lo=np.percentile(draws[a], 2.5), hi=np.percentile(draws[a], 97.5),
                            stays=len(ym), events=int(ym.sum()), hospitals=";".join(map(str, sets[a]))))
        for name in [a[5:] for a in point if a.startswith("near_")]:   # nearest minus farthest, paired within each draw
            na, fa = f"near_{name}", f"far_{name}"
            if fa in point:
                d = draws[na] - draws[fa]
                out.append(dict(task=task, arm=f"diff_{name}", gain=point[na] - point[fa], lo=np.percentile(d, 2.5),
                                hi=np.percentile(d, 97.5), random_mean=rmean, stays=len(ym), events=int(ym.sum())))
        print(pd.DataFrame(out)[lambda x: x.task == task].drop(columns="hospitals").round(4).to_string(index=False), flush=True)
    if on_predictions is None:
        pd.DataFrame(out).to_csv(out_dir / f"mimic{tag}.csv", index=False, float_format="%.6f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["hospitals", "loop", "mimic"])
    ap.add_argument("--config", default="configs/external.yaml")
    ap.add_argument("--sample", choices=["all", "with_medication"], default="all")
    ap.add_argument("--measure", choices=["mean"] + CONDITIONS, default="mean", help="mimic: the DAS ranking measure")
    ap.add_argument("--separate-stays", action="store_true",
                    help="the target's DAS and membership reference from a random half of its stays, evaluation on the other half")
    ap.add_argument("--split", type=int, default=0, help="with --separate-stays: which random halves (0 to 4)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    {"hospitals": cmd_hospitals, "loop": cmd_loop, "mimic": mimic_run}[args.step](args)


if __name__ == "__main__":
    main()
