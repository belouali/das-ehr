#!/usr/bin/env python
"""Pooled site-selection results: the tables behind Figures 3 to 5, Table 4 and Supplementary Tables S4 to S9.

Reads the files that 38_iecv.py, 49_best_worst_random_sets.py and 59_best_worst_random_sets_mimic.py wrote to
<results>/site_selection. For a set of 10 training hospitals, the gain (ΔAUROC) is its AUROC at the target minus the
mean AUROC of the 200 random sets at the same target. The saved bootstrap draws hold both terms, so the gain is
recomputed in every draw. Paired differences are taken within each draw: nearest minus farthest for every ranking,
and nearest by mean DAS minus nearest by the membership model.

  eICU      per target: estimate, bootstrap standard error. Targets are pooled by random-effects meta-analysis (REML,
            Hartung-Knapp 95% CI, prediction interval) over targets with at least 10 events (main), at least 20
            events, and all targets.
  MIMIC-IV  one target: estimate and percentile 95% CI over the draws.
  bands     trend across bands of 10 by mean DAS: a precision-weighted least-squares slope of gain on band position
            within each target, pooled across targets, per 100 places further in rank.
  separate stays  DAS from one half of each target's stays and evaluation on the other half, averaged over five
            random splits per target and pooled.

Writes to <results>/pooled: site_selection_pooled_eicu.csv, site_selection_mimic.csv,
best_worst_random_sets_pooled_eicu.csv, best_worst_random_sets_mimic.csv, bands_of_10_trend.csv,
separate_stays_eicu.csv, separate_stays_mimic.csv and events_per_hospital_summary.csv. These files have no row per
hospital. The per-target gains go to <results>/site_selection/target_gains.csv and stay private.

Usage (from paper/): python scripts/pool_gains.py [--run <folder>] [--out <folder>]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
SAMPLES = ["all", "with_medication"]
TASKS = ["mortality", "A7_los_gt5d", "A3_los_gt7d", "A6_hospital_los_gt14d", "icu_readmit"]
MEASURES = ["mean", "diabetes", "hypertension", "chf", "af"]
ANALYSES = [("main", 10), ("ge20_events", 20), ("all_targets", 0)]   # minimum events at the target
BEST_WORST_ARMS = ["set_best", "set_worst", "near_mean", "near_membership"]
SEPARATE_ARMS = ["near_mean", "far_mean", "near_membership"]
N_SPLITS = 5
EVENT_CUTS = [5, 10, 20, 30, 50]


def reml(y, v):
    """Random-effects meta-analysis: REML between-target variance, Hartung-Knapp CI and prediction interval."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    k = len(y)
    w = 1 / v
    mu = (w * y).sum() / w.sum()
    Q = (w * (y - mu) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    for _ in range(500):
        w = 1 / (v + tau2)
        mu = (w * y).sum() / w.sum()
        new = max(0.0, ((w ** 2) * ((y - mu) ** 2 - v)).sum() / (w ** 2).sum() + 1 / w.sum())
        if abs(new - tau2) < 1e-12:
            tau2 = new
            break
        tau2 = new
    w = 1 / (v + tau2)
    mu = (w * y).sum() / w.sum()
    se = np.sqrt(max((w * (y - mu) ** 2).sum() / (k - 1), 1e-300) / w.sum())
    tq = stats.t.ppf(0.975, k - 1)
    se_pi = np.sqrt(tau2 + 1 / w.sum())
    tp = stats.t.ppf(0.975, k - 2) if k > 2 else np.nan
    return dict(k=k, pooled_gain=mu, lo=mu - tq * se, hi=mu + tq * se, pi_lo=mu - tp * se_pi, pi_hi=mu + tp * se_pi,
                share_positive=(y > 0).mean())


def gains(dr):
    """Gain of every set in one draws table (row -1 is the estimate, rows 0 and up are the bootstrap draws)."""
    arms = [c[4:] for c in dr.columns if c.startswith("auc_")]
    pt, bt = dr[dr.draw == -1].iloc[0], dr[dr.draw >= 0]
    out, draws = {}, {}
    for a in arms:
        g = (bt[f"auc_{a}"] - bt.rmean).to_numpy(float)
        draws[a] = g
        out[a] = dict(gain=pt[f"auc_{a}"] - pt.rmean, se=g.std(ddof=1), lo=np.percentile(g, 2.5), hi=np.percentile(g, 97.5))
    pairs = [("diff_" + a[5:], a, "far_" + a[5:]) for a in arms if a.startswith("near_")]
    pairs.append(("diff_das_vs_membership", "near_mean", "near_membership"))
    for name, a, b in pairs:
        if a in draws and b in draws:
            d = draws[a] - draws[b]
            out[name] = dict(gain=out[a]["gain"] - out[b]["gain"], se=d.std(ddof=1), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5))
    return out


def eicu_targets(run, stem, sample):
    """Per-target gains from <stem>draws_<sample>/<target>_<task>.parquet, with the target's events."""
    folder, tfile = run / f"{stem}draws_{sample}", run / f"{stem}targets_{sample}.csv"
    if not folder.exists():
        return pd.DataFrame()
    tg = pd.read_csv(tfile).set_index(["target", "task"])
    rows = []
    for f in sorted(folder.glob("*.parquet")):
        target, task = f.stem.split("_", 1)
        key = (int(target), task)
        events = int(tg.events[key]) if key in tg.index and pd.notna(tg.events[key]) else np.nan
        pool = int(tg["pool"][key]) if key in tg.index else np.nan
        for arm, v in gains(pd.read_parquet(f)).items():
            rows.append(dict(sample=sample, task=task, target=int(target), events=events, candidates=pool, arm=arm, **v))
    return pd.DataFrame(rows)


def pool_targets(T):
    """Pool the per-target gains by sample, minimum events, outcome and set."""
    out = []
    for sample, s in T.groupby("sample", sort=False):
        for analysis, min_events in ANALYSES:
            for (task, arm), d in s[s.events >= min_events].groupby(["task", "arm"]):
                d = d[d.se > 0]
                if len(d) >= 3:
                    out.append(dict(sample=sample, analysis=analysis, task=task, arm=arm, **reml(d.gain, d.se ** 2)))
    return pd.DataFrame(out)


def mimic_rows(run, stem):
    """MIMIC-IV gains for both candidate pools. Condition rankings keep their own nearest, farthest and difference."""
    rows = []
    for sample in SAMPLES:
        tag = "" if sample == "all" else "_with_medication"
        if stem:   # best and worst random sets: one file, draws of every outcome
            f = run / f"{stem}draws_mimic{tag}.parquet"
            if not f.exists():
                continue
            dall = pd.read_parquet(f)
            for task, dr in dall.groupby("task", sort=False):
                rows += [dict(sample=sample, task=task, arm=a, **v) for a, v in gains(dr.drop(columns="task")).items()]
            continue
        for m in MEASURES:
            folder = run / f"draws_mimic_{m}{tag}"
            for task in (TASKS if folder.exists() else []):
                g = gains(pd.read_parquet(folder / f"{task}.parquet"))
                rows += [dict(sample=sample, task=task, arm=a, **v) for a, v in g.items() if m == "mean" or a.endswith(f"_{m}")]
    return pd.DataFrame(rows)


def band_table(d):
    """Sets in rank order by mean DAS: band 1 is the 10 nearest, band k the k-th group of 10. The last band holds
    the remainder of the ranking, so the farthest 10 take its place, at position candidates / 10."""
    d = d[d.arm.str.startswith("band") | d.arm.isin(["near_mean", "far_mean"])].copy()
    d["band"] = d.arm.map(lambda a: 1 if a == "near_mean" else 0 if a == "far_mean" else int(a[4:])).astype(float)
    d = d[d.band != d.band.max()]
    d.loc[d.band == 0, "band"] = d.candidates.max() / 10
    return d


def band_trend(T):
    """Slope of gain on band position within each target, pooled across targets. T: target, band, g, v."""
    T = T[T.v > 0]
    centre, slopes = T.band.mean(), []
    for _, d in T.groupby("target"):
        if d.band.nunique() < 3:
            continue
        w, x, y = 1 / d.v.to_numpy(), d.band.to_numpy() - centre, d.g.to_numpy()
        xw = (w * x).sum() / w.sum()
        sxx = (w * (x - xw) ** 2).sum()
        slopes.append(((w * (x - xw) * y).sum() / sxx, 1 / sxx))
    if len(slopes) < 3:   # too few targets with three band positions
        return dict(slope_per_100_ranks=np.nan, lo=np.nan, hi=np.nan, k=len(slopes))
    b, vb = map(np.array, zip(*slopes))
    r = reml(b, vb)
    return dict(slope_per_100_ranks=10 * r["pooled_gain"], lo=10 * r["lo"], hi=10 * r["hi"], k=r["k"])


def band_trends(T):
    """Trend for the average over the five outcomes and for each outcome, among targets with at least 10 events."""
    out = []
    for sample, s in T[T.events >= 10].groupby("sample", sort=False):
        b = band_table(s)
        avg = b.groupby(["band", "target"]).agg(g=("gain", "mean"), v=("se", lambda x: (x ** 2).sum() / len(x) ** 2)).reset_index()
        out.append(dict(outcome="average", sample=sample, **band_trend(avg)))
        for task in TASKS:
            bt = band_table(s[s.task == task]).rename(columns={"gain": "g"})
            out.append(dict(outcome=task, sample=sample, **band_trend(bt.assign(v=bt.se ** 2))))
    return pd.DataFrame(out)


def separate_stays(run):
    """eICU, all study hospitals: per target, the mean gain over the five splits and the mean of the squared standard
    errors (the splits share the target's stays, so their errors are not averaged down), then pooled."""
    parts = [pd.read_csv(run / f"separate_stays_{k}" / "targets_all.csv").assign(split=k) for k in range(N_SPLITS)
             if (run / f"separate_stays_{k}" / "targets_all.csv").exists()]
    if len(parts) < N_SPLITS:
        return pd.DataFrame()
    df, out = pd.concat(parts), []
    for analysis, min_events in [("main", 10), ("all_targets", 0)]:
        for task, s in df[df.events >= min_events].groupby("task"):
            for a in SEPARATE_ARMS:
                s2 = s[s[f"{a}_gain"].notna() & (s[f"{a}_se"] > 0)].assign(v=lambda x: x[f"{a}_se"] ** 2)
                g = s2.groupby("target").agg(gain=(f"{a}_gain", "mean"), v=("v", "mean"), n=("split", "nunique"))
                g = g[g.n == N_SPLITS]
                r = reml(g.gain, g.v)
                out.append(dict(analysis=analysis, task=task, arm=a, hospitals=r["k"], pooled_gain=r["pooled_gain"],
                                lo=r["lo"], hi=r["hi"], share_positive=r["share_positive"]))
    return pd.DataFrame(out)


def events_summary(run):
    """Distribution of the number of events per study hospital, for each outcome."""
    d = pd.read_csv(run / "targets_all.csv")
    rows = []
    for task in TASKS:
        g = d[d.task == task]
        rows.append(dict(task=task, hospitals=len(g), median=g.events.median(), q25=g.events.quantile(.25),
                         q75=g.events.quantile(.75), min=g.events.min(),
                         **{f"under_{c}": int((g.events < c).sum()) for c in EVENT_CUTS},
                         median_rate=round(float((g.events / g.stays).median()), 3)))
    return pd.DataFrame(rows)


def main():
    cfg = yaml.safe_load(open(HERE.parent / os.environ.get("EHRDOC_CONFIG", "configs/external.yaml")))
    res = HERE.parent / cfg["paths"]["results"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(res / "site_selection"), help="folder with the site-selection outputs")
    ap.add_argument("--out", default=str(res / "pooled"), help="folder for the pooled tables")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save = lambda d, name: d.to_csv(out / name, index=False, float_format="%.6f")

    T = pd.concat([eicu_targets(run, "", s) for s in SAMPLES], ignore_index=True)
    T.to_csv(run / "target_gains.csv", index=False, float_format="%.6f")
    pooled = pool_targets(T)
    save(pooled, "site_selection_pooled_eicu.csv")
    save(band_trends(T), "bands_of_10_trend.csv")
    save(events_summary(run), "events_per_hospital_summary.csv")
    save(mimic_rows(run, ""), "site_selection_mimic.csv")

    B = pd.concat([eicu_targets(run, "best_worst_", s) for s in SAMPLES], ignore_index=True)
    if len(B):
        bp = pool_targets(B)
        save(bp[bp.arm.isin(BEST_WORST_ARMS)], "best_worst_random_sets_pooled_eicu.csv")
    bm = mimic_rows(run, "best_worst_")
    if len(bm):
        save(bm[bm.arm.isin(BEST_WORST_ARMS)], "best_worst_random_sets_mimic.csv")

    ss = separate_stays(run)
    if len(ss):
        save(ss, "separate_stays_eicu.csv")
    f = run / "separate_stays_0" / "mimic_mean.csv"
    if f.exists():
        m = pd.read_csv(f)
        m = m[m.arm.str.match("(near|far|diff)_(mean|membership)$")]
        save(m[["task", "arm", "auroc", "random_mean", "gain", "lo", "hi", "stays", "events"]], "separate_stays_mimic.csv")

    pd.set_option("display.width", 200)
    print(pooled[(pooled.analysis == "main") & pooled.arm.isin(["near_mean", "far_mean", "diff_mean", "near_membership"])]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
