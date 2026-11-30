# Replicating the paper

Code, configuration and pooled results behind *Site-Level EHR Documentation Variation Impacts Model Inference and
Generalizability in Multi-Center Research*. The `das` package in `src/` holds the DAS method itself. This folder holds
the study pipeline that applied it to eICU and MIMIC-IV.

## Data

The analyses use the eICU Collaborative Research Database v2.0, MIMIC-IV v2.2 and MIMIC-IV-Note v2.2. All three are
available to credentialed users at https://physionet.org. No patient-level or hospital-level data are in this
repository. The scripts write stay-level files to the `rowlevel` folder named in `configs/external_v7.yaml`, and
results to `results_v7/`. Several of those results have a row per hospital. Keep both folders private.

## Setup

1. Convert the three datasets to parquet and set the `/path/to/` entries in `configs/external_v7.yaml`, `configs/external.yaml` and `configs/definitions_v7.yaml` (the first two differ only in the term-list file they name).
2. Run every command from this folder with the run configuration set:

```bash
export EHRDOC_CONFIG=configs/external_v7.yaml
pip install duckdb pandas pyarrow pyyaml scikit-learn joblib scipy
```

## Study design in brief

The study hospitals are the 150 eICU hospitals with at least 100 model-eligible ICU stays and a DAS. A condition's
DAS needs at least 30 stays with evidence of the condition (`das.min_records_per_hospital` in the configuration). Of
the 150 hospitals, 127 have medication records and 23 have none.

Site selection leaves one hospital out. Each hospital is the target once, and the other 149 are its candidates (126
among the 127). Candidates are ranked by mean DAS, by each condition's DAS, and by a case-mix membership model. For
each ranking, the 10 nearest and the 10 farthest hospitals each train one model on all their model-eligible ICU stays.
The reference is 200 random sets of 10 hospitals per target. ΔAUROC is a set's AUROC minus the mean AUROC of the 200
random sets. MIMIC-IV is one external target with the same candidates.

## Order of the steps

| Step | Script | Output used in the paper |
|---|---|---|
| Cohort and stay-level evidence | `01_build_flags.py`, `46_flags_24h.py` (evidence recorded by 24 hours), `02_das_external.py` (MIMIC-IV reference sample), `08_extract_history.py` (MIMIC-IV past history) | cohort (Supplementary Figure S1) |
| Condition definitions | `68_eicu_hicl_list.py`, `80_dx_codes_first.py`, `76_build_flags_v7.py` with `configs/definitions_v7.yaml` | evidence flags (Supplementary Data) |
| Severity score and model inputs | `81_apache_from_inputs.py`, `09_apache_features.py` | APACHE IVa, official or rebuilt |
| ICU episode | `99_eicu_icu_episode.py` | outcome definitions |
| Study hospitals | `38_iecv.py hospitals` | the 150 study hospitals |
| Documentation variation and outcome models | `87_mimic_relatedness_v7.py`, `40_das_variation.py`, `60_das_pair_quantiles.py`, `43_partA_effects.py`, `51_partA_readmission.py`, `45_flow_counts.py`, `41_table1.py`, `42_venn_data.py` | Figures 1 and 2, Tables 1 to 3, Supplementary Figure S1, Supplementary Tables S1 to S3 |
| Site selection in eICU | `38_iecv.py loop` | Figures 3 and 5, Supplementary Figures S2 and S3, Supplementary Tables S4, S5, S7 and S9 |
| Site selection in MIMIC-IV | `38_iecv.py mimic` | Figure 4, Supplementary Tables S7 and S8 |
| Best and worst random sets | `49_best_worst_random_sets.py`, `59_best_worst_random_sets_mimic.py` | Figures 3 and 4, Table 4 |
| Separate stays | `38_iecv.py loop --separate-stays`, `38_iecv.py mimic --separate-stays` | Supplementary Table S6 |
| Pooling | `pool_gains.py` | every pooled site-selection result |
| Other checks | `62_chance_beyond_noise.py`, `64_das_all_vs_modeled_stays.py`, `65_das_with_dropped_hospitals.py`, `110_discussion_numbers.py` | Supplementary Methods, Limitations |

The site-selection commands, in order:

```bash
python scripts/38_iecv.py hospitals

# leave one hospital out in eICU: all 150 hospitals, then the 127 with medication records
python scripts/38_iecv.py loop
python scripts/38_iecv.py loop --sample with_medication

# MIMIC-IV as the target: mean DAS with both candidate pools, then each condition's DAS
python scripts/38_iecv.py mimic
python scripts/38_iecv.py mimic --sample with_medication
for m in diabetes hypertension chf af; do python scripts/38_iecv.py mimic --measure $m; done

# best and worst random sets
python scripts/49_best_worst_random_sets.py
python scripts/49_best_worst_random_sets.py --sample with_medication
python scripts/59_best_worst_random_sets_mimic.py
python scripts/59_best_worst_random_sets_mimic.py --sample with_medication

# separate stays: DAS on one half of the target's stays, evaluation on the other (eICU 5 splits, MIMIC-IV 1 split)
for k in 0 1 2 3 4; do python scripts/38_iecv.py loop --separate-stays --split $k; done
python scripts/38_iecv.py mimic --separate-stays

# pooled tables
python scripts/pool_gains.py
```

`38_iecv.py loop` and `49_best_worst_random_sets.py` resume from their output if stopped. Every step takes
`--jobs` for the number of parallel workers.

How the site-selection results are computed:

- Bootstrap: 1,000 resamples of each eICU target's ICU stays within outcome class, with the 200 random sets resampled in each draw. Paired differences (nearest minus farthest, and nearest by mean DAS minus nearest by membership) are computed within each draw. MIMIC-IV has 2,000 resamples and percentile 95% CIs.
- Pooling across eICU targets: random-effects meta-analysis (REML, Hartung-Knapp) over targets with at least 10 events. Sensitivity analyses use targets with at least 20 events, and all targets.
- Best and worst random sets: each target's ICU stays are split 50/50 within outcome class. Of the 200 random sets, the two with the highest and lowest AUROC on one half are tested on the other half, against the mean of the random sets on that half.
- Bands of 10: by mean DAS, consecutive bands of 10 candidates (band 1 is the 10 nearest), ending with the farthest 10. The trend is a precision-weighted least-squares slope of ΔAUROC on band position within each target, pooled across targets and given per 100 places further in rank.

The documentation scripts run in the order of the table, after `38_iecv.py hospitals`. `87_mimic_relatedness_v7.py`
comes first, then `40_das_variation.py`. The next three scripts read its output.

`check_das_against_paper.py` recomputes the DAS distribution with the `das` package from the stay-level flags, for
comparison with Supplementary Table S1.

`68_eicu_hicl_list.py` and `76_build_flags_v7.py` can also build the flags under another medication list
(`EHRDOC_VARIANT`, `configs/definitions_v7_variants.yaml`). The paper does not use that option.

## Results

`results/` holds the pooled and summary results behind the paper's tables and figures, as CSV. No file lists
hospital identifiers, and no file has a row per hospital. The site-selection files are the output of `pool_gains.py`
(`results_v7/pooled/`), under the same names. The other files are the summary outputs of the documentation scripts
(`partA_*.csv`, `paper_table1.csv`, `cohort_flow_eicu.csv`) under descriptive names.

Shared columns: `sample` is `all` (150 hospitals) or `with_medication` (127). `task` is the outcome: `mortality`
(in-hospital death), `A7_los_gt5d` and `A3_los_gt7d` (ICU stay over 5 and 7 days), `A6_hospital_los_gt14d` (hospital
stay over 14 days), `icu_readmit` (ICU readmission). `arm` is the training set: `near_<ranking>` and `far_<ranking>`
(10 nearest and farthest by `mean` DAS, a condition's DAS, or `membership`), `diff_<ranking>` (nearest minus
farthest), `diff_das_vs_membership` (nearest by mean DAS minus nearest by membership), `band02` and up (bands of 10
by mean DAS after the 10 nearest; the highest band also holds the remainder), `set_best` and `set_worst` (best and
worst random sets). `lo` and `hi` are 95% CI bounds.

| File | Content and columns |
|---|---|
| `cohort_flow_eicu.csv` | Cohort flow: `step`, `stays`, `hospitals`. |
| `table1_hospitals_and_stays.csv` | Table 1: `Characteristic`, `All hospitals`, `Medication records`, `No medication records`. |
| `events_per_hospital_summary.csv` | Events per study hospital: `task`, `hospitals`, `median`, `q25`, `q75`, `min`, `under_5` to `under_50` (hospitals below that many events), `median_rate`. |
| `documentation_variation_by_measure.csv` | Between-hospital DAS: `sample`, `measure`, `hospitals`, `pairs`, `das_median`, `das_q25`, `das_q75`, `das_mean`, `noise_mean`, `excess_over_noise`, `share_pairs_beyond_noise`. |
| `mantel_between_conditions.csv` | Agreement between conditions' DAS: `sample`, `pair`, `hospitals`, `spearman`, `p`. |
| `permanova_hospital_characteristics.csv` | DAS against hospital characteristics: `sample`, `measure`, `role`, `variable`, `n`, `df`, `R2`, `F`, `p`. |
| `permdisp_hospital_characteristics.csv` | Dispersion by group: `sample`, `measure`, `role`, `variable`, `n`, `groups`, `F`, `p`, then one `disp_<group>` column per group. |
| `outcome_models_variance_explained.csv` | Outcome mixed models: `sample`, `task`, `population`, `stays`, `events`, `hospitals`, `model`, `added`, `sd`, `var`, `share_explained`, `loglik`, `lrt_chi2`, `lrt_df`, `lrt_p`, `converged`, `max_grad`. |
| `outcome_models_median_odds_ratio.csv` | Median odds ratios: `sample`, `population`, `task`, `model`, `hospitals`, `sd`, `sd_lo`, `sd_hi`, `mor`, `mor_lo`, `mor_hi`, `converged`. |
| `intercept_mantel.csv` | Hospital intercepts against mean DAS: `sample`, `task`, `population`, `hospitals`, `spearman`, `p`. |
| `no_medication_hospitals_odds_ratio.csv` | Hospitals with no medication records: `task`, `model`, `hospitals`, `no_med_hospitals`, `beta`, `se`, `odds_ratio`, `lo`, `hi`, `p`, `sd`, `converged`. |
| `site_selection_pooled_eicu.csv` | Pooled ΔAUROC in eICU: `sample`, `analysis` (`main`, `ge20_events`, `all_targets`), `task`, `arm`, `k` (targets pooled), `pooled_gain`, `lo`, `hi`, `pi_lo`, `pi_hi` (prediction interval), `share_positive`. |
| `site_selection_mimic.csv` | ΔAUROC in MIMIC-IV: `sample` (candidate pool), `task`, `arm`, `gain`, `se`, `lo`, `hi`. |
| `best_worst_random_sets_pooled_eicu.csv` | Best and worst random sets in eICU, same columns as `site_selection_pooled_eicu.csv`. |
| `best_worst_random_sets_mimic.csv` | Best and worst random sets in MIMIC-IV, same columns as `site_selection_mimic.csv`. |
| `bands_of_10_trend.csv` | Trend across bands of 10: `outcome` (`average` of the five outcomes, or one outcome), `sample`, `slope_per_100_ranks`, `lo`, `hi`, `k`. |
| `separate_stays_eicu.csv` | Separate stays in eICU, all 150 hospitals: `analysis` (`main`, `all_targets`), `task`, `arm`, `hospitals`, `pooled_gain`, `lo`, `hi`, `share_positive`. |
| `separate_stays_mimic.csv` | Separate stays in MIMIC-IV, 150 candidates: `task`, `arm`, `auroc`, `random_mean`, `gain`, `lo`, `hi`, `stays`, `events`. |
