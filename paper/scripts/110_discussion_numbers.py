#!/usr/bin/env python
"""Counts quoted in the Discussion and Limitations: study hospitals with no or few ICU readmissions, and
model-eligible stays whose hospital stay had already passed 14 days at 24 hours after ICU admission."""
import os
from pathlib import Path

import duckdb
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load(open(HERE / os.environ.get("EHRDOC_CONFIG", "configs/external_v7.yaml")))
E, M, RL, R = cfg["paths"]["eicu"], cfg["paths"]["mimic"], Path(cfg["paths"]["rowlevel"]), HERE / cfg["paths"]["results"]
study = pd.read_csv(R / "study_hospitals.csv")
e = pd.read_parquet(RL / "eicu_m1_features.parquet")[["patientunitstayid", "hospitalid"]]
e = e[e.hospitalid.isin(study.hospitalid)]
x = e.merge(pd.read_parquet(RL / "eicu_icu_episode.parquet"), on="patientunitstayid")
readmissions = x[x.episode_alive].groupby("hospitalid").readmit_after.sum()
duckdb.register("ec", e)
pre = duckdb.execute(f"SELECT -p.hospitaladmitoffset / 1440.0 AS pre FROM ec JOIN '{E}/patient.parquet' p USING (patientunitstayid)").df().pre
m = pd.read_parquet(RL / "mimic_m1_features.parquet")[["stay_id"]]
q = m.merge(duckdb.execute(f"""SELECT i.stay_id, date_diff('second', a.admittime, i.intime) / 86400.0 pre
                               FROM '{M}/icu/icustays.parquet' i JOIN '{M}/hosp/admissions.parquet' a USING (hadm_id)""").df(), on="stay_id")
rows = dict(study_hospitals=len(study), hospitals_no_readmission=int((readmissions == 0).sum()),
            hospitals_under5_readmission=int((readmissions < 5).sum()), eicu_modeled=len(e),
            eicu_hosp14_at_24h=int((pre > 13).sum()), mimic_modeled=len(q), mimic_hosp14_at_24h=int((q.pre > 13).sum()))
print(rows)
pd.DataFrame([rows]).to_csv(R / "discussion_numbers.csv", index=False)
