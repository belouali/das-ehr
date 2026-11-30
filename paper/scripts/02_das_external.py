#!/usr/bin/env python

"""DAS helpers: Venn lobe codes, lobe counts per hospital and angles between documentation vectors.

Run as a script, it draws the MIMIC-IV reference sample: a hashed share of patients within each admission-year group
(split.reference_fraction in the configuration). 08_extract_history.py takes the notes for the review of the
past-history extraction from this sample. Writes <rowlevel>/mimic_split.parquet.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SHORT = {"D": "D", "H": "H", "M": "M"}


def lobe_codes(df: pd.DataFrame, cond: str, srcs: tuple) -> np.ndarray:
    """Lobe index per row in the manuscript order (all sources first, single sources last); -1 = no evidence.

    The binary code reads the sources left to right; lobe index = 2^n - 1 - code,
    which gives D∩X∩M, D∩X, D∩M, D only, X∩M, X only, M only for three sources.
    """
    code = np.zeros(len(df), dtype=int)
    for s in srcs:
        code = code * 2 + df[f"{cond}_{s}"].to_numpy(bool)
    return np.where(code > 0, (2 ** len(srcs) - 1) - code, -1)


def lobe_labels(srcs: tuple) -> list[str]:
    n, short = len(srcs), [SHORT[s] for s in srcs]
    out = []
    for i in range(2 ** n - 1):
        code = 2 ** n - 1 - i
        on = [short[j] for j in range(n) if (code >> (n - 1 - j)) & 1]
        out.append("∩".join(on) if len(on) > 1 else f"{on[0]} only")
    return out


def angles(vectors: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Angular separation in degrees between each row of vectors and ref."""
    num = vectors @ ref
    den = np.linalg.norm(vectors, axis=1) * np.linalg.norm(ref)
    cos = np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 0), -1, 1)
    return np.degrees(np.arccos(cos))


def pairwise_angles(v: np.ndarray) -> np.ndarray:
    u = v / np.linalg.norm(v, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(u @ u.T, -1, 1)))


def split_mimic(m: pd.DataFrame, frac: float, salt: str) -> pd.Series:
    """Reference membership by hashed subject_id, taken within each anchor_year_group."""
    h = m["subject_id"].map(lambda s: int(hashlib.md5(f"{salt}:{s}".encode()).hexdigest()[:12], 16))
    rank = h.groupby(m["anchor_year_group"]).rank(pct=True, method="first")
    return rank <= frac


def hospital_counts(e: pd.DataFrame, codes: np.ndarray, n_lobes: int) -> pd.DataFrame:
    keep = codes >= 0
    c = pd.crosstab(e.loc[keep, "hospitalid"], codes[keep])
    return c.reindex(columns=range(n_lobes), fill_value=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/external.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(Path(args.config).resolve()))
    rowlevel = Path(cfg["paths"]["rowlevel"])
    m = pd.read_parquet(rowlevel / "mimic_flags.parquet")
    m["reference"] = split_mimic(m, cfg["split"]["reference_fraction"], cfg["split"]["salt"])
    m[["subject_id", "stay_id", "anchor_year_group", "reference"]].to_parquet(rowlevel / "mimic_split.parquet", index=False)
    print(m.groupby("anchor_year_group")["reference"].agg(["size", "sum"])
          .rename(columns={"size": "stays", "sum": "reference"}).to_string())


if __name__ == "__main__":
    main()
