import numpy as np
import pandas as pd

from .analysis_a16 import BAND, CELL, P1_MIN, P2_MAX, P3_MIN, band_diff, boot_mean, diff_strata, informative

SEED17 = 20261282
VARIANTS = ("K3", "wide", "equal", "spread")
SIZES = (7, 9)
MOSTLY_MIN = 6


def family_stats(d: pd.DataFrame) -> dict:
    inf = informative(d)
    if len(inf) == 0:
        return dict(undefined=True)
    m, lo, hi = boot_mean(diff_strata(inf, "U_CEPS", "U_CEP"), seed=SEED17)
    m2, lo2, hi2 = boot_mean(diff_strata(inf, "U_RU_CEP", "U_CEPS"), seed=SEED17)
    adequacy = "ADEQUATE" if hi2 <= P2_MAX else ("ROLLOUT-WORTH" if lo2 >= P2_MAX else "INCONCLUSIVE")
    return dict(undefined=False, instances=len(inf), cells=len(inf.groupby(CELL)), gain=m, gain_lo=lo, gain_hi=hi, p1=bool(lo >= P1_MIN),
                ru_gap=m2, ru_gap_lo=lo2, ru_gap_hi=hi2, adequacy=adequacy)


def claims17(df: pd.DataFrame, sizes_by_family: dict) -> dict:
    out, parts = {}, []
    for f in ("base",) + VARIANTS:
        for n in sizes_by_family.get(f, SIZES):
            d = df[(df["group"] == f) & (df["n"] == n)]
            out[(f, n)] = family_stats(d) if len(d) else dict(undefined=True)
            if f in VARIANTS and not out[(f, n)]["undefined"]:
                inf = informative(d)
                for _, g in inf.groupby(CELL):
                    tau = g["tau"].to_numpy()
                    parts.append(((g["U_CEPS"] - g["U_CEP"]).to_numpy(), (tau >= BAND[0]) & (tau <= BAND[1])))
    if parts:
        pt, lo = band_diff(parts, seed=SEED17)
        p3 = dict(diff=pt, lo5=lo, holds=bool(lo >= P3_MIN))
    else:
        p3 = dict(holds=False, undefined=True)
    keys = [(f, n) for f in VARIANTS for n in sizes_by_family.get(f, SIZES)]
    if any(out[k]["undefined"] for k in keys):
        label = "NO OUTCOME"
    else:
        holds = sum(bool(out[k]["p1"]) for k in keys)
        label = "ROBUST" if holds == len(keys) else ("MOSTLY" if holds >= MOSTLY_MIN else "NOT ROBUST")
    return dict(families=out, P3_pooled=p3, label=label, n_statements=len(keys))
