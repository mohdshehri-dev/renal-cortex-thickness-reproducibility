"""
Statistics for the boundary-error -> biometry-error study.

Reads analysis/out/per_image.csv and produces:
  - agreement.csv   : ICC(2,1), Bland-Altman bias/LoA, mean relative abs diff per measurement
  - propagation.csv : transfer-function slope (rel. measurement error per unit boundary ASD) per measurement
  - structure_agreement.csv : Dice/ASD/HD95 per structure (overall)
  - stratified.csv  : Dice per structure by view; relative measurement diff by view / transplant / calibration
  - summary.json    : headline numbers + hypothesis verdicts
"""
import os, json
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "analysis", "out")
df_all = pd.read_csv(os.path.join(OUT, "per_image.csv"))
# PRIMARY cohort = calibrated images only, so every measurement and surface
# distance is in consistent physical units (cm). Uncalibrated images are used
# only for the unit-free relative-difference robustness check (Dice is unit-free).
df = df_all[df_all.calibrated].copy().reset_index(drop=True)

MEAS = ["kidney_length", "cortical_thickness", "paren_thickness",
        "cortex_area", "paren_area", "cec_area", "paren_sinus_ratio"]
# measurement -> structure whose boundary primarily drives it
DRIVER = {"kidney_length": "capsule", "cortical_thickness": "cortex",
          "paren_thickness": "cortex", "cortex_area": "cortex",
          "paren_area": "cortex", "cec_area": "cec",
          "paren_sinus_ratio": "cec"}
STRUCTS = ["capsule", "cortex", "medulla", "cec"]
NICE = {"kidney_length": "Kidney length", "cortical_thickness": "Cortical thickness",
        "paren_thickness": "Parenchymal thickness", "cortex_area": "Cortical area",
        "paren_area": "Parenchymal area", "cec_area": "Renal sinus area",
        "paren_sinus_ratio": "Parenchyma-to-sinus ratio"}


def icc21(v1, v2):
    """ICC(2,1): two-way random, single measures, absolute agreement, with 95% CI.
    Uses pingouin (validated to match a hand-rolled Shrout-Fleiss ICC2 to 1e-16)."""
    import pingouin as pg
    v1, v2 = np.asarray(v1, float), np.asarray(v2, float)
    ok = np.isfinite(v1) & np.isfinite(v2)
    v1, v2 = v1[ok], v2[ok]
    n = len(v1)
    if n < 3:
        return np.nan, np.nan, np.nan, n
    long = pd.DataFrame({"target": list(range(n)) * 2,
                         "rater": ["A"] * n + ["B"] * n,
                         "score": list(v1) + list(v2)})
    r = pg.intraclass_corr(data=long, targets="target", raters="rater", ratings="score")
    row = r.loc[r.Type == "ICC2"].iloc[0]
    lo, hi = row["CI95%"]
    return float(row["ICC"]), float(lo), float(hi), n


def boot_ci(x, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return (np.nan, np.nan)
    vals = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


# ---- 1. Agreement per measurement ----
agr = []
for m in MEAS:
    v1, v2 = df[f"{m}_a1"].values, df[f"{m}_a2"].values
    diff = v1 - v2
    mean = np.nanmean(np.c_[v1, v2], axis=1)
    rel = df[f"{m}_reldiff"].values
    icc, icc_lo, icc_hi, n = icc21(v1, v2)
    bias = np.nanmean(diff)
    sd = np.nanstd(diff, ddof=1)
    mrad = np.nanmean(rel)               # mean relative absolute difference
    lo, hi = boot_ci(rel[np.isfinite(rel)], np.mean)
    agr.append({"measurement": NICE[m], "key": m, "n": n,
                "ICC21": icc, "ICC_lo": icc_lo, "ICC_hi": icc_hi,
                "BA_bias": bias, "BA_LoA_low": bias - 1.96 * sd, "BA_LoA_high": bias + 1.96 * sd,
                "mean_rel_absdiff": mrad, "mrad_ci_low": lo, "mrad_ci_high": hi,
                "cov_pct": 100 * np.nanstd(diff, ddof=1) / np.nanmean(mean)})
agr = pd.DataFrame(agr).sort_values("mean_rel_absdiff", ascending=False)
agr.to_csv(os.path.join(OUT, "agreement.csv"), index=False)

# ---- 2. Propagation transfer function ----
prop = []
for m in MEAS:
    s = DRIVER[m]
    x = df[f"asd_{s}"].values.astype(float)      # boundary disagreement (px or cm)
    y = df[f"{m}_reldiff"].values.astype(float)  # relative measurement error
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        prop.append({"measurement": NICE[m], "driver": s, "n": int(ok.sum()),
                     "slope": np.nan, "r": np.nan, "p": np.nan})
        continue
    sl, ic, r, p, se = stats.linregress(x[ok], y[ok])
    # bootstrap slope CI
    rng = np.random.default_rng(1)
    xs, ys = x[ok], y[ok]
    sls = []
    for _ in range(2000):
        idx = rng.integers(0, len(xs), len(xs))
        sls.append(stats.linregress(xs[idx], ys[idx]).slope)
    prop.append({"measurement": NICE[m], "driver": s, "n": int(ok.sum()),
                 "slope": sl, "slope_ci_low": np.percentile(sls, 2.5),
                 "slope_ci_high": np.percentile(sls, 97.5),
                 "r": r, "r2": r * r, "p": p})
prop = pd.DataFrame(prop).sort_values("slope", ascending=False)
prop.to_csv(os.path.join(OUT, "propagation.csv"), index=False)

# ---- 3. Per-structure boundary agreement ----
# Dice is unit-free -> reported on ALL images; ASD/HD95 (cm) on calibrated subset.
srows = []
for s in STRUCTS:
    d = df_all[f"dice_{s}"].dropna()
    a = df[f"asd_{s}"].dropna()
    h = df[f"hd95_{s}"].dropna()
    srows.append({"structure": s, "dice_n": len(d),
                  "dice_mean": d.mean(), "dice_sd": d.std(), "dice_median": d.median(),
                  "asd_cm_mean": a.mean(), "asd_cm_median": a.median(),
                  "hd95_cm_mean": h.mean(), "hd95_cm_median": h.median()})
pd.DataFrame(srows).to_csv(os.path.join(OUT, "structure_agreement.csv"), index=False)

# ---- 4. Stratified analysis ----
strat = []
# Dice per structure by view
for s in STRUCTS:
    tv = df.loc[df.view == "Transverse", f"dice_{s}"].dropna()
    lg = df.loc[df.view == "Longitudinal", f"dice_{s}"].dropna()
    if len(tv) >= 3 and len(lg) >= 3:
        u, p = stats.mannwhitneyu(tv, lg)
        strat.append({"comparison": f"dice_{s}: Transverse vs Longitudinal",
                      "group_a_n": len(tv), "group_a_median": tv.median(),
                      "group_b_n": len(lg), "group_b_median": lg.median(), "p": p})
# cortical thickness relative diff by transplant & calibration
for col, a_lbl, b_lbl in [("transplant", True, False), ("calibrated", True, False)]:
    for m in ["cortical_thickness", "kidney_length"]:
        ga = df.loc[df[col] == a_lbl, f"{m}_reldiff"].dropna()
        gb = df.loc[df[col] == b_lbl, f"{m}_reldiff"].dropna()
        if len(ga) >= 3 and len(gb) >= 3:
            u, p = stats.mannwhitneyu(ga, gb)
            strat.append({"comparison": f"{m}_reldiff: {col}={a_lbl} vs {b_lbl}",
                          "group_a_n": len(ga), "group_a_median": ga.median(),
                          "group_b_n": len(gb), "group_b_median": gb.median(), "p": p})
pd.DataFrame(strat).to_csv(os.path.join(OUT, "stratified.csv"), index=False)

# ---- 4b. Geometric decomposition (small-denominator effect behind H1) ----
# DESCRIPTIVE, not inferential: relative boundary displacement = ASD of the driving
# structure divided by the characteristic size of the measurement. Numerator and
# denominator derive from the SAME masks, so this is a geometric restatement showing
# that a fixed absolute boundary uncertainty is a much larger FRACTION of a thin
# structure. The "resolved_ratio" column (resulting error / relative displacement)
# is <1 for thickness because medial-axis averaging attenuates the boundary noise.
# The independent, non-ratio confirmation is perturbation_summary.csv (Approach B).
amp = []
for m, char in [("cortical_thickness", "cortical_thickness"),
                ("paren_thickness", "paren_thickness"),
                ("kidney_length", "kidney_length"),
                ("cortex_area", "cortex_area"), ("cec_area", "cec_area")]:
    s = DRIVER[m]
    char_size = np.nanmean(df[[f"{char}_a1", f"{char}_a2"]].values, axis=1)
    # for areas, characteristic linear size = sqrt(area)
    if char.endswith("area"):
        char_size = np.sqrt(char_size)
    rel_bnd = df[f"asd_{s}"].values / char_size
    rel_meas = df[f"{m}_reldiff"].values
    ok = np.isfinite(rel_bnd) & np.isfinite(rel_meas)
    amp.append({"measurement": NICE[m], "driver": s,
                "median_rel_boundary_disp": float(np.median(rel_bnd[ok])),
                "median_rel_meas_error": float(np.median(rel_meas[ok])),
                "resolved_ratio": float(np.median(rel_meas[ok]) / np.median(rel_bnd[ok]))
                if np.median(rel_bnd[ok]) > 0 else np.nan})
amp = pd.DataFrame(amp)
amp.to_csv(os.path.join(OUT, "amplification.csv"), index=False)

# ---- 5. Summary + hypothesis verdicts ----
ct = agr.loc[agr.key == "cortical_thickness", "mean_rel_absdiff"].values[0]
kl = agr.loc[agr.key == "kidney_length", "mean_rel_absdiff"].values[0]
dice_by_struct = {r["structure"]: r["dice_mean"] for r in srows}
summary = {
    "n_images": int(len(df)),
    "n_calibrated": int(df.calibrated.sum()),
    "n_transplant_flagged": int(df.transplant.sum()),
    "mean_rel_absdiff_ranked": agr[["measurement", "mean_rel_absdiff", "ICC21"]].to_dict("records"),
    "H1_cortical_thickness_worse_than_length": {
        "cortical_thickness_rel_absdiff": float(ct),
        "kidney_length_rel_absdiff": float(kl),
        "ratio": float(ct / kl) if kl else None,
        "verdict": "SUPPORTED" if ct > kl else "NOT SUPPORTED"},
    "H2_corticomedullary_worse_than_capsule_sinus": {
        "dice": dice_by_struct,
        "verdict": ("SUPPORTED" if (dice_by_struct.get("cortex", 1) < dice_by_struct.get("capsule", 0)
                    and dice_by_struct.get("medulla", 1) < dice_by_struct.get("capsule", 0))
                    else "NOT SUPPORTED")},
    "propagation_slope_ranked": prop[["measurement", "slope", "r2", "p"]].to_dict("records"),
    "amplification": amp.to_dict("records"),
}
with open(os.path.join(OUT, "summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=float)

print(json.dumps(summary, indent=2, default=float))
