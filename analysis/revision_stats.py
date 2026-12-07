"""Additional analyses requested by the review panel."""
import os, csv, json
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "analysis", "out")
IMG = os.path.join(BASE, "kidneyUS_images_14_june_2022")
df_all = pd.read_csv(os.path.join(OUT, "per_image.csv"))
df = df_all[df_all.calibrated].copy()
R = {}

# ---- (1) Quality composition: full vs included vs excluded ----
qual = {}
with open(os.path.join(IMG, "reviewed_labels_1.csv")) as fh:
    for row in csv.DictReader(fh):
        fa = json.loads(row["file_attributes"] or "{}")
        qual.setdefault(row["filename"], fa.get("Quality", "?"))
included = set(df_all.filename)
allq = pd.Series([qual[f] for f in qual])
incq = pd.Series([qual[f] for f in included if f in qual])
excq = pd.Series([qual[f] for f in qual if f not in included])
R["quality_full534"] = allq.value_counts().to_dict()
R["quality_included300"] = incq.value_counts().to_dict()
R["quality_excluded"] = excq.value_counts().to_dict()

# ---- (2) Corrected descriptive medians (calibrated cohort, rater-mean) ----
def ravg(m):
    return np.nanmean(df[[f"{m}_a1", f"{m}_a2"]].values, axis=1)
R["median_kidney_length_cm"] = float(np.nanmedian(ravg("kidney_length")))
R["median_cortical_thickness_cm"] = float(np.nanmedian(ravg("cortical_thickness")))

# ---- (3) Paired bootstrap: is cortical-thickness reldiff > kidney-length reldiff? ----
ct = df["cortical_thickness_reldiff"].values
kl = df["kidney_length_reldiff"].values
ok = np.isfinite(ct) & np.isfinite(kl)
d = ct[ok] - kl[ok]
rng = np.random.default_rng(3)
boot = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(5000)]
R["paired_CT_minus_KL"] = {
    "mean_diff": float(np.mean(d)), "ci_low": float(np.percentile(boot, 2.5)),
    "ci_high": float(np.percentile(boot, 97.5)),
    "p_two_sided_boot": float(2 * min(np.mean(np.array(boot) <= 0), np.mean(np.array(boot) >= 0))),
    "wilcoxon_p": float(stats.wilcoxon(ct[ok], kl[ok]).pvalue)}

# ---- (4) Multiplicity correction (Holm) on the stratified family ----
strat = pd.read_csv(os.path.join(OUT, "stratified.csv"))
p = strat["p"].values
order = np.argsort(p)
holm = np.empty_like(p)
m = len(p)
prev = 0
for rank, idx in enumerate(order):
    val = min(1.0, (m - rank) * p[idx])
    prev = max(prev, val)
    holm[idx] = prev
strat["p_holm"] = holm
strat["sig_holm_0.05"] = holm < 0.05
strat.to_csv(os.path.join(OUT, "stratified_corrected.csv"), index=False)
R["transplant_CT_holm_p"] = float(strat.loc[
    strat.comparison.str.contains("cortical_thickness_reldiff: transplant"), "p_holm"].values[0])

# ---- (5) Longitudinal-only kidney length (length undefined on transverse) ----
lon = df[df.view == "Longitudinal"]
R["length_longitudinal_only"] = {
    "n": int(len(lon)),
    "mean_rel_absdiff": float(lon["kidney_length_reldiff"].mean()),
    "median_rel_absdiff": float(lon["kidney_length_reldiff"].median()),
    "vs_full_calibrated_mean": float(df["kidney_length_reldiff"].mean())}
# amplification reference on longitudinal
rel_bnd = (lon["asd_capsule"] / np.nanmean(lon[["kidney_length_a1","kidney_length_a2"]].values,axis=1))
R["length_longitudinal_rel_boundary_disp_median"] = float(np.nanmedian(rel_bnd))

# ---- (6) 300 vs 244 concordance (unit-free relative differences) ----
conc = {}
for m in ["cortical_thickness", "kidney_length", "cortex_area", "cec_area"]:
    conc[m] = {"all300_mean": float(df_all[f"{m}_reldiff"].mean()),
               "calibrated244_mean": float(df[f"{m}_reldiff"].mean())}
R["concordance_300_vs_244"] = conc

# ---- (7) Pixel isotropy check ----
import pandas as pd2
tx = pd.read_excel(os.path.join(BASE, "repo", "OpenKidneyUltrasoundDataSet_TransducerInfo.xlsx"))
dx = tx["Physical Delta X"].astype(float); dy = tx["Physical Delta Y"].astype(float)
val = (dx > 0) & (dy > 0) & (np.abs(dx - 1.0) > 1e-9)
aniso = np.abs(dx[val] - dy[val]) / dx[val]
R["pixel_isotropy"] = {"n_calibrated_rows": int(val.sum()),
                       "max_anisotropy_frac": float(aniso.max()),
                       "n_with_anisotropy_gt_1pct": int((aniso > 0.01).sum())}

with open(os.path.join(OUT, "revision_stats.json"), "w") as fh:
    json.dump(R, fh, indent=2, default=float)
print(json.dumps(R, indent=2, default=float))
