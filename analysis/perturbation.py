"""
Confirmatory controlled-perturbation analysis (protocol Approach B).

Independent of inter-rater masks: we take ONE rater's masks and apply a controlled
k-pixel morphological boundary perturbation, then measure the relative change in each
derived quantity as a function of the induced boundary displacement (cm). The slope
(relative measurement change per cm of boundary displacement) is a NON-RATIO,
dose-response sensitivity that cannot be tautological, and directly tests whether thin
structures amplify a fixed boundary displacement into larger relative measurement error.
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion, generate_binary_structure
from scipy import stats as sps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import (parse_csv, rasterize, local_thickness, major_axis_len,
                     load_calibration, CSV1, IMG_DIR, STRUCTS)
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "analysis", "out")
a1 = parse_csv(CSV1)
cal = load_calibration()
def stem(fn): return fn.replace("_anon.png", "").replace(".png", "")

per = pd.read_csv(os.path.join(OUT, "per_image.csv"))
cohort = [f for f in per[per.calibrated].filename]  # calibrated primary cohort
struct3 = generate_binary_structure(2, 1)

KS = [-3, -2, -1, 0, 1, 2, 3]   # pixels; negative = erode, positive = dilate
rows = []
for fn in cohort:
    sp = cal.get(stem(fn))
    if sp is None:
        continue
    lin = 0.5 * (sp[0] + sp[1])   # cm per pixel (isotropic)
    shape = np.array(Image.open(os.path.join(IMG_DIR, fn)).convert("L")).shape[:2]
    cortex = rasterize(a1[fn]["polys"]["cortex"], shape)
    capsule = rasterize(a1[fn]["polys"]["capsule"], shape)
    if cortex.sum() == 0 or capsule.sum() == 0:
        continue

    def perturb(mask, k):
        if k == 0:
            return mask
        it = abs(k)
        return (binary_dilation(mask, struct3, iterations=it) if k > 0
                else binary_erosion(mask, struct3, iterations=it))

    base = {"cortical_thickness": local_thickness(cortex)[0] * lin,
            "cortex_area": cortex.sum() * lin * lin,
            "kidney_length": major_axis_len(capsule) * lin,
            "capsule_area": capsule.sum() * lin * lin}
    for k in KS:
        if k == 0:
            continue
        ck = perturb(cortex, k); pk = perturb(capsule, k)
        if ck.sum() == 0 or pk.sum() == 0:
            continue
        meas = {"cortical_thickness": local_thickness(ck)[0] * lin,
                "cortex_area": ck.sum() * lin * lin,
                "kidney_length": major_axis_len(pk) * lin,
                "capsule_area": pk.sum() * lin * lin}
        disp = abs(k) * lin   # induced boundary displacement magnitude (cm)
        for m in base:
            b = base[m]
            if b and np.isfinite(b) and np.isfinite(meas[m]):
                rows.append({"filename": fn, "measurement": m, "k": k,
                             "disp_cm": disp, "rel_change": abs(meas[m] - b) / b})

pert = pd.DataFrame(rows)
pert.to_csv(os.path.join(OUT, "perturbation_raw.csv"), index=False)

# slope of relative measurement change vs induced boundary displacement (per cm)
summ = []
for m, g in pert.groupby("measurement"):
    sl, ic, r, p, se = sps.linregress(g.disp_cm, g.rel_change)
    # mean relative change at a reference 1 mm (0.1 cm) displacement
    ref = g[np.isclose(g.disp_cm.round(4), g.disp_cm.round(4))]  # all
    summ.append({"measurement": m, "n_obs": len(g), "slope_per_cm": sl,
                 "r2": r * r, "p": p,
                 "rel_change_at_1mm_pred": sl * 0.1 + ic})
summ = pd.DataFrame(summ).sort_values("slope_per_cm", ascending=False)
summ.to_csv(os.path.join(OUT, "perturbation_summary.csv"), index=False)
print(summ.to_string(index=False))
print("\nsaved perturbation_summary.csv and perturbation_raw.csv; cohort n =",
      pert.filename.nunique())
