"""Figure 4: controlled-perturbation dose-response (light theme)."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "analysis", "out"); FIG = os.path.join(BASE, "analysis", "figures")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "font.size": 11, "axes.edgecolor": "#3a3f47",
    "text.color": "#1f2733", "axes.labelcolor": "#1f2733", "xtick.color": "#3a3f47",
    "ytick.color": "#3a3f47", "axes.spines.top": False, "axes.spines.right": False})
raw = pd.read_csv(os.path.join(OUT, "perturbation_raw.csv"))
COL = {"cortical_thickness": "#e0785a", "cortex_area": "#c0699f",
       "kidney_length": "#5b8def", "capsule_area": "#66c2a5"}
NAME = {"cortical_thickness": "Cortical thickness", "cortex_area": "Cortical area",
        "kidney_length": "Kidney length", "capsule_area": "Capsule area"}
fig, ax = plt.subplots(figsize=(6.6, 4.6))
# bin induced displacement into 0.1 mm bins; plot mean +/- SEM per bin + fitted line
bins = np.arange(0, 1.05, 0.1)  # cm
for m in ["cortex_area", "cortical_thickness", "capsule_area", "kidney_length"]:
    g = raw[raw.measurement == m].copy()
    g["bin"] = pd.cut(g.disp_cm, bins)
    bm = g.groupby("bin", observed=True).agg(
        x=("disp_cm", "mean"), y=("rel_change", "mean"), e=("rel_change", "sem")).dropna()
    sl, ic, r, p, se = stats.linregress(g.disp_cm, g.rel_change)
    ax.errorbar(bm.x * 10, bm.y * 100, yerr=bm.e * 100, marker="o", ms=5, lw=0,
                elinewidth=1.2, color=COL[m], capsize=2, zorder=3)
    xx = np.linspace(0, g.disp_cm.max(), 50)
    ax.plot(xx * 10, (ic + sl * xx) * 100, "-", lw=2, color=COL[m],
            label=f"{NAME[m]} (slope {sl:.1f} cm⁻¹, R²={r*r:.2f})", zorder=2)
ax.set_xlabel("Induced boundary displacement (mm)")
ax.set_ylabel("Relative measurement change (%)")
ax.set_ylim(bottom=0)
ax.set_title("Controlled perturbation: thin structures amplify a fixed boundary shift",
             fontsize=12, weight="bold")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_perturbation.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig4_perturbation.pdf"), bbox_inches="tight")
# rename old amplification fig to supplementary
old = os.path.join(FIG, "fig4_amplification.png")
if os.path.exists(old):
    for ext in ("png", "pdf"):
        src = os.path.join(FIG, f"fig4_amplification.{ext}")
        if os.path.exists(src):
            os.replace(src, os.path.join(FIG, f"figS2_decomposition.{ext}"))
print("wrote fig4_perturbation; moved amplification -> figS2_decomposition")
