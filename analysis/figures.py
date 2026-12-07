"""Publication figures (light theme) for the boundary-error -> biometry-error study."""
import os, json, csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
from skimage.draw import polygon_perimeter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "analysis", "out")
FIG = os.path.join(BASE, "analysis", "figures")
os.makedirs(FIG, exist_ok=True)
IMG_DIR = os.path.join(BASE, "kidneyUS_images_14_june_2022")

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "font.size": 11,
    "axes.edgecolor": "#3a3f47", "axes.labelcolor": "#1f2733",
    "text.color": "#1f2733", "xtick.color": "#3a3f47", "ytick.color": "#3a3f47",
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif",
})
# soft pastel palette
C = {"capsule": "#e06c9f", "cortex": "#6aa9e0", "medulla": "#f0b74e",
     "cec": "#66c2a5", "accent": "#5b8def", "accent2": "#e0785a"}

df = pd.read_csv(os.path.join(OUT, "per_image.csv"))
dfc = df[df.calibrated].copy()
agr = pd.read_csv(os.path.join(OUT, "agreement.csv"))
sa = pd.read_csv(os.path.join(OUT, "structure_agreement.csv"))
summary = json.load(open(os.path.join(OUT, "summary.json")))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


# ---- Figure 1: per-structure inter-observer agreement (Dice) ----
fig, ax = plt.subplots(figsize=(6.2, 4.2))
order = ["capsule", "cec", "medulla", "cortex"]
labels = ["Capsule", "Central echo\ncomplex", "Medulla", "Cortex"]
data = [df[f"dice_{s}"].dropna().values for s in order]
bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                medianprops=dict(color="#1f2733", lw=1.6))
for patch, s in zip(bp["boxes"], order):
    patch.set_facecolor(C[s]); patch.set_alpha(0.75); patch.set_edgecolor("#3a3f47")
for i, s in enumerate(order, 1):
    y = df[f"dice_{s}"].dropna().values
    ax.scatter(np.random.default_rng(i).normal(i, 0.05, len(y)), y, s=6,
               color="#3a3f47", alpha=0.18, zorder=3)
ax.set_xticklabels(labels)
ax.set_ylabel("Inter-observer Dice coefficient")
ax.set_ylim(0, 1.02)
ax.axhline(0.8, ls="--", lw=0.8, color="#9aa4b0")
ax.set_title("Expert–expert segmentation agreement by structure", fontsize=12, weight="bold")
save(fig, "fig1_structure_dice")

# ---- Figure 2: measurement reproducibility ranking ----
fig, ax = plt.subplots(figsize=(6.6, 4.2))
a = agr.sort_values("mean_rel_absdiff")
ys = np.arange(len(a))
err = np.c_[a.mean_rel_absdiff - a.mrad_ci_low, a.mrad_ci_high - a.mean_rel_absdiff].T
cols = [C["accent2"] if k in ("cortical_thickness", "cortex_area", "paren_area")
        else C["accent"] for k in a.key]
ax.barh(ys, a.mean_rel_absdiff * 100, xerr=err * 100, color=cols, alpha=0.85,
        edgecolor="#3a3f47", error_kw=dict(ecolor="#3a3f47", lw=1))
ax.set_yticks(ys); ax.set_yticklabels(a.measurement)
ax.set_xlabel("Mean inter-observer relative difference (%)")
ax.set_title("Reproducibility of derived measurements", fontsize=12, weight="bold")
for y, v, icc in zip(ys, a.mean_rel_absdiff, a.ICC21):
    ax.text(v * 100 + 1.2, y, f"ICC {icc:.2f}", va="center", fontsize=8.5, color="#6b7787")
ax.set_xlim(0, max(a.mrad_ci_high) * 100 + 10)
save(fig, "fig2_measurement_reproducibility")

# ---- Figure 3: Bland-Altman (length vs cortical thickness) ----
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
for ax, key, title, unit in [(axes[0], "kidney_length", "Kidney length", "cm"),
                             (axes[1], "cortical_thickness", "Cortical thickness", "cm")]:
    v1 = dfc[f"{key}_a1"].values; v2 = dfc[f"{key}_a2"].values
    ok = np.isfinite(v1) & np.isfinite(v2)
    mean = (v1[ok] + v2[ok]) / 2; diff = v1[ok] - v2[ok]
    bias = diff.mean(); sd = diff.std(ddof=1)
    ax.scatter(mean, diff, s=12, color=C["accent"], alpha=0.4, edgecolor="none")
    ax.axhline(bias, color="#1f2733", lw=1.2)
    ax.axhline(bias + 1.96 * sd, color=C["accent2"], ls="--", lw=1)
    ax.axhline(bias - 1.96 * sd, color=C["accent2"], ls="--", lw=1)
    ax.set_xlabel(f"Mean of two raters ({unit})")
    ax.set_ylabel(f"Rater 1 − Rater 2 ({unit})")
    ax.set_title(f"{title}\nbias {bias:+.2f}, LoA [{bias-1.96*sd:.2f}, {bias+1.96*sd:.2f}]",
                 fontsize=10.5)
fig.suptitle("Bland–Altman: kidney length reproduces; cortical thickness does not",
             fontsize=12, weight="bold")
save(fig, "fig3_bland_altman")

# ---- Figure 4: geometric amplification ----
amp = pd.DataFrame(summary["amplification"])
fig, ax = plt.subplots(figsize=(6.6, 4.2))
sub = amp[amp.measurement.isin(["Cortical thickness", "Parenchymal thickness",
                                "Kidney length"])].copy()
xs = np.arange(len(sub))
ax.bar(xs, sub.median_rel_boundary_disp * 100, color=C["cortex"], alpha=0.85,
       edgecolor="#3a3f47", label="Boundary disagreement\n(% of the measured dimension)")
ax.bar(xs, sub.median_rel_meas_error * 100, width=0.45, color=C["accent2"],
       alpha=0.9, edgecolor="#3a3f47", label="Resulting measurement error (%)")
ax.set_xticks(xs); ax.set_xticklabels(sub.measurement, fontsize=9.5)
ax.set_ylabel("Relative magnitude (%)")
ax.legend(fontsize=8.5, frameon=False)
ax.set_title("Geometric amplification: why thin structures reproduce poorly",
             fontsize=12, weight="bold")
save(fig, "fig4_amplification")

# ---- Figure 5 (qualitative): two raters' cortex on one image ----
def load_polys(csv_path, fname, struct):
    import json as _j
    out = []
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            if row["filename"] != fname:
                continue
            ra = _j.loads(row["region_attributes"] or "{}")
            if str(ra.get("Anatomy", "")).strip().lower() == struct:
                sh = _j.loads(row["region_shape_attributes"] or "{}")
                if "all_points_x" in sh:
                    out.append((sh["all_points_x"], sh["all_points_y"]))
    return out

# choose an image near the median cortex-disagreement for a representative example
dfc_sorted = dfc.assign(d=(dfc.dice_cortex - dfc.dice_cortex.median()).abs()).sort_values("d")
example = dfc_sorted.iloc[0]["filename"]
img = np.array(Image.open(os.path.join(IMG_DIR, example)).convert("L"))
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(img, cmap="gray")
for csvf, col, lbl in [("reviewed_labels_1.csv", C["accent"], "Rater 1"),
                       ("reviewed_labels_2.csv", C["accent2"], "Rater 2")]:
    for xs, ys in load_polys(os.path.join(IMG_DIR, csvf), example, "cortex"):
        ax.plot(list(xs) + [xs[0]], list(ys) + [ys[0]], color=col, lw=1.8, label=lbl)
        lbl = None
ax.legend(fontsize=9, frameon=True, facecolor="white")
ax.set_title(f"Cortex delineation by two experts\n(Dice = {example and dfc.loc[dfc.filename==example,'dice_cortex'].values[0]:.2f})",
             fontsize=11, weight="bold")
ax.axis("off")
save(fig, "fig5_example_cortex")

print("figures written to", FIG)
print("example image:", example)
