# Renal cortical-thickness reproducibility on ultrasound

Analysis code and derived per-image measurements for:

> **Thin structures measure poorly: the geometric basis of cortical-thickness unreliability on renal ultrasound.**
> Alshehri MA, Alshehri W, Assiri R. (manuscript under review)

A secondary analysis of the [Open Kidney Ultrasound Data Set](https://rsingla.ca/kidneyUS/) (Singla et al., ASMUS 2023).
Two expert sonographers' independent delineations are compared structure by structure (Dice, ASD, HD95), seven
measurements are derived from each rater's masks (ICC(2,1), Bland–Altman, relative difference), and a controlled
morphological perturbation tests how a fixed boundary displacement propagates into measurement error.

## Contents

| Path | What |
|---|---|
| `analysis/measure.py` | Rasterise both raters' polygons, derive measurements, agreement metrics |
| `analysis/stats.py`, `analysis/revision_stats.py` | ICC, Bland–Altman, bootstrap / Wilcoxon, stratified tests (Holm) |
| `analysis/perturbation.py`, `analysis/fig_perturbation.py` | Controlled 1–3 px dilation/erosion dose-response |
| `analysis/figures.py` | Manuscript figures |
| `analysis/out/` | All derived results (per-image measurements, agreement, perturbation, summaries) |

## Reproducing

The images are **not** included: they are distributed by the original authors under CC BY-NC-SA 4.0 and must be
obtained from them on registration. Place them so the layout is:

```
<this repo>/
  analysis/                         # scripts (run from here)
  kidneyUS_images_14_june_2022/     # images + reviewed_labels_1.csv, reviewed_labels_2.csv
  repo/OpenKidneyUltrasoundDataSet_TransducerInfo.xlsx   # from the dataset's GitHub repository
```

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python analysis/measure.py
.venv/bin/python analysis/stats.py
.venv/bin/python analysis/perturbation.py
.venv/bin/python analysis/revision_stats.py
.venv/bin/python analysis/figures.py && .venv/bin/python analysis/fig_perturbation.py
```

The CSV/JSON files in `analysis/out/` are the already-computed results reported in the paper.

## Licence

- Code: MIT (see `LICENSE`).
- Derived data in `analysis/out/`: derived from the Open Kidney Ultrasound Data Set and shared under
  **CC BY-NC-SA 4.0**, the same licence as the source data. Please also cite the original dataset.
