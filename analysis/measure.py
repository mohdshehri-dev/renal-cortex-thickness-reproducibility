"""
Core measurement engine for the boundary-error -> biometry-error study.

Builds, per image and per annotator, binary structure masks from the VIA polygon
annotations, derives clinical measurements (areas, cortical/parenchymal thickness,
kidney length, parenchyma-to-sinus ratio), and quantifies inter-observer boundary
disagreement (Dice, mean surface distance, HD95) between the two sonographers.

Output: analysis/out/per_image.csv  (one row per image annotated by BOTH raters)
"""
import os, csv, json, glob, re, math
import numpy as np
from PIL import Image
from skimage.draw import polygon as sk_polygon
from skimage.morphology import medial_axis
from skimage.measure import regionprops, label as cc_label
from scipy.ndimage import distance_transform_edt, binary_erosion

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(BASE, "kidneyUS_images_14_june_2022")
CSV1 = os.path.join(IMG_DIR, "reviewed_labels_1.csv")
CSV2 = os.path.join(IMG_DIR, "reviewed_labels_2.csv")
XLSX = os.path.join(BASE, "repo", "OpenKidneyUltrasoundDataSet_TransducerInfo.xlsx")
OUT = os.path.join(BASE, "analysis", "out")
os.makedirs(OUT, exist_ok=True)

CANON = {
    "capsule": "capsule",
    "cortex": "cortex",
    "medulla": "medulla",
    "central echo complex": "cec",
    "cec": "cec",
}
STRUCTS = ["capsule", "cortex", "medulla", "cec"]

# Comments that mark an image as not a usable native/transplant kidney study.
EXCLUDE_RE = re.compile(
    r"liver|spleen|no kidney|not.*kidney|kidney not in view|untraceable|"
    r"cannot (be )?trace|cannot trace|no discernible kidney|"
    r"unable to identify renal|no kidney clearly|kidney cut off",
    re.I,
)
TRANSPLANT_RE = re.compile(r"transplant", re.I)
UNCERTAIN_TX_RE = re.compile(r"\?|probabl|possibl|might be|likely", re.I)


def parse_csv(path):
    """filename -> {attrs:{Quality,View,Comments}, polys:{struct:[(xs,ys),...]}}"""
    out = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            fn = row["filename"]
            rec = out.setdefault(fn, {"attrs": {}, "polys": {s: [] for s in STRUCTS}})
            if not rec["attrs"]:
                fa = json.loads(row["file_attributes"] or "{}")
                rec["attrs"] = fa
            shape = json.loads(row["region_shape_attributes"] or "{}")
            if shape.get("name") != "polygon" or "all_points_x" not in shape:
                continue
            ra = json.loads(row["region_attributes"] or "{}")
            anat = str(ra.get("Anatomy", "")).strip().lower()
            key = CANON.get(anat)
            if key is None:
                continue
            rec["polys"][key].append((shape["all_points_x"], shape["all_points_y"]))
    return out


def load_calibration():
    import pandas as pd
    df = pd.read_excel(XLSX)
    cal = {}
    for _, r in df.iterrows():
        dx, dy = r["Physical Delta X"], r["Physical Delta Y"]
        # placeholder 1.0 (or blank) == uncalibrated
        ok = (isinstance(dx, (int, float)) and isinstance(dy, (int, float))
              and not (abs(dx - 1.0) < 1e-9) and dx > 0 and dy > 0
              and not (np.isnan(dx) or np.isnan(dy)))
        cal[str(r["Filename"]).strip()] = (float(dx), float(dy)) if ok else None
    return cal


def rasterize(polys, shape):
    m = np.zeros(shape, dtype=bool)
    for xs, ys in polys:
        rr, cc = sk_polygon(np.asarray(ys), np.asarray(xs), shape=shape)
        m[rr, cc] = True
    return m


def local_thickness(mask):
    """Mean & median local thickness (in pixels) via 2*EDT on the medial axis."""
    if mask.sum() == 0:
        return np.nan, np.nan
    skel, dist = medial_axis(mask, return_distance=True)
    vals = 2.0 * dist[skel]
    vals = vals[vals > 0]
    if vals.size == 0:
        return np.nan, np.nan
    return float(np.mean(vals)), float(np.median(vals))


def surface_distances(a, b, spacing):
    """Symmetric surface distances (list of a->b and b->a) in spacing units."""
    if a.sum() == 0 or b.sum() == 0:
        return None
    a_border = a ^ binary_erosion(a)
    b_border = b ^ binary_erosion(b)
    if a_border.sum() == 0 or b_border.sum() == 0:
        return None
    dt_b = distance_transform_edt(~b_border, sampling=spacing)
    dt_a = distance_transform_edt(~a_border, sampling=spacing)
    return np.concatenate([dt_b[a_border], dt_a[b_border]])


def dice(a, b):
    s = a.sum() + b.sum()
    return np.nan if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def major_axis_len(mask):
    if mask.sum() == 0:
        return np.nan
    lab = cc_label(mask)
    props = regionprops(lab)
    if not props:
        return np.nan
    p = max(props, key=lambda x: x.area)
    return float(p.major_axis_length)


def measure(masks, spacing_xy):
    """Return dict of measurements for one annotator's mask set."""
    dx, dy = spacing_xy if spacing_xy else (1.0, 1.0)
    px_area = dx * dy
    lin = 0.5 * (dx + dy)  # near-isotropic linear scale for thickness/length
    cortex, medulla, cec, capsule = (masks["cortex"], masks["medulla"],
                                     masks["cec"], masks["capsule"])
    paren = np.logical_or(cortex, medulla)
    ct_mean, ct_med = local_thickness(cortex)
    pt_mean, pt_med = local_thickness(paren)
    a_cortex = cortex.sum(); a_med = medulla.sum(); a_cec = cec.sum()
    a_paren = paren.sum(); a_caps = capsule.sum()
    return {
        "cortex_area": a_cortex * px_area,
        "paren_area": a_paren * px_area,
        "cec_area": a_cec * px_area,
        "capsule_area": a_caps * px_area,
        "cortical_thickness": ct_mean * lin if not math.isnan(ct_mean) else np.nan,
        "cortical_thickness_med": ct_med * lin if not math.isnan(ct_med) else np.nan,
        "paren_thickness": pt_mean * lin if not math.isnan(pt_mean) else np.nan,
        "kidney_length": major_axis_len(capsule) * lin,
        "paren_sinus_ratio": (a_paren / a_cec) if a_cec > 0 else np.nan,
    }


def main():
    a1, a2 = parse_csv(CSV1), parse_csv(CSV2)
    cal = load_calibration()

    def stem(fn):  # transducer xlsx omits the _anon.png suffix
        return fn.replace("_anon.png", "").replace(".png", "")

    both = sorted(set(a1) & set(a2))
    rows, flow = [], {"both_annotated": len(both), "excluded_comment": 0,
                      "excluded_no_cortex": 0, "included": 0}

    for fn in both:
        img_path = os.path.join(IMG_DIR, fn)
        if not os.path.exists(img_path):
            continue
        shape = np.array(Image.open(img_path)).shape[:2]
        r1, r2 = a1[fn], a2[fn]
        comments = (str(r1["attrs"].get("Comments", "")) + " " +
                    str(r2["attrs"].get("Comments", "")))
        if EXCLUDE_RE.search(comments):
            flow["excluded_comment"] += 1
            continue
        m1 = {s: rasterize(r1["polys"][s], shape) for s in STRUCTS}
        m2 = {s: rasterize(r2["polys"][s], shape) for s in STRUCTS}
        if m1["cortex"].sum() == 0 or m2["cortex"].sum() == 0 or \
           m1["capsule"].sum() == 0 or m2["capsule"].sum() == 0:
            flow["excluded_no_cortex"] += 1
            continue

        spacing_xy = cal.get(stem(fn))  # (dx,dy) or None
        sp = (spacing_xy[1], spacing_xy[0]) if spacing_xy else (1.0, 1.0)  # (row,col)
        me1 = measure(m1, spacing_xy)
        me2 = measure(m2, spacing_xy)

        row = {"filename": fn,
               "view": r1["attrs"].get("View", ""),
               "quality": r1["attrs"].get("Quality", ""),
               "calibrated": spacing_xy is not None,
               "transplant": bool(TRANSPLANT_RE.search(comments)) and
                             not bool(UNCERTAIN_TX_RE.search(comments)),
               "H": shape[0], "W": shape[1]}
        # measurements + relative absolute differences
        for k in me1:
            v1, v2 = me1[k], me2[k]
            row[f"{k}_a1"], row[f"{k}_a2"] = v1, v2
            denom = np.nanmean([v1, v2])
            row[f"{k}_absdiff"] = abs(v1 - v2) if np.isfinite(v1) and np.isfinite(v2) else np.nan
            row[f"{k}_reldiff"] = (abs(v1 - v2) / denom) if denom and denom > 0 else np.nan
        # per-structure boundary disagreement
        for s in STRUCTS:
            row[f"dice_{s}"] = dice(m1[s], m2[s])
            sd = surface_distances(m1[s], m2[s], sp)
            if sd is None:
                row[f"asd_{s}"] = np.nan; row[f"hd95_{s}"] = np.nan
            else:
                row[f"asd_{s}"] = float(np.mean(sd))
                row[f"hd95_{s}"] = float(np.percentile(sd, 95))
        rows.append(row)
        flow["included"] += 1

    # write
    keys = sorted({k for r in rows for k in r})
    keys = ["filename", "view", "quality", "calibrated", "transplant", "H", "W"] + \
           [k for k in keys if k not in ("filename","view","quality","calibrated","transplant","H","W")]
    with open(os.path.join(OUT, "per_image.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(OUT, "flow.json"), "w") as fh:
        json.dump(flow, fh, indent=2)
    print("cohort flow:", json.dumps(flow))
    print("calibrated images:", sum(1 for r in rows if r["calibrated"]),
          "| transplant-flagged:", sum(1 for r in rows if r["transplant"]))
    print("wrote", os.path.join(OUT, "per_image.csv"), "with", len(rows), "rows")


if __name__ == "__main__":
    main()
