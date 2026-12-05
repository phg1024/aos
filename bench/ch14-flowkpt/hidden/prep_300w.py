"""One-time, trusted: lays out the 300-W data the node has in the tree splits.py reads, with .pts files.

    python3 -I prep_300w.py --w3d DIR --ibug DIR --private DIR --out DIR [--tolerance 1e-3]

The node has three sources:
- 300W-3D: AFW, HELEN, LFPW and IBUG as .jpg plus a .mat whose pt2d (2 x 68) holds the 68 landmarks;
- ibug.zip: the original 135 IBUG .jpg plus .pts;
- 300w.zip: the private indoor/outdoor set, 600 .png plus .pts.

Output (DIR must not exist):

    DIR/afw/<name>.jpg + .pts                    300W-3D AFW                         train
    DIR/helen/trainset/<name>.jpg + .pts         300W-3D HELEN, all of it            train
    DIR/lfpw/trainset/image_train_*.jpg + .pts   300W-3D LFPW, by name               train
    DIR/lfpw/testset/image_test_*.jpg + .pts     300W-3D LFPW, by name               test, 300w/common
    DIR/ibug/<name>.jpg + .pts                   ibug.zip originals                  test, 300w/challenging
    DIR/300W/01_Indoor, 02_Outdoor               the private set, copied as is        test, private
    DIR/PREP.json                                sources, counts and the IBUG check

HELEN's test membership is not in 300W-3D, and no list of it was downloaded, so all of HELEN is
training data. "300w/common" here is LFPW's 224 test images, not the field's 554.

**The IBUG check comes first.**
- 300W-3D's images are 450 x 450 resampled crops of the originals (Book, on the node, 2026-12-04). So pt2d
  is the original annotation mapped into the crop.
- For each of the 135 IBUG images, matched by name, the check fits original = s * pt2d + t by least
  squares: one isotropic scale and one shift per image.
- It passes when every image's largest residual is within --tolerance (1e-3 px). Otherwise nothing is
  written and the exit status is 3.
- It reports the residual max and mean, the scale's min, median and max, and the 5 worst residuals. The
  raw difference and the best constant offset are reported for information only.
- NME is scale-invariant, and pt2d goes with 300W-3D's own jpg, so the pair is self-consistent.

**The eval crop on 300W-3D** (the landmark box, squared, with a 0.2 margin) can reach past the
450 x 450 frame, and then it is black padding where the original had context. eval_crop_300w3d
reports, per set:
- the fraction of images whose box leaves the frame;
- the mean padded fraction.

The convention is unchanged: this documents it.

The test copies of IBUG use the original images and annotation, never pt2d. Exit status: 0 written,
2 usage or missing sources, 3 the check failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.normpath(os.path.join(HERE, "..", "start"))
if START not in sys.path:
    sys.path.insert(0, START)

from flowkpt import geometry  # noqa: E402

SETS_3D = ("AFW", "HELEN", "LFPW", "IBUG")
LFPW_NAME = re.compile(r"^image_(train|test)_\d+$")


def find_dir(root: str, name: str) -> str:
    for n in os.listdir(root):
        if n.lower() == name.lower() and os.path.isdir(os.path.join(root, n)):
            return os.path.join(root, n)
    raise FileNotFoundError(f"no {name}/ under {root}")


def read_pt2d(mat_path: str) -> np.ndarray:
    import scipy.io
    m = scipy.io.loadmat(mat_path)
    if "pt2d" not in m:
        raise ValueError(f"{mat_path}: no pt2d")
    p = np.asarray(m["pt2d"], dtype=np.float64)
    if p.shape == (2, 68):
        return p.T.copy()
    if p.shape == (68, 2):
        return p.copy()
    raise ValueError(f"{mat_path}: pt2d is {p.shape}, expected 2 x 68 or 68 x 2")


def write_pts(path: str, kp: np.ndarray) -> None:
    body = "\n".join(f"{x:.6f} {y:.6f}" for x, y in kp)
    with open(path, "w") as f:
        f.write(f"version: 1\nn_points: {len(kp)}\n{{\n{body}\n}}\n")


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def stems(d: str, ext: str) -> dict:
    """{stem: path} for files with ext anywhere under d."""
    out = {}
    for dirpath, _, names in os.walk(d):
        for n in names:
            stem, e = os.path.splitext(n)
            if e.lower() == ext:
                if stem in out:
                    raise ValueError(f"{stem}{ext} twice under {d}")
                out[stem] = os.path.join(dirpath, n)
    return out


def similarity_fit(a: np.ndarray, b: np.ndarray) -> tuple:
    """(s, t, residuals): the isotropic scale s and shift t minimizing |s*a + t - b|^2, by least squares,
    and each point's residual distance in px."""
    am, bm = a.mean(axis=0), b.mean(axis=0)
    ac, bc = a - am, b - bm
    s = float((ac * bc).sum() / (ac * ac).sum())
    t = bm - s * am
    return s, t, np.linalg.norm(s * a + t - b, axis=1)


def ibug_check(w3d_ibug: str, ibug: str) -> dict:
    """pt2d against the original IBUG .pts. 300W-3D's images are resampled crops of the originals, so pt2d
    should be the original annotation under one isotropic scale and shift per image. The check fits that
    similarity per image and reports its residual. The raw difference and the best constant offset are
    reported for information only."""
    mats = stems(w3d_ibug, ".mat")
    pts = stems(ibug, ".pts")
    if set(mats) != set(pts):
        return {"ok": False, "reason": "the IBUG names differ", "only_3d": sorted(set(mats) - set(pts))[:10],
                "only_ibug": sorted(set(pts) - set(mats))[:10], "n_3d": len(mats), "n_ibug": len(pts)}
    diffs, same_bytes, worst, scales, residuals = [], 0, {}, [], []
    for s in sorted(mats):
        a = read_pt2d(mats[s])
        b = geometry.read_pts(pts[s], dtype=np.float64)
        if b.shape != (68, 2):
            return {"ok": False, "reason": f"{s}.pts has {b.shape[0]} points"}
        scale, _, res = similarity_fit(a, b)
        scales.append(scale)
        residuals.append(res)
        worst[s] = float(res.max())
        diffs.append(a - b)
        img3d, img = os.path.join(os.path.dirname(mats[s]), s + ".jpg"), os.path.splitext(pts[s])[0] + ".jpg"
        if os.path.exists(img3d) and os.path.exists(img) and sha(img3d) == sha(img):
            same_bytes += 1
    d, r = np.stack(diffs), np.stack(residuals)
    return {"n": len(mats), "model": "original = s * pt2d + t, one isotropic s and shift t per image",
            "residual_max_px": float(r.max()), "residual_mean_px": float(r.mean()),
            "scale": {"min": float(np.min(scales)), "median": float(np.median(scales)), "max": float(np.max(scales))},
            "worst_residuals": sorted(worst.items(), key=lambda kv: -kv[1])[:5],
            "images_byte_identical": same_bytes,
            "information_only": {"raw_max_abs_px": float(np.abs(d).max()), "raw_mean_abs_px": float(np.abs(d).mean()),
                                 "best_constant_offset_px": d.mean(axis=(0, 1)).tolist(),
                                 "residual_max_after_best_offset_px": float(np.abs(d - d.mean(axis=(0, 1))).max())}}


def crop_report(dirs: dict, margin: float = 0.2) -> dict:
    """For the eval crop (the landmark box, squared, with the margin), how often it leaves a 300W-3D
    image and how much of it is padding. 300W-3D's images are 450 x 450 crops, so a box that reaches past
    them gets black padding where the original image had context. The crop convention stays as it is;
    this report documents the effect."""
    from PIL import Image
    out = {}
    for name, d in dirs.items():
        sizes, leaves, padded = {}, 0, []
        for stem, mat in sorted(stems(d, ".mat").items()):
            img = os.path.join(os.path.dirname(mat), stem + ".jpg")
            with Image.open(img) as im:
                w, h = im.size
            sizes[f"{w}x{h}"] = sizes.get(f"{w}x{h}", 0) + 1
            x0, y0, side = geometry.crop_box(read_pt2d(mat), geometry.fixed_margins(margin))
            ix = max(0.0, min(w, x0 + side) - max(0.0, x0))
            iy = max(0.0, min(h, y0 + side) - max(0.0, y0))
            frac = 1.0 - ix * iy / (side * side)
            padded.append(frac)
            leaves += frac > 0
        n = len(padded)
        out[name] = {"n": n, "sizes": sizes, "fraction_leaving_frame": leaves / n if n else None,
                     "mean_padded_fraction": float(np.mean(padded)) if n else None,
                     "mean_padded_fraction_when_leaving": float(np.mean([p for p in padded if p > 0])) if leaves else 0.0}
    return out


def copy_pair(img: str, kp: np.ndarray | None, pts_src: str | None, dst_dir: str) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(img))[0]
    dst = os.path.join(dst_dir, os.path.basename(img))
    shutil.copy2(img, dst)
    if pts_src is not None:
        shutil.copy2(pts_src, os.path.join(dst_dir, stem + ".pts"))
    else:
        write_pts(os.path.join(dst_dir, stem + ".pts"), kp)


def prepare(w3d: str, ibug: str, private: str, out: str, tolerance: float = 1e-3) -> dict:
    if os.path.exists(out):
        raise FileExistsError(out)
    dirs = {s: find_dir(w3d, s) for s in SETS_3D}
    check = ibug_check(dirs["IBUG"], ibug)
    report = {"sources": {"w3d": os.path.abspath(w3d), "ibug": os.path.abspath(ibug),
                          "private": os.path.abspath(private) if private else ""},
              "tolerance_px": tolerance, "ibug_check": check,
              "source_note": ("300-W train (AFW, HELEN, LFPW train) and LFPW test are 300W-3D's 450 x 450 resampled "
                              "crops, with pt2d equal to the original 300-W annotation up to a per-image similarity "
                              "(see ibug_check). IBUG test uses the original images and .pts from ibug.zip."),
              "helen": "HELEN's test membership is not in 300W-3D; no list was downloaded; all of HELEN is train."}
    report["eval_crop_300w3d"] = crop_report(dirs)
    if "residual_max_px" not in check or check["residual_max_px"] > tolerance:
        report["written"] = False
        return report
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    counts = {}

    def take(src_dir, dst_rel, keep=lambda stem: True):
        n = 0
        for stem, mat in sorted(stems(src_dir, ".mat").items()):
            if not keep(stem):
                continue
            img = os.path.join(os.path.dirname(mat), stem + ".jpg")
            if not os.path.exists(img):
                raise FileNotFoundError(f"{mat} has no .jpg beside it")
            copy_pair(img, read_pt2d(mat), None, os.path.join(tmp, dst_rel))
            n += 1
        counts[dst_rel] = n

    take(dirs["AFW"], "afw")
    take(dirs["HELEN"], "helen/trainset")
    lfpw = stems(dirs["LFPW"], ".mat")
    bad = [s for s in lfpw if not LFPW_NAME.match(s)]
    if bad:
        raise ValueError(f"LFPW names without train/test: {bad[:5]}")
    take(dirs["LFPW"], "lfpw/trainset", lambda s: s.startswith("image_train_"))
    take(dirs["LFPW"], "lfpw/testset", lambda s: s.startswith("image_test_"))
    n = 0
    for stem, p in sorted(stems(ibug, ".pts").items()):
        img = os.path.splitext(p)[0] + ".jpg"
        if not os.path.exists(img):
            raise FileNotFoundError(f"{p} has no .jpg beside it")
        copy_pair(img, None, p, os.path.join(tmp, "ibug"))
        n += 1
    counts["ibug"] = n
    if private:
        for sub in ("01_Indoor", "02_Outdoor"):
            src = find_dir(private, sub)
            dst = os.path.join(tmp, "300W", sub)
            shutil.copytree(src, dst)
            counts["300W/" + sub] = len([f for f in os.listdir(dst) if f.lower().endswith((".png", ".jpg"))])
    report["counts"] = counts
    report["written"] = True
    with open(os.path.join(tmp, "PREP.json"), "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    os.replace(tmp, out)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--w3d", required=True, help="the 300W-3D directory (AFW, HELEN, LFPW, IBUG)")
    ap.add_argument("--ibug", required=True, help="ibug.zip, extracted: the original .jpg and .pts")
    ap.add_argument("--private", default="", help="300w.zip, extracted: 01_Indoor and 02_Outdoor")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerance", type=float, default=1e-3)
    ap.add_argument("--report", default="", help="also write the report here (it is in DIR/PREP.json when written)")
    a = ap.parse_args(argv)
    try:
        rep = prepare(a.w3d, a.ibug, a.private, a.out, a.tolerance)
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        print(f"prep_300w: {e}", file=sys.stderr)
        return 2
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1, sort_keys=True)
    print(json.dumps({"written": rep["written"], "ibug_check": rep["ibug_check"], "counts": rep.get("counts")}))
    return 0 if rep["written"] else 3


if __name__ == "__main__":
    sys.exit(main())
