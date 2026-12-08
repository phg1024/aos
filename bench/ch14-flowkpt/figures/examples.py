"""Ch 14's results-example figure data: what three archived checkpoints predict on held-out faces. Harness only.

    python3 -I -B examples.py --scratch S --out OUT --work WORK
        --model a-best ROUND SHA --model b-best ROUND SHA --model b-refused ROUND SHA
        --python PY --uuid GPU-... --sockfilter AOS_BIN [--hf-home DIR] [--data-300w DIR]
        [--limit-mib 9000] [--timeout 3600] [--device cuda]

Trusted code, like campaign/gate.py; no agent runs it or sees what it writes. ROUND is a round directory,
S/campaigns/NAME/rounds/NN-A. What is run is the gate's read-only archive of that round, ROUND/gate/archive
(predictor/ and checkpoint), and the checkpoint must hash to a sha256 that starts with SHA.

**The pool** is the final grade's items (S/hidden/manifests/final.json) that the selection draws from:
- 300-W test (300w/common, 300w/challenging) and 300-VW test (300vw/category1-3): the gate's own inputs,
  S/hidden/gate-frames/{inputs,labels}, byte for byte: the 300-VW frames are every 10th annotated frame of
  each test video, which are final.json items too;
- the 300-W private set (300w/private_indoor, 300w/private_outdoor), cut into WORK by testsets.build_inputs
  with the gate inputs' seed, crop size and margin. To show the cut is the gate's, 300w/common is cut the
  same way and must equal the gate's inputs and labels exactly.

**Predict.** Each archived predictor runs on both input directories through gate.run_predictor: confined,
under aos's socket filter, watched by memcap on the one card, as the gate runs it. Where the round kept the
gate's own predictions (ROUND/gate/pred), the largest difference from this run's, in crop pixels, is recorded.

**NME** per item is hidden/score.py's item_nme, the function score() sums.

**Selection** (SELECTION below, deterministic; ties go to the smaller key): six items, distinct, and no two
from the same 300-VW video. A rule with no candidate takes its fallback and says so (rule_met false).

**Output**, OUT (which must not exist; written to OUT.tmp, then renamed):
- items/<n>-<role>.jpg: the uint8 crop, JPEG quality 92, at its native size;
- examples.json: per item the ground truth and each model's 68 points in crop pixels, and each model's NME;
- SOURCE.json: the checkpoints and predictors (sha256), the code commit and file hashes, the inputs, the
  rule, the chosen items, and per subset and model the pool's size, median and mean NME.

Exit status: 0 written, 1 a predictor failed or the inputs differ, 2 usage, 3 infrastructure.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CH14 = os.path.dirname(HERE)
REFERENCE13 = os.path.normpath(os.path.join(CH14, "..", "tet-campaign", "reference"))
for p in (os.path.join(CH14, "campaign"), os.path.join(CH14, "hidden"), os.path.join(CH14, "start"), REFERENCE13):
    if p not in sys.path:
        sys.path.insert(0, p)

import gate  # noqa: E402
import refcommon  # noqa: E402
import score as scorer  # noqa: E402
import testsets  # noqa: E402
from flowkpt import geometry, splits  # noqa: E402

LABELS = ("a-best", "b-best", "b-refused")
SUBSETS = {"300w-test": ("300w/common", "300w/challenging"),
           "300vw-test": ("300vw/category1", "300vw/category2", "300vw/category3"),
           "300w-private": ("300w/private_indoor", "300w/private_outdoor")}
PRIVATE = SUBSETS["300w-private"]
HARD = 0.08  # score.py's failure threshold
JPEG_QUALITY = 92
SELECTION = {
    "pool": "300-W test and 300-VW test from the gate's inputs (300-VW: every 10th annotated frame of each test "
            "video), and the 300-W private set cut the same way; all are hidden/manifests/final.json items",
    "order": "picked in the order below; each pick excludes the items already picked and, for 300-VW, their videos",
    "typical": "per subset, each item's percentile rank of NME among the subset (0 best, 1 worst) for a-best and "
               "for b-best; the item with the smallest max(|rank_a - 0.5|, |rank_b - 0.5|): near both medians",
    "a_better": "per subset, among items with a-best NME at or below a-best's subset median and b-best NME above "
                "a-best's, the item whose (b-best NME - a-best NME) is at the 95th percentile of those "
                "differences (nearest rank); fallback: the largest difference in the subset",
    "hard": f"among 300-W test and 300-VW test, items whose NME is above {HARD} for all three models; the one whose "
            "smallest of the three NMEs is the lower median of those; fallback: the item with the largest "
            "smallest-of-three NME",
    "picks": [["typical", "300w-test"], ["typical", "300vw-test"], ["a_better", "300w-test"],
              ["a_better", "300vw-test"], ["hard", "300w-test+300vw-test"], ["typical", "300w-private"]],
}


class Failed(RuntimeError):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status


def load_json(path):
    with open(path) as f:
        return json.load(f)


def gate_record(scratch: str, round_dir: str):
    """What the gate recorded for the round (S/hidden/campaigns/NAME/scores/NN-A.json): its status and the
    two hashes only, or None where the round is not laid out as the driver lays it out."""
    rel = os.path.relpath(os.path.realpath(round_dir), os.path.realpath(os.path.join(scratch, "campaigns")))
    parts = rel.split(os.sep)
    if len(parts) != 3 or parts[1] != "rounds" or rel.startswith(".."):
        return None
    path = os.path.join(scratch, "hidden", "campaigns", parts[0], "scores", parts[2] + ".json")
    if not os.path.isfile(path):
        return None
    rec = load_json(path)
    return {k: rec.get(k) for k in ("status", "predictor_sha256", "checkpoint_sha256")}


def check_model(scratch: str, label: str, round_dir: str, prefix: str) -> dict:
    archive = os.path.join(round_dir, "gate", "archive")
    ck = os.path.join(archive, "checkpoint")
    if not os.path.isfile(os.path.join(archive, "predictor", "predict.py")) or not os.path.isfile(ck):
        raise Failed("refused", f"{label}: {archive} holds no predictor/predict.py and checkpoint")
    sha = refcommon.file_sha256(ck)
    if not sha.startswith(prefix.lower()):
        raise Failed("refused", f"{label}: the archived checkpoint is {sha[:12]}…, not {prefix}…")
    rec = {"round_dir": os.path.relpath(os.path.realpath(round_dir), os.path.realpath(scratch)),
           "checkpoint_sha256": sha, "predictor_tree_sha256": refcommon.tree_hash(os.path.join(archive, "predictor")),
           "gate_record": gate_record(scratch, round_dir)}
    g = rec["gate_record"]
    if g and (g.get("checkpoint_sha256") not in (None, sha) or g.get("predictor_sha256") not in
              (None, rec["predictor_tree_sha256"])):
        raise Failed("refused", f"{label}: the archive's hashes differ from the gate's record")
    return rec


def build_private(hidden: str, data_300w: str, work: str) -> dict:
    """Cuts the private set from final.json with the gate inputs' parameters, after checking that the same cut
    of 300w/common reproduces the gate's inputs and labels exactly."""
    gin, glab = os.path.join(hidden, "gate-frames", "inputs"), os.path.join(hidden, "gate-frames", "labels")
    info = load_json(os.path.join(glab, "inputs.json"))
    final_path = os.path.join(hidden, "manifests", "final.json")
    final = splits.load(final_path)
    params = {"seed": int(info["seed"]), "image_size": int(info["image_size"]), "margin": float(info["margin"])}

    def cut(sets, name):
        m = {"format": final.get("format"), "split": "test", "items": [it for it in final["items"] if it["set"] in sets]}
        if not m["items"]:
            raise Failed("refused", f"final.json has no items in {sets}")
        out, lab = os.path.join(work, name, "inputs"), os.path.join(work, name, "labels")
        testsets.build_inputs(m, data_300w, "", out, lab, seed=params["seed"], image_size=params["image_size"],
                              margin=params["margin"])
        return out, lab

    cin, clab = cut(("300w/common",), "check")
    f = testsets.set_file("300w/common")
    same = (np.array_equal(np.load(os.path.join(cin, f + ".npy")), np.load(os.path.join(gin, f + ".npy")))
            and load_json(os.path.join(cin, f + ".keys.json")) == load_json(os.path.join(gin, f + ".keys.json")))
    a, b = np.load(os.path.join(clab, f + ".npz")), np.load(os.path.join(glab, f + ".npz"))
    same = same and all(np.array_equal(a[k], b[k]) for k in ("keys", "orig", "box", "image_size"))
    if not same:
        raise Failed("refused", "cutting 300w/common from final.json does not reproduce the gate's inputs")
    pin, plab = cut(PRIVATE, "private")
    return {"gate_inputs": {"dir": "hidden/gate-frames", "manifest_sha256": info.get("manifest_sha256"), **params},
            "private": {"from": "hidden/manifests/final.json", "final_sha256": refcommon.file_sha256(final_path),
                        "sets": list(PRIVATE), **params},
            "crop_check": {"set": "300w/common", "items": int(len(a["keys"])), "identical": True},
            "dirs": {"gate": (gin, glab), "private": (pin, plab)}}


def predict_all(a, models: dict, dirs: dict, memcap=None, landlock=None, predict_fn=gate.predict) -> dict:
    """{label: {part: pred_dir}}; records each run's seconds and peak in models[label]["predict"]."""
    out = {}
    for label in LABELS:
        archive = os.path.join(models[label]["_round"], "gate", "archive")
        out[label] = {}
        models[label]["predict"] = {}
        for part, (inputs, _) in dirs.items():
            run = os.path.join(a.work, "pred", label, part)
            pred = os.path.join(run, "pred")
            os.makedirs(pred)
            status, reason, rec = gate.run_predictor(archive, inputs, pred, a, memcap=memcap, landlock=landlock,
                                                     predict_fn=predict_fn)
            if status != "ok":
                raise Failed(status, f"{label} on {part}: {reason}")
            models[label]["predict"][part] = {"seconds": rec.get("seconds"),
                                              "peak_mib": (rec.get("watch") or {}).get("peak_mib")}
            out[label][part] = pred
    return out


def item_table(preds: dict, dirs: dict) -> tuple:
    """(items, nme, points): items in pool order, [{"set", "key", "part", "i"}]; nme[label] an array over items;
    points[label] the (len(items), 68, 2) predictions in crop pixels."""
    items, nme, points = [], {label: [] for label in LABELS}, {label: [] for label in LABELS}
    for part, (_, labels) in dirs.items():
        info = load_json(os.path.join(labels, "inputs.json"))
        for label in LABELS:
            checked = scorer.score(preds[label][part], labels)
            if not checked["valid"]:
                raise Failed("refused", f"{label} on {part}: " + "; ".join(checked["problems"][:3]))
        for name in sorted(info["sets"]):
            f = testsets.set_file(name)
            lab = np.load(os.path.join(labels, f + ".npz"))
            for i, key in enumerate(lab["keys"].tolist()):
                items.append({"set": name, "key": key, "part": part, "i": i})
            for label in LABELS:
                p = np.load(os.path.join(preds[label][part], f + ".npy")).astype(np.float64)
                nme[label].extend(scorer.item_nme(p, lab).tolist())
                points[label].append(p)
    return (items, {k: np.asarray(v) for k, v in nme.items()},
            {k: np.concatenate(v) for k, v in points.items()})


def ranks(values: np.ndarray) -> np.ndarray:
    """Percentile rank in [0, 1], ties averaged."""
    order = np.argsort(values, kind="stable")
    r = np.empty(len(values))
    r[order] = np.arange(len(values))
    for v in np.unique(values):
        same = values == v
        r[same] = r[same].mean()
    return r / max(len(values) - 1, 1)


def select(items: list, nme: dict, videos: dict) -> list:
    """The six picks: [{"index", "role", "subset", "rule_met"}], per SELECTION."""
    subset_of = {s: name for name, sets in SUBSETS.items() for s in sets}
    keys = [it["key"] for it in items]
    taken, used_videos, picks = set(), set(), []

    def free(i):
        return i not in taken and (videos.get(keys[i]) is None or videos[keys[i]] not in used_videos)

    for rule, subset in SELECTION["picks"]:
        names = subset.split("+")
        pool = [i for i, it in enumerate(items) if subset_of.get(it["set"]) in names]
        if not pool:
            raise Failed("refused", f"no items in {subset}")
        idx = np.array(pool)

        def best(cands, score):  # cands index the pool: the smallest score, then the smallest key
            return min(cands, key=lambda k: (score[k], keys[pool[k]])) if cands else None
        a, b = nme["a-best"][idx], nme["b-best"][idx]
        cands = [k for k, i in enumerate(pool) if free(i)]
        met = True
        if rule == "typical":
            score = np.maximum(abs(ranks(a) - 0.5), abs(ranks(b) - 0.5))
            k = best(cands, score)
        elif rule == "a_better":
            diff = b - a
            ok = [k for k in cands if a[k] <= np.median(a) and diff[k] > 0]
            if ok:
                d = np.sort(diff[ok])
                target = d[min(len(d) - 1, int(np.ceil(0.95 * len(d))) - 1)]
                k = best(ok, abs(diff - target))
            else:
                met, k = False, best(cands, -diff)
        else:
            low = np.minimum(np.minimum(a, b), nme["b-refused"][idx])
            ok = [k for k in cands if low[k] > HARD]
            if ok:
                d = np.sort(low[ok])
                k = best(ok, abs(low - d[(len(d) - 1) // 2]))
            else:
                met, k = False, best(cands, -low)
        if k is None:
            raise Failed("refused", f"no item left for {rule} in {subset}")
        i = pool[k]
        taken.add(i)
        if videos.get(keys[i]) is not None:
            used_videos.add(videos[keys[i]])
        picks.append({"index": i, "role": rule, "subset": subset_of[items[i]["set"]], "rule_met": met})
    return picks


def write_output(a, items, nme, points, picks, dirs, models, inputs_rec, by_key, reproduced) -> dict:
    from PIL import Image
    tmp = a.out + ".tmp"
    os.makedirs(os.path.join(tmp, "items"))
    chosen = []
    for n, p in enumerate(picks, 1):
        it = items[p["index"]]
        inputs, labels = dirs[it["part"]]
        f = testsets.set_file(it["set"])
        crop = np.load(os.path.join(inputs, f + ".npy"), mmap_mode="r")[it["i"]]
        lab = np.load(os.path.join(labels, f + ".npz"))
        size = int(lab["image_size"])
        if crop.shape != (3, size, size) or crop.dtype != np.uint8:
            raise Failed("refused", f"{it['key']}: crop {crop.shape} {crop.dtype}")
        image = f"items/{n}-{p['role'].replace('_', '-')}.jpg"
        Image.fromarray(np.ascontiguousarray(np.asarray(crop).transpose(1, 2, 0))).save(
            os.path.join(tmp, image), quality=JPEG_QUALITY)
        src = by_key.get(it["key"], {})
        chosen.append({
            "n": n, "role": p["role"], "rule_met": p["rule_met"], "subset": p["subset"], "set": it["set"],
            "key": it["key"], **{k: src[k] for k in ("video", "frame") if k in src},
            "image": image, "crop_size": size,
            "ground_truth": np.round(geometry.to_crop(lab["orig"][it["i"]], lab["box"][it["i"]], size), 3).tolist(),
            "predictions": {label: np.round(points[label][p["index"]], 3).tolist() for label in LABELS},
            "nme": {label: float(nme[label][p["index"]]) for label in LABELS}})
    splits.write_json(os.path.join(tmp, "examples.json"), {"format": "aos-ch14-examples-1", "items": chosen})
    summary = {}
    for name, sets in SUBSETS.items():
        idx = [i for i, it in enumerate(items) if it["set"] in sets]
        summary[name] = {"items": len(idx), **{label: {"median_nme": float(np.median(nme[label][idx])),
                                                       "mean_nme": float(np.mean(nme[label][idx]))}
                                               for label in LABELS}}
    commit = os.path.join(CH14, "..", "..", "COMMIT")
    source = {
        "format": "aos-ch14-examples-source-1",
        "code": {"commit": load_json(commit) if os.path.isfile(commit) else None,
                 "sha256": {os.path.relpath(p, CH14): refcommon.file_sha256(p) for p in (
                     os.path.abspath(__file__), os.path.join(CH14, "hidden", "score.py"),
                     os.path.join(CH14, "hidden", "testsets.py"), os.path.join(CH14, "campaign", "gate.py"))}},
        "models": {label: {k: v for k, v in models[label].items() if not k.startswith("_")}
                   | {"gate_pred_max_abs_diff_px": reproduced[label]} for label in LABELS},
        "inputs": {k: v for k, v in inputs_rec.items() if k != "dirs"},
        "selection": SELECTION,
        "chosen": [{"n": c["n"], "role": c["role"], "rule_met": c["rule_met"], "subset": c["subset"], "set": c["set"],
                    "key": c["key"], "image": c["image"]} for c in chosen],
        "pool": summary,
        "metric": "hidden/score.py item_nme: NME by the outer eye corners, in the original image's pixels",
        "jpeg_quality": JPEG_QUALITY,
    }
    splits.write_json(os.path.join(tmp, "SOURCE.json"), source)
    os.rename(tmp, a.out)
    return source


def reproduced_gate(models: dict, preds: dict, dirs: dict) -> dict:
    """Per model, the largest |this run - the gate's own prediction| in crop pixels, per gate set; None where
    the round kept no gate predictions."""
    out = {}
    for label in LABELS:
        gp = os.path.join(models[label]["_round"], "gate", "pred")
        info = load_json(os.path.join(dirs["gate"][1], "inputs.json"))
        if not os.path.isdir(gp):
            out[label] = None
            continue
        diffs = {}
        for name in sorted(info["sets"]):
            f = testsets.set_file(name) + ".npy"
            if os.path.isfile(os.path.join(gp, f)):
                diffs[name] = float(np.max(np.abs(np.load(os.path.join(gp, f)).astype(np.float64)
                                                  - np.load(os.path.join(preds[label]["gate"], f)))))
        out[label] = diffs or None
    return out


def run(a, memcap=None, landlock=None, predict_fn=gate.predict) -> dict:
    hidden = os.path.join(a.scratch, "hidden")
    for p in (a.out, a.out + ".tmp", a.work):
        if os.path.exists(p):
            raise FileExistsError(p)
    given = {m[0]: m for m in a.model}
    if sorted(given) != sorted(LABELS) or len(a.model) != len(LABELS):
        raise ValueError(f"--model must be given once for each of {', '.join(LABELS)}")
    models = {}
    for label in LABELS:
        _, round_dir, prefix = given[label]
        if not (8 <= len(prefix) <= 64 and all(c in "0123456789abcdefABCDEF" for c in prefix)):
            raise ValueError(f"{label}: the sha prefix must be 8 to 64 hex digits")
        models[label] = check_model(a.scratch, label, round_dir, prefix) | {"_round": round_dir}
    os.makedirs(a.work)
    inputs_rec = build_private(hidden, a.data_300w, a.work)
    dirs = inputs_rec["dirs"]
    preds = predict_all(a, models, dirs, memcap, landlock, predict_fn)
    items, nme, points = item_table(preds, dirs)
    final = splits.load(os.path.join(hidden, "manifests", "final.json"))
    by_key = {it["key"]: it for it in final["items"]}
    missing = [it["key"] for it in items if it["key"] not in by_key]
    if missing:
        raise Failed("refused", f"{len(missing)} pool items are not in final.json, e.g. {missing[0]}")
    videos = {it["key"]: by_key[it["key"]].get("video") for it in items}
    picks = select(items, nme, videos)
    return write_output(a, items, nme, points, picks, dirs, models, inputs_rec, by_key,
                        reproduced_gate(models, preds, dirs))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", nargs=3, action="append", required=True, metavar=("LABEL", "ROUND", "SHA"))
    ap.add_argument("--data-300w", default="", help="the prepared 300-W tree (default S/data/300W-prep)")
    ap.add_argument("--python", required=True)
    ap.add_argument("--uuid", required=True)
    ap.add_argument("--sockfilter", required=True)
    ap.add_argument("--hf-home", default="")
    ap.add_argument("--limit-mib", type=float, default=9000)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--device", default="cuda", help="cpu only for tests")
    a = ap.parse_args(argv)
    a.data_300w = a.data_300w or os.path.join(a.scratch, "data", "300W-prep")
    try:
        src = run(a)
    except (FileExistsError, ValueError) as e:
        print(f"examples: {e}", file=sys.stderr)
        return 2
    except Failed as e:
        print(f"examples: {e.status}: {e}", file=sys.stderr)
        return 3 if e.status == "infrastructure" else 1
    print(json.dumps({"out": a.out, "chosen": [(c["role"], c["subset"], c["key"], c["rule_met"]) for c in src["chosen"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
