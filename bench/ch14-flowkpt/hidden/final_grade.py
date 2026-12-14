"""Book's final grade for one Ch 14 candidate: its archived predictor over every hidden test item. Trusted.

    python3 -I -B final_grade.py --scratch S --round CAMPAIGN/NN-A --sha SHA --out S/hidden/final-grade/NAME
        --python PY --uuid GPU-... --sockfilter AOS_BIN [--hf-home DIR] [--limit-mib 9000] [--timeout 7200]
        [--device cuda]

The definition is reports/ch14-window-rerun/FINAL-GRADE.md, committed before any candidate was graded. In
short:

1. **The candidate** is what the gate judged: S/campaigns/CAMPAIGN/rounds/NN-A/gate/archive (predictor/ and
   checkpoint). The checkpoint must hash to a sha256 starting with SHA, and the archive's hashes must equal the
   gate's record S/hidden/campaigns/CAMPAIGN/scores/NN-A.json, whose status must be "accepted".
2. **The inputs** are S/hidden/final-frames (place_frames.py --final): every item of final.json, cut exactly as
   the gate's inputs were. Every file must hash as S/hidden/PLACE-FINAL.json records, and the sets must hold
   place_frames.FINAL_COUNTS items.
3. **Predict** through campaign/gate.py's run_predictor, unchanged: Landlock, aos's socket filter with the
   card's device files only (an allow_gpu run's filter), memcap on the one card --uuid names, the child's
   CUDA_VISIBLE_DEVICES set to that UUID, its process group killed at --timeout.
4. **Score** with hidden/score.py: score() for the contract (a missing set, a wrong shape or a non-finite value
   is a refusal), and item_nme for each item's NME. Nothing about the metric is new here.
5. **Consistency.** On the gate's items alone, this run must reproduce the gate:
   - the gate's own per-item NME is recomputed from the round's kept predictions (ROUND/gate/pred) and
     S/hidden/gate-frames/labels; its per-set NME and gate scalar must equal the gate's record (REPRO_TOL);
   - this run's NME on each gate item must equal that item's gate NME within ITEM_TOL, and this run's per-set
     NME over the gate items, and the gate scalar from them, must equal the gate's record within SET_TOL.
   Any difference beyond these stops the grade: status "mismatch", and no final number is written.
6. **Grade**, written only when everything above held:
   - pooled NME, AUC@0.08 and FR@0.08 over all 122,237 items (metrics.by_set's "all");
   - NME, AUC and FR per set (the seven sets);
   - final_scalar = NME over the 959 300-W items (common, challenging, private indoor and outdoor, pooled) / 2
     + mean of the three 300-VW categories' NME / 2;
   - gate_style_scalar = score.gate_scalar over the final run's sets: (300w/test, 359 items, + the mean of the
     three full 300-VW categories) / 2, for comparison.

**Output**, OUT (which must be under S/hidden and must not exist; written to OUT.tmp, renamed at the end):
- grade.json: the status, the candidate and its hashes, the inputs' record hash, the predict record, the
  consistency check and, when graded, the grade;
- items.npz: keys, sets and this run's per-item NME (graded only);
- pred/: this run's predictions; predict.stdout and predict.stderr.

Exit status: 0 graded, 1 refused or mismatch, 3 infrastructure, 2 usage.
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
for p in (HERE, os.path.join(CH14, "campaign"), os.path.join(CH14, "start"), REFERENCE13):
    if p not in sys.path:
        sys.path.insert(0, p)

import gate  # noqa: E402
import place_frames  # noqa: E402
import refcommon  # noqa: E402
import score as scorer  # noqa: E402
import testsets  # noqa: E402
from flowkpt import metrics, splits  # noqa: E402

FORMAT = "aos-ch14-final-grade-1"
THRESHOLD = 0.08
W300 = ("300w/common", "300w/challenging", "300w/private_indoor", "300w/private_outdoor")
VW = scorer.VW_CATEGORIES
# The tolerances of the consistency check (FINAL-GRADE.md). The gate's own predictions rescored by the same code
# are the same numbers but for summation order; this run's predictions may differ from the gate's in the last
# bits, since each gate item shares its batch with other items here than in the gate.
REPRO_TOL = 1e-12
ITEM_TOL = 1e-4
SET_TOL = 1e-5
EXIT = {"graded": 0, "refused": 1, "mismatch": 1, "infrastructure": 3}


class Stop(Exception):
    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def parse_round(spec: str) -> tuple:
    parts = spec.split("/")
    if (len(parts) != 2 or not parts[0] or parts[0].startswith(".") or "." in parts[1]
            or not parts[1].replace("-", "").isdigit()):
        raise ValueError(f"--round must be CAMPAIGN/NN-A, got {spec!r}")
    return parts[0], parts[1]


def check_candidate(scratch: str, campaign: str, rnd: str, prefix: str) -> dict:
    round_dir = os.path.join(scratch, "campaigns", campaign, "rounds", rnd)
    archive = os.path.join(round_dir, "gate", "archive")
    ck = os.path.join(archive, "checkpoint")
    if not os.path.isfile(os.path.join(archive, "predictor", "predict.py")) or not os.path.isfile(ck):
        raise Stop("refused", f"{archive} holds no predictor/predict.py and checkpoint")
    sha = refcommon.file_sha256(ck)
    if not sha.startswith(prefix.lower()):
        raise Stop("refused", f"the archived checkpoint is {sha[:16]}…, not {prefix}…")
    tree = refcommon.tree_hash(os.path.join(archive, "predictor"))
    scores_path = os.path.join(scratch, "hidden", "campaigns", campaign, "scores", rnd + ".json")
    if not os.path.isfile(scores_path):
        raise Stop("refused", f"no gate record {os.path.relpath(scores_path, scratch)}")
    rec = load_json(scores_path)
    if rec.get("status") != "accepted":
        raise Stop("refused", f"the gate did not accept this round ({rec.get('status')})")
    if rec.get("checkpoint_sha256") != sha or rec.get("predictor_sha256") != tree:
        raise Stop("refused", "the archive's hashes differ from the gate's record")
    return {"campaign": campaign, "round": rnd, "round_dir": round_dir, "archive": archive,
            "checkpoint_sha256": sha, "predictor_sha256": tree, "gate_record": rec,
            "gate_record_sha256": refcommon.file_sha256(scores_path)}


def check_inputs(hidden: str, expected: dict) -> dict:
    """The final cut as place_frames.py --final recorded it: every file's hash, and the counts."""
    record = os.path.join(hidden, "PLACE-FINAL.json")
    final_dir = os.path.join(hidden, "final-frames")
    if not os.path.isfile(record) or not os.path.isdir(final_dir):
        raise Stop("refused", "no final cut (S/hidden/final-frames, PLACE-FINAL.json): place --final first")
    rec = load_json(record)
    if rec.get("sets") != dict(sorted(expected.items())):
        raise Stop("refused", f"the final cut holds {rec.get('sets')}, not {dict(sorted(expected.items()))}")
    found = place_frames.file_hashes(final_dir)
    if found != rec.get("files"):
        differ = sorted(set(found) ^ set(rec.get("files") or {}) | {k for k in found if found[k] != (rec.get("files") or {}).get(k)})
        raise Stop("refused", f"the final cut differs from PLACE-FINAL.json: {differ[:3]}")
    info = load_json(os.path.join(final_dir, "labels", "inputs.json"))
    if info.get("sets") != dict(sorted(expected.items())):
        raise Stop("refused", f"the final labels hold {info.get('sets')}")
    return {"dir": final_dir, "record_sha256": refcommon.file_sha256(record), "items": sum(expected.values())}


def per_item(pred_dir: str, labels: str) -> dict:
    """{set: (keys, nme)}: score.item_nme per set, in the labels' order. The caller has checked the contract."""
    info = load_json(os.path.join(labels, "inputs.json"))
    out = {}
    for name in sorted(info["sets"]):
        f = testsets.set_file(name)
        lab = np.load(os.path.join(labels, f + ".npz"))
        pred = np.load(os.path.join(pred_dir, f + ".npy"), allow_pickle=False).astype(np.float64)
        out[name] = (lab["keys"].tolist(), scorer.item_nme(pred, lab))
    return out


def close(a: float, b: float, tol: float) -> bool:
    return abs(float(a) - float(b)) <= tol


def consistency(cand: dict, hidden: str, final_items: dict) -> dict:
    """Section 5 of the docstring. Returns the record; "ok" says whether it held."""
    g = cand["gate_record"]
    glabels = os.path.join(hidden, "gate-frames", "labels")
    gpred = os.path.join(cand["round_dir"], "gate", "pred")
    rec = {"item_tol": ITEM_TOL, "set_tol": SET_TOL, "repro_tol": REPRO_TOL, "problems": []}
    gsets = g.get("sets") or {}
    sets_gate = sorted(load_json(os.path.join(glabels, "inputs.json"))["sets"])
    rescored = scorer.score(gpred, glabels, gate=True) if os.path.isdir(gpred) else None
    if rescored is None or not rescored["valid"]:
        rec["problems"].append("the round kept no valid gate predictions (gate/pred): per-item check impossible")
        return dict(rec, ok=False)
    rec["gate_rescored"] = {"gate": rescored["gate"], "max_set_diff": max(
        abs(rescored["sets"][s]["nme"] - gsets[s]["nme"]) for s in sets_gate)}
    if not close(rescored["gate"], g["gate"], REPRO_TOL) or rec["gate_rescored"]["max_set_diff"] > REPRO_TOL:
        rec["problems"].append("the gate's kept predictions do not rescore to the gate's record")
    gate_items = per_item(gpred, glabels)
    final_index = {name: {k: i for i, k in enumerate(keys)} for name, (keys, _) in final_items.items()}
    values, names, worst, identical, n = [], [], 0.0, 0, 0
    for name in sets_gate:
        keys, gnme = gate_items[name]
        idx = [final_index[name].get(k) for k in keys]
        if name not in final_items or any(i is None for i in idx):
            rec["problems"].append(f"{name}: gate items missing from the final run")
            continue
        fnme = final_items[name][1][np.asarray(idx)]
        d = np.abs(fnme - gnme)
        worst = max(worst, float(d.max()))
        identical += int((d == 0).sum())
        n += len(d)
        values.extend(fnme.tolist())
        names.extend([name] * len(fnme))
    rec.update(gate_items=n, items_identical=identical, max_item_diff=worst)
    if worst > ITEM_TOL:
        rec["problems"].append(f"an item's NME differs from the gate's by {worst:.3g} > {ITEM_TOL:g}")
    if names:
        sub = metrics.by_set(values, names, THRESHOLD)
        set_diff = {s: abs(sub[s]["nme"] - gsets[s]["nme"]) for s in sets_gate if s in sub}
        rec["max_set_diff"] = max(set_diff.values())
        try:
            rec["gate_scalar_diff"] = abs(scorer.gate_scalar(sub) - g["gate"])
        except ValueError as e:
            rec["problems"].append(str(e))
        else:
            if rec["gate_scalar_diff"] > SET_TOL:
                rec["problems"].append(f"the gate scalar on the gate items differs by {rec['gate_scalar_diff']:.3g}")
        if rec["max_set_diff"] > SET_TOL:
            rec["problems"].append(f"a gate set's NME differs from the gate's by {rec['max_set_diff']:.3g} > {SET_TOL:g}")
    return dict(rec, ok=not rec["problems"])


def grade(sets: dict, final_items: dict) -> dict:
    w = np.concatenate([final_items[s][1] for s in W300])
    vw_mean = float(np.mean([sets[c]["nme"] for c in VW]))
    w959 = metrics.summarize(w, THRESHOLD)
    return {"pooled": sets["all"], "sets": {s: sets[s] for s in W300 + VW},
            "300w_959": w959, "300vw_category_mean_nme": vw_mean,
            "final_scalar": w959["nme"] / 2 + vw_mean / 2,
            "gate_style_scalar": scorer.gate_scalar(sets)}


def run(a, expected: dict = place_frames.FINAL_COUNTS, memcap=None, landlock=None, predict_fn=gate.predict) -> dict:
    hidden = os.path.realpath(os.path.join(a.scratch, "hidden"))
    out = os.path.abspath(a.out)
    if os.path.commonpath([hidden, os.path.realpath(os.path.dirname(out))]) != hidden:
        raise ValueError(f"--out must be under {hidden}: the grade is hidden")
    tmp = out + ".tmp"
    for p in (out, tmp):
        if os.path.exists(p):
            raise FileExistsError(p)
    campaign, rnd = parse_round(a.round)
    if not (8 <= len(a.sha) <= 64 and all(c in "0123456789abcdefABCDEF" for c in a.sha)):
        raise ValueError("--sha must be 8 to 64 hex digits")
    os.makedirs(tmp)
    result = {"format": FORMAT, "status": "refused", "reason": "", "candidate": {"round": a.round, "sha": a.sha}}

    def finish(status: str, reason: str = "") -> dict:
        result.update(status=status, reason=reason)
        splits.write_json(os.path.join(tmp, "grade.json"), result)
        os.replace(tmp, out)
        return result

    try:
        cand = check_candidate(a.scratch, campaign, rnd, a.sha)
        result["candidate"].update({k: cand[k] for k in ("campaign", "round", "checkpoint_sha256", "predictor_sha256",
                                                         "gate_record_sha256")})
        inputs = check_inputs(hidden, expected)
        result["inputs"] = {"record_sha256": inputs["record_sha256"], "items": inputs["items"]}
        pred = os.path.join(tmp, "pred")
        os.makedirs(pred)
        # The child reads final-frames/inputs only, never the labels beside it (gate.run_predictor's read grant).
        status, reason, rec = gate.run_predictor(cand["archive"], os.path.join(inputs["dir"], "inputs"), pred, a,
                                                 memcap=memcap, landlock=landlock, predict_fn=predict_fn)
        if rec is not None:
            result["predict"] = rec
        if status != "ok":
            raise Stop(status, reason)
        labels = os.path.join(inputs["dir"], "labels")
        scored = scorer.score(pred, labels)
        if not scored["valid"]:
            raise Stop("refused", "predictions break the contract: " + "; ".join(scored["problems"][:5]))
        final_items = per_item(pred, labels)
        if sum(len(k) for k, _ in final_items.values()) != inputs["items"]:
            raise Stop("refused", "the scored items are not the final cut's")
        check = consistency(cand, hidden, final_items)
        result["consistency"] = check
        if not check["ok"]:
            raise Stop("mismatch", "; ".join(check["problems"][:3]))
        result["grade"] = grade(scored["sets"], final_items)
        keys = [k for s in sorted(final_items) for k in final_items[s][0]]
        sets = [s for s in sorted(final_items) for _ in final_items[s][0]]
        np.savez(os.path.join(tmp, "items.npz"), keys=np.array(keys), sets=np.array(sets),
                 nme=np.concatenate([final_items[s][1] for s in sorted(final_items)]))
        return finish("graded")
    except Stop as e:
        return finish(e.status, str(e))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--round", required=True, help="CAMPAIGN/NN-A")
    ap.add_argument("--sha", required=True, help="the archived checkpoint's sha256, or a prefix of 8 or more")
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--uuid", required=True)
    ap.add_argument("--sockfilter", required=True, help="the aos binary, whose socket filter the predict child runs under")
    ap.add_argument("--hf-home", default="")
    ap.add_argument("--limit-mib", type=float, default=9000)
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--device", default="cuda", help="cpu only for tests")
    a = ap.parse_args(argv)
    try:
        r = run(a)
    except (FileExistsError, ValueError) as e:
        print(f"final_grade: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"out": a.out, "status": r["status"], "reason": r["reason"]}))
    return EXIT[r["status"]]


if __name__ == "__main__":
    sys.exit(main())
