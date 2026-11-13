"""How well a Blender scene's train cameras cover each test view. Standard library only.

    python3 -I coverage.py SCENE_DIR [--within 15]

Reads SCENE_DIR/transforms_train.json and transforms_test.json and prints one
JSON report: for the scene, the cameras' distance and elevation ranges, the
largest gap between train azimuths and the nearest-train angle's median, p90
and max over the test views; for each test view, in the file's order (its
index is the view's index in the fit report's psnr_per_view), its name,
elevation, azimuth and distance, the nearest train camera and the angle to it,
and how many train cameras lie within --within degrees.

A camera's position is the translation of its transform_matrix. Elevation is
its angle above the z = 0 plane, azimuth its angle about z from +x, both in
degrees, and the angle between two cameras is the angle between their
directions from the origin. Every NeRF synthetic camera looks at the origin;
the report gives each camera's largest off-axis angle so that this can be
seen. Exit status: 0, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

WITHIN = 15.0


def camera(frame: dict) -> dict:
    """Position, unit direction from the origin, distance, elevation, azimuth and off-axis angle."""
    m = frame["transform_matrix"]
    pos = [m[0][3], m[1][3], m[2][3]]
    dist = math.sqrt(sum(v * v for v in pos))
    unit = [v / dist for v in pos]
    # OpenGL: the camera looks down its -z axis.
    look = [-m[0][2], -m[1][2], -m[2][2]]
    norm = math.sqrt(sum(v * v for v in look))
    off = math.degrees(math.acos(max(-1.0, min(1.0, -sum(a * b for a, b in zip(look, unit)) / norm))))
    return {"name": Path(frame["file_path"]).name, "unit": unit, "distance": dist,
            "elevation": math.degrees(math.asin(max(-1.0, min(1.0, unit[2])))),
            "azimuth": math.degrees(math.atan2(unit[1], unit[0])) % 360.0, "off_axis": off}


def angle(a: list, b: list) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b))))))


def largest_azimuth_gap(azimuths: list) -> float:
    s = sorted(azimuths)
    return max(b - a for a, b in zip(s, s[1:] + [s[0] + 360.0]))


def percentile(values: list, q: float) -> float:
    """Linear interpolation between ranks, as numpy's default."""
    s = sorted(values)
    pos = (len(s) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def coverage(train_frames: list, test_frames: list, within: float = WITHIN) -> dict:
    train = [camera(f) for f in train_frames]
    test = [camera(f) for f in test_frames]
    views = []
    for i, c in enumerate(test):
        angles = [angle(c["unit"], t["unit"]) for t in train]
        j = min(range(len(train)), key=angles.__getitem__)
        views.append({"index": i, "name": c["name"], "elevation": c["elevation"], "azimuth": c["azimuth"],
                      "distance": c["distance"], "nearest_train": j, "nearest_train_name": train[j]["name"],
                      "nearest_train_angle": angles[j], "nearest_train_elevation": train[j]["elevation"],
                      "train_within": sum(a < within for a in angles)})
    nearest = [v["nearest_train_angle"] for v in views]

    def summary(cams):
        return {"cameras": len(cams), "distance": [min(c["distance"] for c in cams), max(c["distance"] for c in cams)],
                "elevation": [min(c["elevation"] for c in cams), max(c["elevation"] for c in cams)],
                "elevation_median": percentile([c["elevation"] for c in cams], 50),
                "largest_azimuth_gap": largest_azimuth_gap([c["azimuth"] for c in cams]),
                "off_axis_max": max(c["off_axis"] for c in cams)}

    return {"within_degrees": within, "train": summary(train), "test": summary(test),
            "nearest_train_angle": {"median": percentile(nearest, 50), "p90": percentile(nearest, 90),
                                    "max": max(nearest)},
            "views": views}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scene_dir")
    ap.add_argument("--within", type=float, default=WITHIN, help="degrees (default 15)")
    args = ap.parse_args(argv)
    scene = Path(args.scene_dir)
    try:
        frames = {s: json.loads((scene / f"transforms_{s}.json").read_text())["frames"] for s in ("train", "test")}
    except (OSError, ValueError, KeyError) as e:
        print(f"coverage: {e}", file=sys.stderr)
        return 2
    report = coverage(frames["train"], frames["test"], args.within)
    report["scene"] = scene.name
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
