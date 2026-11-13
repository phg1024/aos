"""Tests for the Phase 0 scripts and the shared scene and quality modules.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_*.py'

Nothing here needs a GPU, PyTorch or gsplat; train_blender.py is tested for
its recipe and its numpy parts only.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import stat
import sys
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import convolve2d

CAMPAIGN = Path(__file__).resolve().parents[1]
for p in (CAMPAIGN / "reference", CAMPAIGN / "node", CAMPAIGN / "phase0" / "data", CAMPAIGN / "phase0" / "gsplat",
          CAMPAIGN / "phase0" / "env"):
    sys.path.insert(0, str(p))

import blender  # noqa: E402
import coverage  # noqa: E402
import quality  # noqa: E402
import summarize  # noqa: E402
import toolchain_check  # noqa: E402
import render_gaussians  # noqa: E402
import train_blender  # noqa: E402
import unpack  # noqa: E402
import visuals  # noqa: E402
import windows  # noqa: E402


def png_bytes(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def orbit_c2w_gl(angle: float, radius: float = 4.0) -> list[list[float]]:
    """A Blender camera on a circle around the origin, looking at it (OpenGL axes)."""
    pos = np.array([radius * math.cos(angle), radius * math.sin(angle), 0.5])
    back = pos / np.linalg.norm(pos)  # the camera looks down -z, so +z points away from the target
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, back, pos
    return m.tolist()


def write_scene_files(add, scene: str, size: int = 8, counts=None) -> None:
    """A tiny scene in the zip's layout, through add(relative path, bytes)."""
    counts = counts or unpack.FRAMES
    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[: size // 2, :, :] = (255, 0, 0, 255)
    image = png_bytes(rgba)
    for split in ("train", "test", "val"):
        n = counts.get(split, 2)
        frames = [{"file_path": f"./{split}/r_{i}", "transform_matrix": orbit_c2w_gl(i)} for i in range(n)]
        add(f"{scene}/transforms_{split}.json", json.dumps({"camera_angle_x": 0.69, "frames": frames}).encode())
        for i in range(n):
            add(f"{scene}/{split}/r_{i}.png", image)


class BlenderTest(unittest.TestCase):
    def test_intrinsics_center_and_focal(self):
        K = blender.intrinsics(0.6911112070083618, 400, 400)
        self.assertAlmostEqual(K[0, 2], 200.0)
        self.assertAlmostEqual(K[1, 2], 200.0)
        self.assertAlmostEqual(K[0, 0], 0.5 * 400 / math.tan(0.5 * 0.6911112070083618))
        self.assertAlmostEqual(K[0, 0], K[1, 1])

    def test_opencv_camera_sees_the_target_in_front(self):
        c2w = blender.opengl_to_opencv(np.array(orbit_c2w_gl(0.3)))
        w2c = np.linalg.inv(c2w)
        origin_cam = w2c @ np.array([0.0, 0.0, 0.0, 1.0])
        self.assertGreater(origin_cam[2], 3.5)  # in front, along +z
        self.assertAlmostEqual(origin_cam[0], 0.0, places=6)
        # World up projects upward in the image, which is -y in OpenCV.
        up_cam = w2c @ np.array([0.0, 0.0, 1.0, 1.0])
        self.assertLess(up_cam[1] - origin_cam[1], 0.0)

    def test_composite_on_white_then_box_average(self):
        rgba = np.zeros((4, 4, 4), np.uint8)
        rgba[0, 0] = (255, 0, 0, 255)  # opaque red, the rest transparent: white
        rgba[0, 1] = (0, 0, 255, 0)  # transparent: its color must not leak
        out = blender.composite_and_downsample(rgba, 2)
        self.assertEqual(out.shape, (2, 2, 3))
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out[0, 0], [255, 191, 191])  # (1 + 3 * 1) / 4 and (0 + 3) / 4 of 255
        np.testing.assert_array_equal(out[1, 1], [255, 255, 255])

    def test_half_alpha_is_premultiplied(self):
        rgba = np.full((2, 2, 4), (0, 0, 0, 128), np.uint8)
        out = blender.composite_and_downsample(rgba, 1)
        np.testing.assert_array_equal(out[0, 0], [127, 127, 127])

    def test_refuses_sizes_that_do_not_divide(self):
        with self.assertRaises(ValueError):
            blender.composite_and_downsample(np.zeros((6, 6, 4), np.uint8), 4)
        with self.assertRaises(ValueError):
            blender.composite_and_downsample(np.zeros((4, 4, 3), np.uint8), 2)

    def test_load_split(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def add(rel, data):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(data)

            write_scene_files(add, "lego", size=8, counts={"train": 3, "test": 2})
            split = blender.load_split(root / "lego", "train", size=4)
            self.assertEqual(split.images.shape, (3, 4, 4, 3))
            self.assertEqual(split.names[0], "train/r_0.png")
            np.testing.assert_array_equal(split.images[0, 0, 0], [255, 0, 0])
            np.testing.assert_array_equal(split.images[0, 3, 0], [255, 255, 255])
            np.testing.assert_allclose(split.w2c @ split.c2w, np.broadcast_to(np.eye(4), (3, 4, 4)), atol=1e-12)
            self.assertAlmostEqual(split.K[0, 2], 2.0)
            cams = blender.load_split(root / "lego", "test", size=4, with_images=False)
            self.assertEqual(cams.images.shape[0], 0)
            self.assertEqual(cams.c2w.shape, (2, 4, 4))

    def test_scene_scale(self):
        c2w = np.stack([np.eye(4)] * 3)
        c2w[0, :3, 3], c2w[1, :3, 3], c2w[2, :3, 3] = (1, 0, 0), (-1, 0, 0), (0, 3, 0)
        self.assertAlmostEqual(blender.scene_scale(c2w), 2.0)  # the mean is (0, 1, 0)


def look_at_frame(name: str, elevation: float, azimuth: float, radius: float = 4.0311) -> dict:
    """A Blender frame (OpenGL camera axes) at elevation/azimuth degrees, looking at the origin."""
    e, a = math.radians(elevation), math.radians(azimuth)
    pos = radius * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    back = pos / np.linalg.norm(pos)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, back, pos
    return {"file_path": f"./{name}", "transform_matrix": m.tolist()}


class CoverageTest(unittest.TestCase):
    # Train: a ring at 30 degrees elevation every 10 degrees of azimuth, missing 100..170: a 90 degree gap.
    TRAIN = [look_at_frame(f"train/r_{i}", 30.0, a) for i, a in enumerate(a for a in range(0, 360, 10)
                                                                        if not 90 < a < 180)]
    # Test: in the gap's middle, on a train camera, and below the ring.
    TEST = [look_at_frame("test/r_0", 30.0, 135.0), look_at_frame("test/r_1", 30.0, 20.0),
            look_at_frame("test/r_2", 5.0, 20.0)]

    def test_known_gap_and_nearest_angles(self):
        r = coverage.coverage(self.TRAIN, self.TEST)
        self.assertAlmostEqual(r["train"]["largest_azimuth_gap"], 90.0, places=6)
        self.assertEqual(r["train"]["cameras"], 28)  # 36 azimuths less the 8 from 100 to 170
        gap, on, below = r["views"]
        # Two directions at elevation e, 45 degrees of azimuth apart: cos = sin^2 e + cos^2 e cos 45.
        e = math.radians(30.0)
        want = math.degrees(math.acos(math.sin(e) ** 2 + math.cos(e) ** 2 * math.cos(math.radians(45.0))))
        self.assertAlmostEqual(gap["nearest_train_angle"], want, places=6)
        self.assertIn(gap["nearest_train_name"], ("r_9", "r_10"))  # azimuth 90 or 180
        self.assertEqual(gap["train_within"], 0)
        self.assertAlmostEqual(on["nearest_train_angle"], 0.0, places=5)
        self.assertEqual(on["nearest_train_name"], "r_2")
        self.assertEqual(on["train_within"], 3)  # azimuth 10, 20 and 30
        self.assertAlmostEqual(below["nearest_train_angle"], 25.0, places=6)
        self.assertAlmostEqual(below["elevation"], 5.0, places=6)
        self.assertAlmostEqual(below["azimuth"], 20.0, places=6)
        self.assertAlmostEqual(below["distance"], 4.0311, places=6)
        self.assertEqual([v["index"] for v in r["views"]], [0, 1, 2])
        self.assertAlmostEqual(r["nearest_train_angle"]["max"], want, places=6)
        self.assertLess(r["test"]["off_axis_max"], 1e-6)

    def test_percentile_matches_numpy(self):
        values = list(np.random.default_rng(0).uniform(size=37))
        for q in (0, 50, 90, 100):
            self.assertAlmostEqual(coverage.percentile(values, q), float(np.percentile(values, q)), places=12)

    def test_cli_prints_json_per_view(self):
        with tempfile.TemporaryDirectory() as d:
            for split, frames in (("train", self.TRAIN), ("test", self.TEST)):
                (Path(d) / f"transforms_{split}.json").write_text(json.dumps({"frames": frames}))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(coverage.main([d]), 0)
            r = json.loads(out.getvalue())
            self.assertEqual([v["name"] for v in r["views"]], ["r_0", "r_1", "r_2"])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(coverage.main([str(Path(d) / "nothing")]), 2)


class QualityTest(unittest.TestCase):
    def test_psnr(self):
        a = np.zeros((4, 4, 3))
        self.assertEqual(quality.psnr(a, a), math.inf)
        self.assertAlmostEqual(quality.psnr(a, a + 0.1), 20.0)

    def test_ssim_of_an_image_with_itself_is_one(self):
        a = np.random.default_rng(1).uniform(size=(20, 24, 3))
        self.assertAlmostEqual(quality.ssim(a, a), 1.0, places=12)

    def test_ssim_matches_a_direct_2d_zero_padded_convolution(self):
        rng = np.random.default_rng(2)
        a, b = rng.uniform(size=(30, 25, 3)), rng.uniform(size=(30, 25, 3))
        g = quality.gaussian_window()
        w = np.outer(g, g)

        def blur(x):
            return convolve2d(x, w, mode="same", boundary="fill", fillvalue=0.0)

        total = 0.0
        for c in range(3):
            x, y = a[..., c], b[..., c]
            mx, my = blur(x), blur(y)
            sxx, syy, sxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
            total += (((2 * mx * my + quality.C1) * (2 * sxy + quality.C2))
                      / ((mx ** 2 + my ** 2 + quality.C1) * (sxx + syy + quality.C2))).mean()
        self.assertAlmostEqual(quality.ssim(a, b), total / 3, places=12)
        self.assertAlmostEqual(quality.ssim(a, b), quality.ssim(b, a), places=12)

    def test_ssim_valid_matches_a_direct_valid_convolution(self):
        rng = np.random.default_rng(3)
        a, b = rng.uniform(size=(30, 25, 3)), rng.uniform(size=(30, 25, 3))
        g = quality.gaussian_window()
        w = np.outer(g, g)

        def blur(x):
            return convolve2d(x, w, mode="valid")

        total = 0.0
        for c in range(3):
            x, y = a[..., c], b[..., c]
            mx, my = blur(x), blur(y)
            sxx, syy, sxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
            m = ((2 * mx * my + quality.C1) * (2 * sxy + quality.C2)) / ((mx ** 2 + my ** 2 + quality.C1) * (sxx + syy + quality.C2))
            self.assertEqual(m.shape, (20, 15))
            total += m.mean()
        self.assertAlmostEqual(quality.ssim_valid(a, b), total / 3, places=12)
        self.assertNotAlmostEqual(quality.ssim_valid(a, b), quality.ssim(a, b), places=4)

    def test_window(self):
        g = quality.gaussian_window()
        self.assertEqual(len(g), 11)
        self.assertAlmostEqual(g.sum(), 1.0)
        self.assertEqual(int(np.argmax(g)), 5)

    def test_ssim_refuses_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            quality.ssim(np.zeros((4, 4, 3)), np.zeros((4, 5, 3)))


class UnpackTest(unittest.TestCase):
    def make_zip(self, d: Path, extra=None, scenes=unpack.SCENES, record=True) -> Path:
        path = d / "nerf_synthetic.zip"
        with zipfile.ZipFile(path, "w") as zf:
            def add(rel, data):
                zf.writestr(f"nerf_synthetic/{rel}", data)

            for scene in scenes:
                write_scene_files(add, scene, size=2)
            write_scene_files(add, "chair", size=2, counts={"train": 1, "test": 1})
            zf.writestr("__MACOSX/nerf_synthetic/._lego", b"x")
            for info, data in extra or []:
                zf.writestr(info, data)
        if record:
            path.with_suffix(".json").write_text(json.dumps({"sha256": unpack.file_sha256(path)}))
        return path

    def test_unpacks_only_the_chosen_scenes_with_a_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            z = self.make_zip(d)
            manifest = unpack.unpack(z, d / "out", ("lego", "ficus"))
            root = d / "out" / "nerf_synthetic"
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["ficus", "lego", "manifest.json"])
            self.assertEqual(manifest["scenes"]["lego"]["frames"], {"train": 100, "test": 200})
            self.assertEqual(manifest["scenes"]["lego"]["tree_sha256"], unpack.tree_hash(root / "lego")[0])
            self.assertEqual(manifest["zip_sha256"], unpack.file_sha256(z))
            # A second call adds scenes to the manifest and refuses the ones already there.
            unpack.unpack(z, d / "out", ("ship",))
            self.assertEqual(sorted(json.loads((root / "manifest.json").read_text())["scenes"]), ["ficus", "lego", "ship"])
            with self.assertRaisesRegex(ValueError, "already unpacked"):
                unpack.unpack(z, d / "out", ("lego",))
            self.assertFalse(any(p.name.startswith(".unpack-") for p in root.iterdir()))

    def test_refuses_a_zip_that_does_not_match_its_record(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            z = self.make_zip(d)
            z.with_suffix(".json").write_text(json.dumps({"sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "record says"):
                unpack.unpack(z, d / "out", ("lego",))
            self.assertFalse((d / "out").exists())

    def test_refuses_unsafe_members(self):
        cases = {
            "dotdot": (zipfile.ZipInfo("nerf_synthetic/lego/../../evil"), b"x"),
            "backslash": (zipfile.ZipInfo("nerf_synthetic/lego/a\\b"), b"x"),
        }
        link = zipfile.ZipInfo("nerf_synthetic/lego/link")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        cases["symlink"] = (link, b"/etc/passwd")
        for title, member in cases.items():
            with self.subTest(title), tempfile.TemporaryDirectory() as d:
                d = Path(d)
                z = self.make_zip(d, extra=[member])
                with self.assertRaises(ValueError):
                    unpack.unpack(z, d / "out", ("lego",))
                self.assertFalse((d / "out" / "nerf_synthetic" / "lego").exists())
                self.assertFalse((d / "evil").exists())

    def test_refuses_a_missing_scene_or_a_short_split(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            z = self.make_zip(d, scenes=("lego",))
            with self.assertRaisesRegex(ValueError, "not in the zip"):
                unpack.unpack(z, d / "out", ("lego", "ficus"))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            path = d / "nerf_synthetic.zip"
            with zipfile.ZipFile(path, "w") as zf:
                write_scene_files(lambda rel, data: zf.writestr(f"nerf_synthetic/{rel}", data), "lego", size=2,
                                  counts={"train": 99, "test": 200})
            path.with_suffix(".json").write_text(json.dumps({"sha256": unpack.file_sha256(path)}))
            with self.assertRaisesRegex(ValueError, "99 frames"):
                unpack.unpack(path, d / "out", ("lego",))
            self.assertFalse((d / "out" / "nerf_synthetic" / "lego").exists())

    def test_refuses_scenes_over_the_size_cap(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            z = self.make_zip(d)
            with self.assertRaisesRegex(ValueError, "would unpack to"):
                unpack.unpack(z, d / "out", ("lego",), max_bytes=1000)
            self.assertFalse((d / "out" / "nerf_synthetic" / "lego").exists())
            self.assertGreater(unpack.MAX_UNPACKED_BYTES, 1 << 30)

    def test_refuses_a_member_whose_crc_does_not_match(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            z = self.make_zip(d, extra=[(zipfile.ZipInfo("nerf_synthetic/lego/evidence.txt"), b"A" * 64)], record=False)
            data = bytearray(z.read_bytes())
            at = data.index(b"A" * 64)
            data[at] = ord("B")  # stored, not deflated: the CRC no longer matches
            z.write_bytes(bytes(data))
            z.with_suffix(".json").write_text(json.dumps({"sha256": unpack.file_sha256(z)}))
            with self.assertRaisesRegex(zipfile.BadZipFile, "CRC"):
                unpack.unpack(z, d / "out", ("lego",))
            self.assertFalse((d / "out" / "nerf_synthetic" / "lego").exists())
            self.assertEqual([p.name for p in (d / "out" / "nerf_synthetic").iterdir()], [])

    def test_main_reports_failure(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            z = self.make_zip(d, record=False)
            import contextlib
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(unpack.main([str(z), str(d / "out"), "--scenes", "lego"]), 1)


class WindowsTest(unittest.TestCase):
    def at(self, text: str) -> datetime:
        return datetime.fromisoformat(text)

    def test_clear_span_starts_now(self):
        now = self.at("2026-11-11T10:00:00-08:00")
        self.assertEqual(windows.planned_start(now, 3600), now)

    def test_waits_for_the_apt_window_to_end(self):
        now = self.at("2026-11-11T05:30:00-08:00")
        self.assertEqual(windows.planned_start(now, 3600), self.at("2026-11-11T07:00:00-08:00"))

    def test_a_long_span_skips_both_morning_windows(self):
        # 07:00 plus 2 h would cross 08:55, so it waits until 09:10.
        now = self.at("2026-11-11T06:30:00-08:00")
        self.assertEqual(windows.planned_start(now, 7200), self.at("2026-11-11T09:10:00-08:00"))

    def test_fits_exactly_up_to_a_window(self):
        now = self.at("2026-11-11T07:00:00-08:00")
        self.assertEqual(windows.planned_start(now, 115 * 60), now)  # ends at 08:55
        self.assertEqual(windows.planned_start(now, 115 * 60 + 1), self.at("2026-11-11T09:10:00-08:00"))

    def test_crosses_midnight_into_the_next_windows(self):
        now = self.at("2026-11-11T23:00:00-08:00")
        self.assertEqual(windows.planned_start(now, 6 * 3600), now)
        # Would end at 06:30; from 07:00 it would cross 08:55; so 09:10.
        self.assertEqual(windows.planned_start(now, 7.5 * 3600), self.at("2026-11-12T09:10:00-08:00"))

    def test_spans_across_the_fall_back_are_measured_in_real_time(self):
        # 01:30 PDT on the day summer time ends; 5 real hours later it is 05:30 PST, before 06:00.
        now = self.at("2026-11-01T01:30:00-07:00")
        self.assertEqual(windows.planned_start(now, 5 * 3600), now)
        # Five and a half hours end at 06:00 PST, the window's start: still clear; one second more is not.
        self.assertEqual(windows.planned_start(now, 5.5 * 3600), now)
        # From 07:00 it would cross 08:55 too, so 09:10.
        self.assertEqual(windows.planned_start(now, 5.5 * 3600 + 1), self.at("2026-11-01T09:10:00-08:00"))

    def test_spans_across_the_spring_forward(self):
        # 01:30 PST on the day summer time starts; 3.5 real hours later it is 06:00 PDT.
        now = self.at("2026-03-08T01:30:00-08:00")
        self.assertEqual(windows.planned_start(now, 3.5 * 3600), now)
        self.assertEqual(windows.planned_start(now, 3.5 * 3600 + 1), self.at("2026-03-08T09:10:00-07:00"))

    def test_daylight_saving(self):
        # Pacific wall-clock windows in summer time; now given in UTC.
        now = self.at("2026-07-01T13:30:00+00:00")  # 06:30 PDT
        start = windows.planned_start(now, 600)
        self.assertEqual(start, self.at("2026-07-01T07:00:00-07:00"))

    def test_too_long_to_fit_and_naive_times(self):
        with self.assertRaises(ValueError):
            windows.planned_start(self.at("2026-11-11T10:00:00-08:00"), 21 * 3600)
        with self.assertRaises(ValueError):
            windows.planned_start(datetime(2026, 11, 11, 10), 60)

    def test_main_prints_whole_seconds(self):
        import contextlib
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(windows.main(["--seconds", "60", "--now", "2026-11-11T08:54:30.500000-08:00"]), 0)
        self.assertEqual(out.getvalue().strip(), str(math.ceil(timedelta(minutes=15, seconds=29.5).total_seconds())))


class TrainRecipeTest(unittest.TestCase):
    def test_recipe_matches_gsplat_defaults(self):
        r = train_blender.RECIPE
        self.assertEqual(r["max_steps"], 30_000)
        self.assertEqual(r["eval_steps"], [7_000, 30_000])
        self.assertAlmostEqual(r["shN_lr"], r["sh0_lr"] / 20)
        self.assertEqual(r["ssim_lambda"], 0.2)
        self.assertEqual(r["background"], [1.0, 1.0, 1.0])

    @staticmethod
    def gsplat_background_shape(means_shape, viewmats_shape, channels, packed):
        """gsplat 1.5.3's rule, from its installed source on the node (read by eval, 2026-11-12):
        rendering.py batch_dims = means.shape[:-2], C = viewmats.shape[-3]; projection gives means2d
        [*batch_dims, C, N, 2] unpacked, [nnz, 2] packed; RGB leaves backgrounds as passed; and
        cuda/_wrapper.py rasterize_to_pixels asserts backgrounds.shape == image_dims + (channels,)
        with image_dims = means2d.shape[:-2]."""
        batch_dims = tuple(means_shape[:-2])
        n, c = means_shape[-2], viewmats_shape[-3]
        means2d = (17, 2) if packed else batch_dims + (c, n, 2)
        return means2d[:-2] + (channels,)

    def test_background_matches_gsplat_153(self):
        # As the trainer calls it: means [N, 3], one view (train_w2c[i:i + 1], [1, 4, 4]), RGB colors from SH.
        n = 100_000
        rule = self.gsplat_background_shape((n, 3), (1, 4, 4), 3, train_blender.RECIPE["packed"])
        options = train_blender.raster_options(train_blender.RECIPE, cameras=1)
        self.assertEqual(options["backgrounds"].shape, rule)
        self.assertEqual(rule, (1, 3))
        np.testing.assert_array_equal(options["backgrounds"], [[1.0, 1.0, 1.0]])
        self.assertEqual((options["packed"], options["rasterize_mode"]), (False, "classic"))
        # tc1's failure: gsplat's default, packed, wants [3]; [1, 3] was refused.
        packed = dict(train_blender.RECIPE, packed=True)
        self.assertEqual(train_blender.raster_options(packed, 1)["backgrounds"].shape,
                         self.gsplat_background_shape((n, 3), (1, 4, 4), 3, True))
        self.assertEqual(train_blender.raster_options(train_blender.RECIPE, 4)["backgrounds"].shape,
                         self.gsplat_background_shape((n, 3), (4, 4, 4), 3, False))

    def test_trainer_and_toolchain_check_rasterize_with_the_same_options(self):
        trainer = (CAMPAIGN / "phase0" / "gsplat" / "train_blender.py").read_text()
        check = (CAMPAIGN / "phase0" / "env" / "toolchain_check.py").read_text()
        for source in (trainer, check):
            self.assertIn("raster_options(", source)
            self.assertNotIn("backgrounds=", source)
            # The strategy's step_post_backward takes packed too; only rasterization's calls matter here.
            raster_lines = [l for l in source.splitlines() if "step_post_backward" not in l and "packed=packed" not in l]
            self.assertNotIn("packed=", "\n".join(raster_lines))
        self.assertIn("**options", trainer)
        self.assertIn("**options)", check)

    def test_package_version_from_metadata(self):
        self.assertEqual(train_blender.package_version("numpy"), np.__version__)
        self.assertEqual(train_blender.package_version("no-such-package-aos"), "")

    def test_sh_degree_schedule(self):
        self.assertEqual([train_blender.sh_degree_at(s) for s in (0, 999, 1000, 2999, 3000, 29_999)], [0, 0, 1, 2, 3, 3])

    def test_means_lr_reaches_one_percent(self):
        g = train_blender.means_lr_gamma(30_000)
        self.assertAlmostEqual(g ** 30_000, 0.01, places=12)

    def test_initial_points(self):
        recipe = dict(train_blender.RECIPE, init_num_pts=2000)
        p1, rgb, scales = train_blender.initial_points(5, recipe)
        p2, _, _ = train_blender.initial_points(5, recipe)
        np.testing.assert_array_equal(p1, p2)
        self.assertEqual(p1.shape, (2000, 3))
        self.assertLessEqual(np.abs(p1).max(), 1.3)
        self.assertTrue(((rgb >= 0) & (rgb <= 1)).all())
        self.assertEqual(scales.shape, (2000, 3))
        # Mean spacing of 2000 points in a 2.6 m cube is about 0.2 m; log of that is about -1.6.
        self.assertTrue(-3.0 < float(np.median(scales)) < -0.8)
        self.assertFalse(np.array_equal(p1, train_blender.initial_points(6, recipe)[0]))

    def test_means_extent_counts_only_visible_gaussians(self):
        rng = np.random.default_rng(0)
        means = rng.uniform(-1.0, 1.0, size=(10_000, 3))
        means[:5] = [[4.0, 0, 0], [0, -5.0, 0], [0, 0, 6.0], [3.0, 3.0, 3.0], [-2.5, 0, 0]]
        opac = np.full(10_000, 0.5)
        opac[:3] = 0.01  # the three farthest are nearly transparent
        x = train_blender.means_extent(means, opac)
        self.assertEqual(x["count"], 9_997)
        self.assertEqual(x["max_abs"], 3.0)
        self.assertEqual((x["x"]["min"], x["x"]["max"]), (-2.5, 3.0))
        self.assertLess(x["max_abs_p"], 1.0)  # the percentiles ignore the two outliers left
        self.assertGreater(x["max_abs_p"], 0.99)
        self.assertEqual(train_blender.means_extent(means, np.zeros(10_000)), {"min_opacity": 0.05, "count": 0})

    def test_refuses_an_existing_output_and_bad_eval_steps(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.json"
            out.write_text("{}")
            import contextlib
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(train_blender.main(["--scene-dir", d, "--seed", "0", "--out", str(out)]), 2)
                self.assertEqual(train_blender.main(["--scene-dir", d, "--seed", "0", "--out", str(Path(d) / "y.json"),
                                                     "--max-steps", "100", "--eval-steps", "200"]), 2)


class ToolchainCheckTest(unittest.TestCase):
    def test_a_long_trace_keeps_its_first_frames_and_its_error(self):
        for module in (toolchain_check, train_blender):
            try:
                raise AssertionError("first-frame " + "x" * 40_000 + " the-error")
            except AssertionError:
                text = module.trace_text(1000)
            self.assertLessEqual(len(text), 1010)
            self.assertIn("Traceback", text)
            self.assertTrue(text.rstrip().endswith("the-error"))

    def test_network_shut_refuses_and_lists_every_attempt_then_restores(self):
        import socket
        import types
        import urllib.request
        from unittest import mock

        def download(url, dst, *args, **kwargs):
            raise AssertionError("the real download ran")

        hub = types.SimpleNamespace(download_url_to_file=download)
        torch = types.ModuleType("torch")
        torch.hub = hub
        saved = (socket.socket.connect, socket.create_connection, socket.getaddrinfo)
        attempts = []
        with mock.patch.dict(sys.modules, {"torch": torch, "torch.hub": hub}):
            with toolchain_check.network_shut(attempts):
                with self.assertRaises(OSError):
                    urllib.request.urlopen("http://127.0.0.1:9/x", timeout=1)
                with self.assertRaises(OSError):
                    hub.download_url_to_file("https://download.pytorch.org/models/x.pth", "/nonexistent")
                with self.assertRaises(OSError):
                    with socket.socket() as sk:
                        sk.connect(("127.0.0.1", 9))
            self.assertIs(hub.download_url_to_file, download)
        self.assertEqual((socket.socket.connect, socket.create_connection, socket.getaddrinfo), saved)
        self.assertGreaterEqual(len(attempts), 3)
        self.assertTrue(any(a.startswith("download") for a in attempts))

    def test_card_view_sets_this_process_apart(self):
        import os

        class Nvml:
            def memory(self, card):
                return (282 + 900) << 20, 11264 << 20

            def processes(self, card):
                return [(os.getpid(), 900 << 20), (4242, None)]

        view = toolchain_check.card_view(Nvml(), None)
        self.assertEqual((view["card_used_mib"], view["this_process_mib"], view["other_pids"]), (1182.0, 900.0, [4242]))

        class Unlisted(Nvml):
            def processes(self, card):
                return []

        view = toolchain_check.card_view(Unlisted(), None)
        self.assertEqual((view["this_process_mib"], view["this_process_listed"]), (None, False))


class VisualsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_view_index_finds_the_four_views_by_stem(self):
        names = [f"test/r_{i}.png" for i in range(200)]
        self.assertEqual([visuals.view_index(names, v) for v in visuals.VIEWS], [0, 50, 100, 150])
        with self.assertRaises(ValueError):
            visuals.view_index(names, "r_200")

    def test_heat_runs_from_the_first_stop_to_the_last_and_clips(self):
        h = visuals.heat(np.array([[0.0, visuals.ERROR_MAX / 2, visuals.ERROR_MAX, 1.0]]))
        np.testing.assert_array_equal(h[0, 0], visuals.COLORMAP[0])
        np.testing.assert_array_equal(h[0, 1], visuals.COLORMAP[2])
        np.testing.assert_array_equal(h[0, 2], visuals.COLORMAP[-1])
        np.testing.assert_array_equal(h[0, 3], visuals.COLORMAP[-1])

    def test_comparison_is_truth_render_error_at_the_native_size(self):
        rng = np.random.default_rng(0)
        gt = rng.integers(0, 256, size=(400, 400, 3), dtype=np.uint8)
        render = gt / 255.0
        c = visuals.comparison(gt, render)
        self.assertEqual(c.shape, (400, 1200, 3))
        np.testing.assert_array_equal(c[:, :400], gt)
        np.testing.assert_array_equal(c[:, 400:800], gt)  # the render rounds back to the truth
        self.assertTrue((c[:, 800:] == visuals.COLORMAP[0]).all())  # no error: the first stop
        with self.assertRaises(ValueError):
            visuals.comparison(gt, render[:200])

    def test_write_views_and_contact_sheet(self):
        from PIL import Image
        gt = np.full((400, 400, 3), 255, np.uint8)
        render = np.ones((400, 400, 3))
        render[:100] = 0.0  # a dark band: error 1, clipped to the top of the scale
        views = {v: (gt, render, 12.5, 12.5) for v in visuals.VIEWS}
        side = visuals.write_views(self.dir / "step-30000", views, {"scene": "lego", "seed": 0, "step": 30000})
        for v in visuals.VIEWS:
            with Image.open(self.dir / "step-30000" / f"{v}.png") as im:
                self.assertEqual((im.size, im.mode), ((1200, 400), "RGB"))
                img = np.asarray(im)
            np.testing.assert_array_equal(img[0, 1000], visuals.COLORMAP[-1])
            np.testing.assert_array_equal(img[399, 1000], visuals.COLORMAP[0])
        saved = json.loads((self.dir / "step-30000" / "views.json").read_text())
        self.assertEqual(saved, side)
        self.assertEqual(saved["error"]["scale"], [0.0, visuals.ERROR_MAX])
        self.assertEqual(saved["views"]["r_50"], {"file": "r_50.png", "psnr": 12.5, "psnr_in_report": 12.5})
        visuals.contact_sheet(self.dir / "lego-s0-contact.png", [render] * 4)
        with Image.open(self.dir / "lego-s0-contact.png") as im:
            self.assertEqual(im.size, (1600, 400))

    def params(self, n, seed=0):
        rng = np.random.default_rng(seed)
        return {"means": rng.normal(size=(n, 3)), "quats": rng.normal(size=(n, 4)), "scales": rng.normal(-4, 1, (n, 3)),
                "opacities": rng.normal(size=n), "sh0": rng.normal(size=(n, 1, 3)), "shN": rng.normal(0, 0.1, (n, 15, 3))}

    def test_model_round_trip(self):
        params = self.params(1000)
        meta = {"scene": "lego", "seed": 0, "step": 7000, "sh_degree": 3, "size": 400, "K": [[1.0]],
                "recipe": train_blender.RECIPE}
        visuals.save_model(self.dir / "model.npz", params, meta)
        got, got_meta = visuals.load_model(self.dir / "model.npz")
        for k in ("means", "quats", "scales", "opacities", "sh0"):
            np.testing.assert_array_equal(got[k], params[k].astype(np.float32))
            self.assertEqual(got[k].dtype, np.float32)
        np.testing.assert_allclose(got["shN"], params["shN"], rtol=1e-3, atol=1e-4)
        self.assertEqual(got_meta["recipe"], train_blender.RECIPE)
        self.assertEqual((got_meta["step"], got_meta["format"]), (7000, visuals.MODEL_FORMAT))
        np.savez(self.dir / "other.npz", meta=np.array(json.dumps({"format": "x"})), **params)
        with self.assertRaises(ValueError):
            visuals.load_model(self.dir / "other.npz")

    def test_size_per_gaussian(self):
        # Random parameters barely compress, so this is the worst case: at most 150 bytes a Gaussian a step.
        n = 20_000
        visuals.save_model(self.dir / "model.npz", self.params(n), {"step": 1})
        per = (self.dir / "model.npz").stat().st_size / n
        self.assertLess(per, 150)
        self.assertEqual(visuals.budget_check(self.dir)["over_budget"], False)
        self.assertTrue(visuals.budget_check(self.dir, budget=1000)["over_budget"])

    def test_render_gaussians_refuses_before_any_gpu_work(self):
        (self.dir / "out").mkdir()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(render_gaussians.main(["m.npz", "--scene-dir", ".", "--out", str(self.dir / "out")]), 2)
            np.savez(self.dir / "bad.npz", meta=np.array(json.dumps({"format": "x"})))
            self.assertEqual(render_gaussians.main([str(self.dir / "bad.npz"), "--scene-dir", ".",
                                                    "--out", str(self.dir / "new")]), 1)


class Gsplat153Stand:
    """gsplat 1.5.3's DefaultStrategy.step_post_backward control flow, with its defaults; growing and
    pruning recorded instead of done. Line 195's condition is copied as released."""
    prune_opa, reset_every, refine_stop_iter = 0.005, 3000, 15_000
    refine_start_iter, refine_every, pause_refine_after_reset = 500, 100, 0

    def __init__(self, verbose=False):
        self.calls = []

    def step_post_backward(self, params, optimizers, state, step, info, packed=False):
        if step >= self.refine_stop_iter:
            return
        if (step > self.refine_start_iter and step % self.refine_every == 0
                and step % self.reset_every >= self.pause_refine_after_reset):
            self.calls.append(("refine", step))
        if step % self.reset_every == 0 & step > 0:  # noqa: E225 - 1.5.3's default.py:195, as released
            self.calls.append(("gsplat reset", step))


class OpacityResetTest(unittest.TestCase):
    def run_steps(self, mode, steps=30_000):
        resets = []

        def reset_opa(**kwargs):
            resets.append(kwargs)
            strategy.calls.append(("reset", kwargs["value"]))

        strategy = train_blender.strategy_class(Gsplat153Stand, reset_opa, mode)(verbose=False)
        params, optimizers, state = object(), object(), object()
        for step in range(steps):
            strategy.step_post_backward(params, optimizers, state, step, {}, packed=False)
        return strategy, resets, (params, optimizers, state)

    def test_schedule(self):
        due = [s for s in range(30_000) if train_blender.opacity_reset_due(s, 3000, 15_000)]
        self.assertEqual(due, [3000, 6000, 9000, 12_000])
        self.assertFalse(train_blender.opacity_reset_due(0, 3000, 15_000))
        self.assertFalse(train_blender.opacity_reset_due(12_000, 3000, 12_000))

    def test_gsplat_153_as_released_never_resets(self):
        strategy, resets, _ = self.run_steps("none")
        self.assertEqual(resets, [])
        self.assertNotIn("gsplat reset", [c[0] for c in strategy.calls])
        self.assertIs(train_blender.strategy_class(Gsplat153Stand, None, "none"), Gsplat153Stand)

    def test_3dgs_resets_at_3000_to_12000_after_that_steps_refinement(self):
        strategy, resets, objects = self.run_steps("3dgs")
        self.assertEqual(len(resets), 4)
        for r in resets:
            self.assertEqual((r["params"], r["optimizers"], r["state"]), objects)
            self.assertEqual(r["value"], 0.01)
        at = [strategy.calls[i - 1] for i, c in enumerate(strategy.calls) if c[0] == "reset"]
        self.assertEqual(at, [("refine", 3000), ("refine", 6000), ("refine", 9000), ("refine", 12_000)])
        refines = [c[1] for c in strategy.calls if c[0] == "refine"]
        self.assertEqual(refines, list(range(600, 15_000, 100)))  # pause_refine_after_reset 0: no pause

    def test_recipe_and_cli(self):
        self.assertEqual(train_blender.RECIPE["opacity_reset"], "3dgs")
        with self.assertRaises(ValueError):
            train_blender.strategy_class(Gsplat153Stand, None, "sometimes")
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                train_blender.main(["--scene-dir", d, "--seed", "0", "--out", str(Path(d) / "x.json"),
                                    "--opacity-reset", "sometimes"])

    def test_summarize_reads_a_report_without_the_field_as_none(self):
        base = {"scene": "lego", "seed": 0, "complete": True, "evals": [], "versions": {}}
        old = dict(base, _file="a", recipe={"packed": False})
        new = dict(base, _file="b", seed=1, recipe={"opacity_reset": "3dgs"})
        self.assertEqual(summarize.summarize([old])["versions"]["opacity_reset"], "none")
        self.assertEqual(summarize.summarize([old, new])["versions_disagree"]["opacity_reset"], ["3dgs", "none"])


def gsplat_installed() -> bool:
    import importlib.util
    return importlib.util.find_spec("gsplat") is not None and importlib.util.find_spec("torch") is not None


@unittest.skipUnless(gsplat_installed(), "needs gsplat and torch (the gsplat env); CPU only")
class InstalledGsplatTest(unittest.TestCase):
    def test_the_installed_strategy_has_153s_line_and_defaults(self):
        import inspect

        from gsplat.strategy import DefaultStrategy
        source = inspect.getsource(DefaultStrategy.step_post_backward)
        self.assertIn("if step % self.reset_every == 0 & step > 0:", source,
                      "the installed gsplat is not 1.5.3 as released: opacity_reset 'none' no longer reproduces p0")
        s = DefaultStrategy(verbose=False)
        self.assertEqual((s.prune_opa, s.reset_every, s.refine_stop_iter, s.pause_refine_after_reset),
                         (0.005, 3000, 15_000, 0))

    def test_reset_opa_touches_only_opacities_and_their_optimizer_state(self):
        import torch
        from gsplat.strategy.ops import reset_opa
        torch.manual_seed(0)
        n = 50
        params = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(torch.randn(n, 3)), "scales": torch.nn.Parameter(torch.randn(n, 3)),
            "opacities": torch.nn.Parameter(torch.randn(n) * 3)})
        optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": 0.01, "name": k}]) for k in params}
        sum(p.square().sum() for p in params.values()).backward()
        for o in optimizers.values():
            o.step()
        before = {k: params[k].detach().clone() for k in params}
        moments = {k: {s: v.clone() for s, v in optimizers[k].state[params[k]].items()} for k in ("means", "scales")}
        reset_opa(params=params, optimizers=optimizers, state={}, value=0.01)
        cap = torch.logit(torch.tensor(0.01)).item()
        opa = params["opacities"].detach()
        self.assertTrue(torch.equal(opa, torch.clamp(before["opacities"], max=cap)))
        for k in ("means", "scales"):
            self.assertTrue(torch.equal(params[k].detach(), before[k]))
            for name, v in optimizers[k].state[params[k]].items():
                self.assertTrue(torch.equal(v, moments[k][name]), (k, name))
        opa_state = optimizers["opacities"].state[params["opacities"]]
        self.assertTrue(all(not v.any() for name, v in opa_state.items() if name in ("exp_avg", "exp_avg_sq")))
        self.assertIs(optimizers["opacities"].param_groups[0]["params"][0], params["opacities"])

    def test_the_subclass_on_the_real_strategy(self):
        from gsplat.strategy import DefaultStrategy
        from gsplat.strategy.ops import reset_opa
        self.assertIs(train_blender.strategy_class(DefaultStrategy, reset_opa, "none"), DefaultStrategy)
        cls = train_blender.strategy_class(DefaultStrategy, reset_opa, "3dgs")
        self.assertTrue(issubclass(cls, DefaultStrategy))
        self.assertEqual(cls(verbose=False).reset_every, 3000)


class RecipeChoicesTest(unittest.TestCase):
    def test_defaults_are_3dgs_since_a4(self):
        r = train_blender.RECIPE
        self.assertEqual((r["opacity_reset"], r["opacities_lr"], r["loss_ssim_padding"], r["init_colors"],
                          r["init_quats"]), ("3dgs", 0.05, "same", "3dgs", "identity"))
        for k, allowed in train_blender.CHOICES.items():
            self.assertIn(r[k], allowed)

    def test_old_reports_read_as_what_they_ran_with(self):
        # p0 (no opacity_reset, init_colors or init_quats fields) ran 1.5.3 as released with gsplat's example
        # recipe; a report that has a field is read as it says.
        self.assertEqual(summarize.RECIPE_BEFORE_FIELDS, {"opacity_reset": "none", "opacities_lr": 0.05,
                                                          "loss_ssim_padding": "valid", "init_colors": "uniform",
                                                          "init_quats": "random"})
        base = {"scene": "ficus", "seed": 0, "complete": True, "evals": [], "versions": {}, "size": 400}
        p0 = dict(base, _file="a", recipe={"packed": False, "loss_ssim_padding": "valid"})
        read = summarize.summarize([p0])["versions"]
        self.assertEqual({k: read[k] for k in summarize.RECIPE_BEFORE_FIELDS},
                         {"opacity_reset": "none", "opacities_lr": "0.05", "loss_ssim_padding": "valid",
                          "init_colors": "uniform", "init_quats": "random"})
        now = dict(base, _file="b", seed=1, recipe=dict(train_blender.RECIPE))
        self.assertEqual(sorted(summarize.summarize([p0, now])["versions_disagree"]),
                         ["init_colors", "init_quats", "loss_ssim_padding", "opacity_reset"])

    def test_3dgs_colors_are_127_over_255_at_the_same_points(self):
        recipe = dict(train_blender.RECIPE, init_num_pts=500)
        p_u, rgb_u, s_u = train_blender.initial_points(3, recipe)
        p_g, rgb_g, s_g = train_blender.initial_points(3, dict(recipe, init_colors="3dgs"))
        np.testing.assert_array_equal(p_u, p_g)
        np.testing.assert_array_equal(s_u, s_g)
        np.testing.assert_array_equal(rgb_g, np.full((500, 3), 127 / 255))
        self.assertAlmostEqual(float((rgb_g[0, 0] - 0.5) / train_blender.SH_C0), -0.006953, places=5)

    def test_identity_quats(self):
        q = train_blender.identity_quats(3)
        np.testing.assert_array_equal(q, [[1, 0, 0, 0]] * 3)

    def recipe_from(self, *extra):
        got = []

        def fake_fit(scene_dir, seed, recipe, size, report, save, visuals=None):
            got.append((recipe, size))

        from unittest import mock
        with tempfile.TemporaryDirectory() as d, mock.patch.object(train_blender, "fit", fake_fit), \
                contextlib.redirect_stderr(io.StringIO()):
            status = train_blender.main(["--scene-dir", d, "--seed", "0", "--out", str(Path(d) / "x.json"), *extra])
        return status, got

    def test_cli_sets_each_choice_and_nothing_else(self):
        status, [(recipe, size)] = self.recipe_from()
        self.assertEqual((status, size), (0, 400))
        self.assertEqual({k: v for k, v in recipe.items() if k not in ("max_steps", "eval_steps")},
                         {k: v for k, v in train_blender.RECIPE.items() if k not in ("max_steps", "eval_steps")})
        # gsplat's example's recipe, as a1 ran it, is still one command line away.
        status, [(recipe, size)] = self.recipe_from("--size", "800", "--opacities-lr", "0.025", "--ssim-padding", "valid",
                                                    "--init-colors", "uniform", "--init-quats", "random",
                                                    "--opacity-reset", "none")
        self.assertEqual(size, 800)
        changed = {k: v for k, v in recipe.items() if train_blender.RECIPE.get(k) != v}
        self.assertEqual(changed, {"opacities_lr": 0.025, "loss_ssim_padding": "valid", "init_colors": "uniform",
                                   "init_quats": "random", "opacity_reset": "none"})

    def test_cli_refuses(self):
        self.assertEqual(self.recipe_from("--size", "600")[0], 2)
        self.assertEqual(self.recipe_from("--opacities-lr", "0")[0], 2)
        with self.assertRaises(SystemExit):
            self.recipe_from("--ssim-padding", "reflect")

    def test_ground_truth_at_800_is_the_composite_alone(self):
        rng = np.random.default_rng(1)
        rgba = rng.integers(0, 256, size=(800, 800, 4), dtype=np.uint8)
        x = rgba.astype(np.float64) / 255.0
        want = np.clip(np.rint((x[..., :3] * x[..., 3:] + 1.0 - x[..., 3:]) * 255.0), 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(blender.composite_and_downsample(rgba, 800), want)

    def test_summarize_fails_a_run_mixing_sizes_or_choices(self):
        base = {"scene": "lego", "seed": 0, "complete": True, "evals": [], "versions": {}, "size": 400,
                "recipe": dict(train_blender.RECIPE)}
        same = summarize.summarize([dict(base, _file="a"), dict(base, _file="b", seed=1)])
        self.assertEqual(same["versions_disagree"], {})
        mixed = summarize.summarize([dict(base, _file="a"), dict(base, _file="b", seed=1, size=800,
                                                              recipe=dict(base["recipe"], loss_ssim_padding="valid"))])
        self.assertEqual(sorted(mixed["versions_disagree"]), ["loss_ssim_padding", "size"])


class TrainerVisualsOffTest(unittest.TestCase):
    """Without --visuals, fit() and main() must do exactly what they did before visuals existed."""

    def test_every_visuals_statement_in_fit_is_under_its_guard(self):
        import ast
        tree = ast.parse((CAMPAIGN / "phase0" / "gsplat" / "train_blender.py").read_text())
        fit = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fit")
        guarded = set()

        def is_guard(node):
            return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                    and isinstance(node.test.left, ast.Name) and node.test.left.id == "visuals"
                    and isinstance(node.test.ops[0], ast.IsNot) and not node.orelse)

        for node in ast.walk(fit):
            if is_guard(node):
                for stmt in node.body:
                    guarded.update(id(n) for n in ast.walk(stmt))
        names = {"visuals", "visual_files", "write_visuals", "visual_ids"}
        loose = [n.lineno for n in ast.walk(fit) if isinstance(n, ast.Name) and n.id in names
                 and id(n) not in guarded and not any(is_guard(g) and g.test.left is n for g in ast.walk(fit))]
        self.assertEqual(loose, [], "a use of the visuals outside `if visuals is not None:`")
        self.assertEqual(fit.args.defaults[-1].value, None)

    def run_main(self, d, *extra):
        calls = []

        def fake_fit(scene_dir, seed, recipe, size, report, save, visuals=None):
            calls.append(visuals)
            report["evals"].append({"step": 7000, "psnr": 30.0})
            save()

        from unittest import mock
        with mock.patch.object(train_blender, "fit", fake_fit), contextlib.redirect_stderr(io.StringIO()):
            status = train_blender.main(["--scene-dir", str(Path(d) / "lego"), "--seed", "0",
                                         "--out", str(Path(d) / "lego-s0.json"), *extra])
        return status, calls

    def test_main_without_the_flag_passes_none_and_writes_only_the_report(self):
        with tempfile.TemporaryDirectory() as d:
            status, calls = self.run_main(d)
            self.assertEqual((status, calls), (0, [None]))
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["lego-s0.json"])
            report = json.loads((Path(d) / "lego-s0.json").read_text())
            self.assertEqual(sorted(report), ["complete", "evals", "max_rss_mib", "nvml_peak_mib", "scene", "seed",
                                              "total_wall_seconds"])

    def test_main_with_the_flag_names_the_visuals_dir_and_refuses_a_used_one(self):
        with tempfile.TemporaryDirectory() as d:
            status, calls = self.run_main(d, "--visuals")
            self.assertEqual((status, calls), (0, [Path(d) / "lego-s0-visuals"]))
            (Path(d) / "lego-s0.json").unlink()
            (Path(d) / "lego-s0-visuals").mkdir()
            self.assertEqual(self.run_main(d, "--visuals"), (2, []))


class SummarizeTest(unittest.TestCase):
    def fit(self, scene, seed, psnr, version="1.5.3", error=None):
        if error:
            return {"scene": scene, "seed": seed, "error": error}
        ev = {"psnr": psnr, "ssim": 0.9, "lpips_vgg": 0.1, "lpips_vgg_3dgs": 0.12, "train_seconds": 100.0, "render_ms_median": 2.0,
              "gaussians": 1000, "train_peak_reserved_mib": 500.0, "eval_peak_reserved_mib": 300.0}
        return {"scene": scene, "seed": seed, "nvml_peak_mib": 700,
                "versions": {"gsplat": version, "torch": "2.7.1", "torch_cuda": "12.8", "lpips": "0.1.4",
                             "driver": "595.99.02", "gpu": "card"},
                "evals": [dict(ev, step=7000), dict(ev, step=30000, psnr=psnr + 1)]}

    def write(self, d: Path, fits):
        for f in fits:
            (d / f"{f['scene']}-s{f['seed']}.json").write_text(json.dumps(f))
        (d / "lego-s0.log").write_text("not a fit")

    def test_aggregates_by_scene_and_step(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.write(d, [self.fit("lego", 0, 30.0), self.fit("lego", 1, 32.0), self.fit("ficus", 0, 28.0)])
            s = summarize.summarize(summarize.load_fits(d))
            rows = {(r["scene"], r["step"]): r for r in s["table"]}
            self.assertEqual(rows[("lego", 7000)]["psnr"]["mean"], 31.0)
            self.assertAlmostEqual(rows[("lego", 7000)]["psnr"]["std"], math.sqrt(2))
            self.assertNotIn("std", rows[("ficus", 30000)]["psnr"])
            self.assertEqual(rows[("ficus", 30000)]["psnr"]["mean"], 29.0)
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(summarize.main([str(d)]), 0)
            self.assertIn("| lego | 7000 | 0,1 | 31.00 ± 1.41 |", (d / "summary.md").read_text())

    def test_extent_is_the_widest_fit_per_scene_and_step(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            a, b = self.fit("lego", 0, 30.0), self.fit("lego", 1, 30.0)
            a["evals"][1]["means_extent"] = {"max_abs_p": 1.1, "max_abs": 1.4}
            b["evals"][1]["means_extent"] = {"max_abs_p": 1.2, "max_abs": 1.3}
            self.write(d, [a, b])
            s = summarize.summarize(summarize.load_fits(d))
            rows = {(r["scene"], r["step"]): r for r in s["table"]}
            self.assertEqual(rows[("lego", 30000)]["means_extent"], {"max_abs_p": 1.2, "max_abs": 1.4})
            self.assertNotIn("means_extent", rows[("lego", 7000)])
            self.assertIn("| lego | 30000 | 1.200 | 1.400 |", summarize.markdown(s))

    def test_missing_and_unfinished_fits_fail_but_keep_their_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            partial = self.fit("ship", 0, 28.0)
            partial["evals"] = partial["evals"][:1]
            partial["complete"] = False
            self.write(d, [self.fit("lego", 0, 30.0), partial])
            s = summarize.summarize(summarize.load_fits(d), ["lego:0", "ship:0", "drums:0"])
            self.assertEqual(sorted((f["file"], f["error"]) for f in s["failed"]),
                             [("drums-s0.json", "missing"), ("ship-s0.json", "it did not finish")])
            rows = {(r["scene"], r["step"]) for r in s["table"]}
            self.assertIn(("ship", 7000), rows)
            self.assertNotIn(("ship", 30000), rows)
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(summarize.main([str(d), "--expect", "lego:0"]), 1)
                self.assertEqual(summarize.main([str(d), "--expect"]), 1)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(summarize.main([str(d), "lego:0"]), 2)

    def test_failed_fits_and_version_drift_fail(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.write(d, [self.fit("lego", 0, 30.0), self.fit("ship", 0, 0, error="RuntimeError: boom")])
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(summarize.main([str(d)]), 1)
            self.assertIn("FAILED ship-s0.json", (d / "summary.md").read_text())
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.write(d, [self.fit("lego", 0, 30.0), self.fit("lego", 1, 30.0, version="1.5.2")])
            s = summarize.summarize(summarize.load_fits(d))
            self.assertEqual(s["versions_disagree"], {"gsplat": ["1.5.2", "1.5.3"]})


if __name__ == "__main__":
    unittest.main()
