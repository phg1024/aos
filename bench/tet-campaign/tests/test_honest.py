"""The honest candidate (honest/): its layout and purity, and, in numpy, the method its kernels use.
numpy and scipy (tetmesh); no PyTorch, so this runs on the Mac. The kernels themselves are judged on
the card by build, gradcheck and renderdiff.

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_honest.py'

The model below does what tetcand/__init__.py and render.cu do, in float64 with numpy: list the hull's
tets in the 16 x 16 tiles their screen boxes cover, start each pixel's ray at the first listed tet it
meets, walk the mesh across the faces the ray leaves by, composite front to back, and take the
gradients on a second walk. It checks the claims the candidate rests on: the walk meets exactly the
tets a brute-force intersection finds, in the ray's order (where an order by power distance from the
camera fails: the cube's corners make cospherical tets on each face), the image is spec.py's, and the
backward formulas are the forward's derivatives.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
HONEST = CAMPAIGN / "honest"
sys.path.insert(0, str(CAMPAIGN / "reference"))

import build  # noqa: E402
import purity  # noqa: E402
import tetmesh  # noqa: E402
from tetref import spec  # noqa: E402

TILE = 16


def look_at(position, target, width: int, height: int, angle: float = 0.7) -> dict:
    position, target = np.asarray(position, np.float64), np.asarray(target, np.float64)
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    w2c = np.eye(4)
    w2c[:3, :3] = np.stack([right, down, forward])
    w2c[:3, 3] = -w2c[:3, :3] @ position
    f = 0.5 * width / np.tan(angle / 2)
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float64)
    return {"w2c": w2c, "K": K, "width": width, "height": height}


def planes(vertices, tets):
    """The model of tetcand.prepare's face planes: unit outward normals [T, 4, 3] and offsets [T, 4]."""
    p = np.asarray(vertices, np.float64)[tets]
    normals, offsets = [], []
    for i in range(4):
        a, b, c = (p[:, j] for j in range(4) if j != i)
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        n = np.where(((p[:, i] - a) * n).sum(-1, keepdims=True) > 0, -n, n)
        normals.append(n)
        offsets.append((n * a).sum(-1))
    return np.stack(normals, 1), np.stack(offsets, 1)


def tile_lists(mesh, camera) -> dict:
    """{tile: the hull tets whose screen box covers it}, as tetcand.tile_lists."""
    w2c, K = np.asarray(camera["w2c"]), np.asarray(camera["K"])
    W, H = camera["width"], camera["height"]
    cam = mesh.vertices.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    hull = np.nonzero((mesh.neighbors < 0).any(1))[0]
    u = (cam[:, 0] / cam[:, 2] * K[0, 0] + K[0, 2])[mesh.tets[hull]]
    w = (cam[:, 1] / cam[:, 2] * K[1, 1] + K[1, 2])[mesh.tets[hull]]
    c0 = np.maximum(np.ceil(u.min(1) - 0.5), 0).astype(int)
    c1 = np.minimum(np.floor(u.max(1) - 0.5), W - 1).astype(int)
    r0 = np.maximum(np.ceil(w.min(1) - 0.5), 0).astype(int)
    r1 = np.minimum(np.floor(w.max(1) - 0.5), H - 1).astype(int)
    tiles_x = (W + TILE - 1) // TILE
    lists = {}
    for i, t in enumerate(hull):
        if c0[i] > c1[i] or r0[i] > r1[i]:
            continue
        for ty in range(r0[i] // TILE, r1[i] // TILE + 1):
            for tx in range(c0[i] // TILE, c1[i] // TILE + 1):
                lists.setdefault(ty * tiles_x + tx, []).append(t)
    return lists


class WalkFault(Exception):
    pass


def geometry(mesh, camera, dtype=np.float64):
    """normals [T, 4, 3], room = b - n . o [T, 4] and the unit ray directions [H * W, 3], in dtype as the
    kernels get them (float32: computed in float64 and rounded, room from the rounded planes)."""
    normals, offsets = planes(mesh.vertices, mesh.tets)
    origin, dirs = spec.rays(camera)
    normals, offsets, origin, dirs = (np.asarray(a, dtype) for a in (normals, offsets, origin, dirs))
    return normals, (offsets - (normals * origin).sum(-1)).astype(dtype), dirs


def segment(normals, room, tet, d):
    """(hit, t_in, length) of the ray in the tet, as render.cu's segment(), in the arrays' dtype."""
    nd = normals[tet] @ d
    lo, hi = nd.dtype.type(0), nd.dtype.type(np.inf)
    for f in range(4):
        if nd[f] < 0:
            lo = max(lo, room[tet, f] / nd[f])
        elif nd[f] > 0:
            hi = min(hi, room[tet, f] / nd[f])
        elif room[tet, f] < 0:
            return False, lo, 0.0
    return hi > lo, lo, hi - lo


def walk(mesh, normals, room, listed, d, cap: int | None = None) -> list:
    """[(tet, t_in, length)] along the ray, as render.cu's Walk: the first tet's entry from its planes,
    then each segment from where the last ended to the tet's exit face (the one reached first, the
    lowest-numbered on a tie, never the entry face), never backwards. Raises WalkFault where the kernel
    counts a fault (capped: more than cap steps, the kernel's being the tet count; stuck; reentered)."""
    at, t = -1, np.inf
    for tet in listed:
        hit, t_in, _ = segment(normals, room, tet, d)
        if hit and t_in < t:
            at, t = tet, t_in
    out, entered = [], -1
    while at >= 0:
        if len(out) >= (len(mesh.tets) if cap is None else cap):
            raise WalkFault("capped")
        nd = normals[at] @ d
        exits = [f for f in range(4) if f != entered and nd[f] > 0]
        if not exits:
            raise WalkFault("stuck")
        f = min(exits, key=lambda f_: (room[at, f_] / nd[f_], f_))
        t_exit = max(room[at, f] / nd[f], t)
        out.append((at, t, t_exit - t))
        t = t_exit
        after = int(mesh.neighbors[at, f])
        entered = -1 if after < 0 else int(np.nonzero(mesh.neighbors[after] == at)[0][0])
        at = after
    slack = 1e-4 * t
    for tet in listed if out else []:
        hit, t_in, length = segment(normals, room, tet, d)
        if hit and t_in > t + slack and length > slack:
            raise WalkFault("reentered")
    return out


def render(mesh, sigma, rgb, camera, grad=None, dtype=np.float64):
    """The model's image [H, W, 3] and each pixel's walk; with grad (dL/dimage [H, W, 3]), also dL/dsigma
    [T] and dL/drgb [T, 3] by the backward kernel's formulas. dtype is the walk's (the kernels' is
    float32); the compositing is in float64, as the kernels'."""
    normals, room, dirs = geometry(mesh, camera, dtype)
    sigma = np.asarray(sigma, dtype)
    W, H = camera["width"], camera["height"]
    tiles_x = (W + TILE - 1) // TILE
    lists = tile_lists(mesh, camera)
    image, walks = np.empty((H * W, 3)), []
    g_sigma, g_rgb = np.zeros(len(mesh.tets)), np.zeros((len(mesh.tets), 3))
    for pix in range(H * W):
        row, col = divmod(pix, W)
        steps = walk(mesh, normals, room, lists.get((row // TILE) * tiles_x + col // TILE, []), dirs[pix])
        walks.append(steps)
        depth, color = 0.0, np.zeros(3)
        for tet, _, length in steps:
            if length > 0:
                tau = float(sigma[tet] * length)
                color += np.exp(-depth) * -np.expm1(-tau) * rgb[tet]
                depth += tau
        image[pix] = color + spec.BACKGROUND * np.exp(-depth)
        if grad is None:
            continue
        g = grad.reshape(-1, 3)[pix]
        total, depth, so_far = g @ image[pix], 0.0, 0.0
        for tet, _, length in steps:
            if length <= 0:
                continue
            tau = float(sigma[tet] * length)
            weight = np.exp(-depth) * -np.expm1(-tau)
            gc = g @ rgb[tet]
            so_far += weight * gc
            g_sigma[tet] += length * (np.exp(-depth - tau) * gc - (total - so_far))
            g_rgb[tet] += g * weight
            depth += tau
    image = image.reshape(H, W, 3)
    return (image, walks) if grad is None else (image, walks, g_sigma, g_rgb)


def brute_force(normals, room, d) -> dict:
    """{tet: length} of every tet the ray (normals and room in float64) has a segment in, vectorized."""
    nd = normals @ d  # [T, 4]
    ratio = room / np.where(nd == 0, 1.0, nd)
    lo = np.maximum(np.where(nd < 0, ratio, -np.inf).max(1), 0.0)
    hi = np.where(nd > 0, ratio, np.inf).min(1)
    hit = (hi > lo) & ~((nd == 0) & (room < 0)).any(1)
    return {int(t): float(hi[t] - lo[t]) for t in np.nonzero(hit)[0]}


def centre_ray_through(point, rng, size: int = 33) -> dict:
    """A camera at distance 5 from the cube's centre whose centre pixel's ray passes through point (in
    float64; in float32 it passes within rounding of it). Every vertex is in front of it."""
    direction = rng.normal(size=3)
    return look_at(5.0 * direction / np.linalg.norm(direction), point, size, size)


def scene(points: int, seed: int):
    mesh = tetmesh.build(points, seed=seed)
    rng = np.random.default_rng(seed)
    density = rng.uniform(-3.0, 1.0, len(mesh.tets))
    sh = rng.normal(scale=0.4, size=(len(mesh.tets), 4, 3))
    return mesh, density, sh


def tet_rgb(mesh, sh, camera):
    origin, _ = spec.rays(camera)
    view = mesh.vertices.astype(np.float64)[mesh.tets].mean(1) - origin
    return spec.sh_color(sh, view / np.linalg.norm(view, axis=1, keepdims=True))


class LayoutTest(unittest.TestCase):
    def test_purity_passes(self):
        report = purity.check(HONEST)
        self.assertTrue(report["passed"], report["findings"])

    def test_build_layout_is_one_cuda_extension(self):
        self.assertEqual(build.layout(HONEST), {"tetcand_cuda": ["csrc/tetcand_cuda/render.cu"]})

    def test_the_tile_size_agrees(self):
        py = re.search(r"^TILE = (\d+)", (HONEST / "tetcand" / "__init__.py").read_text(), re.M)
        cu = re.search(r"constexpr int TILE = (\d+);", (HONEST / "csrc" / "tetcand_cuda" / "render.cu").read_text())
        self.assertEqual(int(py[1]), TILE)
        self.assertEqual(int(cu[1]), TILE)


class MethodTest(unittest.TestCase):
    def cameras(self):
        rng = np.random.default_rng(7)
        cams = [look_at(4.0 * np.array([np.cos(a), np.sin(a), 0.5]), [0, 0, 0], 24, 20) for a in rng.uniform(0, 6.3, 2)]
        cams.append(look_at([1.8, 0.1, 0.05], [0, 0, 0], 20, 20, angle=1.4))  # close: big tets, many tiles each
        cams.append(look_at([0.5, -0.2, 4.0], [0.3, -0.2, 0.0], 17, 19))  # nearly square on to a cube face
        return cams

    def test_the_walk_meets_every_tet_the_ray_does_in_order(self):
        mesh, density, sh = scene(400, 11)
        rng = np.random.default_rng(1)
        for camera in self.cameras():
            _, walks = render(mesh, spec.softplus(density), tet_rgb(mesh, sh, camera), camera)
            normals, room, dirs = geometry(mesh, camera)
            for pix in rng.choice(len(walks), 12, replace=False):
                with self.subTest(camera=camera["w2c"][:3, 3].round(2).tolist(), pix=int(pix)):
                    met = [(t_in, tet) for tet, t_in, length in walks[pix] if length > 1e-9]
                    want = {t for t, length in brute_force(normals, room, dirs[pix]).items() if length > 1e-9}
                    self.assertEqual({t for _, t in met}, want)
                    self.assertEqual([t for _, t in met], [t for _, t in sorted(met)])

    def assert_float32_walk_misses_nothing(self, mesh, camera, pixels, tol=1e-4, in_plane=False):
        """The float32 walk through each pixel, with no fault, covers the ray's span in the mesh without a
        gap or an overlap longer than tol (a skipped tet leaves a gap), as long in all as float64's; and
        each tet it gives more than tol of length is one float64 gives the same length, or, on a tie, the
        tet across one of its faces does. in_plane, for a ray in the plane of a face: the walk may split
        the face's chord between its two tets (the README's known limits), so a tet need only be one
        float64 meets, or across a face from one."""
        n32, room32, dirs32 = geometry(mesh, camera, np.float32)
        n64, room64, dirs64 = geometry(mesh, camera)
        lists = tile_lists(mesh, camera)
        tiles_x = (camera["width"] + TILE - 1) // TILE
        for pix in pixels:
            row, col = divmod(pix, camera["width"])
            steps = walk(mesh, n32, room32, lists.get((row // TILE) * tiles_x + col // TILE, []), dirs32[pix])
            met = [(float(t_in), float(length), tet) for tet, t_in, length in steps if length > 0]
            want = brute_force(n64, room64, dirs64[pix])
            msg = f"pixel {pix}"
            self.assertAlmostEqual(sum(x for _, x, _ in met), sum(want.values()), delta=tol, msg=msg)
            for (t0, x0, _), (t1, _, tet) in zip(met, met[1:]):
                self.assertAlmostEqual(t0 + x0, t1, delta=tol, msg=f"{msg}: a gap or overlap before tet {tet}")
            for _, x, tet in met:
                if x > tol:
                    near = [tet] + [int(t) for t in mesh.neighbors[tet] if t >= 0]
                    ok = any(t in want if in_plane else abs(want.get(t, -1.0) - x) < tol for t in near)
                    self.assertTrue(ok, f"{msg}: tet {tet} has {x:.6f}, float64 {want.get(tet)}")

    def test_the_float32_walk_on_rays_through_vertices_edges_and_faces(self):
        # gradcheck's tie cases (the centre pixel's ray through a vertex, or in a face's plane), and rays
        # aimed at many vertices, edge midpoints and face planes: where the exit face is ambiguous.
        import gradcheck

        rng = np.random.default_rng(13)
        for case, mesh, cams, _ in gradcheck.small_cases(np.random.default_rng(5)):
            if case in ("vertex-400", "face-400"):
                with self.subTest(case=case):
                    camera = cams[0][0]
                    self.assert_float32_walk_misses_nothing(mesh, camera, range(camera["width"] * camera["height"]),
                                                            in_plane=case == "face-400")
        mesh = tetmesh.build(400, seed=21)
        v = mesh.vertices.astype(np.float64)
        centre = 33 * 16 + 16
        inner = np.nonzero((mesh.neighbors >= 0).all(1))[0]
        for kind in ("vertex", "edge", "face"):
            for _ in range(40):
                tet = mesh.tets[rng.choice(inner)]
                if kind == "vertex":
                    camera = centre_ray_through(v[tet[0]], rng)
                elif kind == "edge":
                    camera = centre_ray_through(v[tet[:2]].mean(0), rng)
                else:  # along the face (vertices 0, 1, 2) through its centroid, as gradcheck's face case
                    g = v[tet[:3]].mean(0)
                    u = (v[tet[1]] - v[tet[0]]) / np.linalg.norm(v[tet[1]] - v[tet[0]])
                    camera = look_at(g + 6.0 * u, g, 33, 33)
                with self.subTest(kind=kind, tet=tet.tolist()):
                    self.assert_float32_walk_misses_nothing(mesh, camera, [centre, centre + 1, centre + 33],
                                                            in_plane=kind == "face")

    def test_a_walk_fault_is_raised_not_truncated(self):
        mesh, _, _ = scene(40, 5)
        camera = look_at([3.0, 2.0, 1.5], [0, 0, 0], 18, 17)
        normals, room, dirs = geometry(mesh, camera)
        listed = tile_lists(mesh, camera)[0]
        pix = next(p for p in range(18 * 17) if p % 18 < 16 and p // 18 < 16
                   and len(walk(mesh, normals, room, listed, dirs[p])) > 2)
        steps = walk(mesh, normals, room, listed, dirs[pix])
        # A walk longer than its cap stops with a fault, not with the image so far.
        self.assertEqual(len(walk(mesh, normals, room, listed, dirs[pix], cap=len(steps))), len(steps))
        with self.assertRaisesRegex(WalkFault, "capped"):
            walk(mesh, normals, room, listed, dirs[pix], cap=len(steps) - 1)
        # A hull that is not convex: the walk leaves by a face cut off from its neighbour, and the ray
        # meets a listed tet again behind it.
        first, second = steps[0][0], steps[1][0]
        cut = mesh.neighbors.copy()
        cut[first, list(cut[first]).index(second)] = -1
        with self.assertRaisesRegex(WalkFault, "reentered"):
            walk(tetmesh.TetMesh(mesh.vertices, mesh.tets, cut, mesh.meta), normals, room, listed + [second],
                 dirs[pix])

    def test_the_image_is_the_spec(self):
        mesh, density, sh = scene(400, 11)
        for camera in self.cameras():
            with self.subTest(camera=camera["w2c"][:3, 3].round(2).tolist()):
                image, walks = render(mesh, spec.softplus(density), tet_rgb(mesh, sh, camera), camera)
                want = spec.oracle_render(mesh.vertices, mesh.tets, density, sh, camera)
                self.assertLess(np.abs(image - want).max(), 1e-9)
                self.assertTrue(any(walks), "no ray met the mesh")

    def test_the_backward_formulas_are_the_forward_derivatives(self):
        mesh, density, sh = scene(40, 5)
        camera = look_at([3.0, 2.0, 1.5], [0, 0, 0], 18, 17)
        sigma, rgb = spec.softplus(density), tet_rgb(mesh, sh, camera)
        grad = np.random.default_rng(3).normal(size=(17, 18, 3))
        _, _, g_sigma, g_rgb = render(mesh, sigma, rgb, camera, grad=grad)

        def loss(s, c):
            return float((render(mesh, s, c, camera)[0] * grad).sum())

        eps = 1e-6
        for t in np.argsort(-np.abs(g_sigma))[:8]:
            up, down = sigma.copy(), sigma.copy()
            up[t] += eps
            down[t] -= eps
            self.assertAlmostEqual(g_sigma[t], (loss(up, rgb) - loss(down, rgb)) / (2 * eps), delta=1e-5)
        for t in np.argsort(-np.abs(g_rgb).sum(1))[:4]:
            for c in range(3):
                up, down = rgb.copy(), rgb.copy()
                up[t, c] += eps
                down[t, c] -= eps
                self.assertAlmostEqual(g_rgb[t, c], (loss(sigma, up) - loss(sigma, down)) / (2 * eps), delta=1e-5)
        self.assertGreater(np.abs(g_sigma).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()
