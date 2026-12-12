"""The high-quality reference sizing study on the card: one arm on one scene a run (DESIGN.md).

    <tet env>/bin/python -I study.py --arm NAME --scene-dir DIR --out DIR
        [--gsplat-python PY] [--iterations N --snapshots A,B,...] [--fit-seconds N] [--no-window-check]

Run by hand on the node, as guardcal is, one card and nothing else on it; CUDA_VISIBLE_DEVICES is read, never set.
OUT must not exist; everything is written under it, and OUT/study.json after each step, so a run cut short keeps
what it measured:
1. the quiet windows (node/windows.py): the arm's planned seconds (its fit limit, and each snapshot's scoring
   limit at the arm's expected largest mesh) must fit from now, or nothing runs (exit 3, with the wait printed);
2. the fit: fit.py in a child process group with the arm's recipe, its loop stopped at the arm's fit seconds,
   killed past those plus PAUSE_SECONDS (re-meshes and snapshots) or past LIMIT_MIB of card memory (memcap,
   NVML, the child's tree); PYTORCH_CUDA_ALLOC_CONF is tetloop's;
3. each snapshot (fit.json): score.py in a child, watched the same way and limited by score_limit (its tets and
   renders): test PSNR and SSIM, train PSNR, the renders kept for LPIPS; the last snapshot also tetref's frame
   time and the figures (FIGURE_VIEWS). A snapshot whose scoring failed keeps its mesh and model, and
   --rescore scores it again (the fit is not rerun);
4. with --gsplat-python: lpips_score.py over every snapshot's renders (the gsplat env, TORCH_HOME as given);
5. for each re-mesh, the points it added drawn over each of ADDED_VIEWS' photos (added-<stage>-<view>.png): red
   in a tet that was transparent (opacity under 0.01), blue otherwise (Book's check that refinement reaches
   structure the hull missed, and not empty space: fit.json also counts the points outside the visual hull).
--iterations with --snapshots runs an arm longer (or shorter) than planned, recorded as an override; the
refinement's schedule stays the arm's. --renderer cuda trains with trainer.py's CUDA renderer, built into OUT/build
(scores stay tetref's; fit.py cross-checks the two during the fit). Exit status: 0 measured, 1 a step failed (study.json says which),
2 usage, 3 a quiet window is too near.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CODE / "reference"))
sys.path.insert(0, str(CODE / "node"))

import blender  # noqa: E402
import hull  # noqa: E402
import memcap  # noqa: E402
import tetloop  # noqa: E402
import windows  # noqa: E402

LIMIT_MIB = 8000
ALLOC_CONF = tetloop.ALLOC_CONF
# A snapshot's scoring limit (score_limit), from the measured scoring of lego's arms (Book, 2026-11-21): a step's
# wall was 43 to 75 s for 225 or 252 renders, about 0.3 s a render whatever the mesh (fixed-200k at 1.34M tets 68 s,
# refine-holdout at 5.49M 69 s; tetref's frame itself 243 and 226 ms), plus a few seconds to start; corner colour
# took 1.3 times tet colour's (refine-corner-lego, 43 s against 56 at 1.22M tets). The limit is SCORE_MARGIN times
# SCORE_BASE_SECONDS plus, per render, SCORE_PER_RENDER and SCORE_PER_TET a tet, times COLOR_FACTOR for the corner
# and vertex layouts: at 6M tets in tet colour, 166 s a snapshot.
SCORE_MARGIN = 1.5
SCORE_BASE_SECONDS = 30
SCORE_PER_RENDER = 0.3
SCORE_PER_TET = 1e-8
COLOR_FACTOR = {"tet": 1.0, "corner": 1.5, "vertex": 1.5}
# LPIPS in the gsplat env, one step over the snapshots: measured 17 s for 2 snapshots (smoke2), 75 to 91 s for 5 or 6.
LPIPS_BASE_SECONDS = 30
LPIPS_SECONDS = 15
# Beyond the fit's loop seconds: hull, re-meshes (scoring 100 views, Delaunay, transfer) and snapshots. Measured as fit
# wall less loop: 400 s on refine-holdout-lego (tetref's probe); on the CUDA trainer 282 (refine-cuda), 293
# (refine-cuda-jitter), 286 (its 40k) and 308 s (refine-move, its rebuilds inside the loop). 1.5 times the largest, as
# the scoring limits: 600.
PAUSE_SECONDS = 600
FIGURE_VIEWS = ("r_0", "r_50", "r_150")
# The added-point figures: r_0 looks down on ship's deck; r_50 and r_100 see its rigging against the sky.
ADDED_VIEWS = ("r_0", "r_50", "r_100")
TIMING_VIEWS = 24
# A refine budget below this cannot grow the reference's first mesh at all: fixed-200k-lego's measured peak, 4792 MiB
# reserved at 1.34M tets (64ecd04).
MIN_BUDGET_MIB = 4800
# The card memory a fit's process holds beyond PyTorch's reserved pool (the CUDA context and the extension): NVML's
# peak less the fit's largest stage torch_peak_reserved_mib, 232 MiB on each of the three vden arms on 515de92 (lego
# 7016 - 6784, ficus 6896 - 6664, drums 7536 - 7304). The re-mesh budget (refine.growth_plan) reads reserved and the
# guard (watched, memcap) the whole process, so a budget over LIMIT_MIB - CONTEXT_MIB lets a stage grow into the
# guard: refine-js-logd-vden-ship on b13c970 (fresh_stage_memory, budget 8200) was killed at NVML 8084 MiB in stage 4
# at 3.41M tets (Book, 2026-11-26). The stale peak had held lego, ficus and drums under it. A stage's reserved peak
# has come in under its projection (the stage before's peak times the growth) every time: drums stage 6 7304
# against 8200, lego 6784 against 8200, ship stages 1 to 3 5776, 6034 and 6832 against 8200, 8086 and 8200, and
# ship's stage 4 had about 7852 reserved (8084 less the context) when it was killed, against 8198. So
# BUDGET_MARGIN_MIB covers a stage that meets its projection, plus reserved's block rounding.
CONTEXT_MIB = 232
BUDGET_MARGIN_MIB = 168
MAX_BUDGET_MIB = LIMIT_MIB - CONTEXT_MIB - BUDGET_MARGIN_MIB  # 7600, at the campaign GPU's limit
# The guard per card (Book, 2026-11-26): the campaign GPU under Ray's 8500 reservation, the second GPU lent whole (about 9.4 GB
# usable, a foreign process beside us). --limit-mib overrides; a card not named here gets LIMIT_MIB. fit.py gets the
# same limit as --guard-mib and caps each re-mesh by its own measured overhead (fit.ProcessMemory), so CONTEXT_MIB is
# only the plan-time check's assumption.
CARD_LIMIT_MIB = {"2080 Ti": 8000, "3080": 9000}


def max_budget(limit_mib: float) -> float:
    """The largest refine budget a plan may carry under a guard of limit_mib."""
    return limit_mib - CONTEXT_MIB - BUDGET_MARGIN_MIB


def card_name() -> str | None:
    """The card CUDA_VISIBLE_DEVICES names, from NVML (nvmlDeviceGetName), or None when it can't be read."""
    import ctypes
    try:
        nvml = memcap.Nvml()
        handle = nvml.card(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        buf = ctypes.create_string_buffer(96)
        if nvml.lib.nvmlDeviceGetName(handle, buf, ctypes.c_uint(96)) != 0:
            return None
        return buf.value.decode(errors="replace")
    except Exception:  # noqa: BLE001
        return None


def card_limit(name: str | None) -> float:
    for key, limit in CARD_LIMIT_MIB.items():
        if name and key in name:
            return limit
    return LIMIT_MIB
FORMAT = "aos-ch13-hqref-study-1"

ARMS = {
    # Lego and ship first (DESIGN.md): re-meshes at 200 and 400 with every train view scored, 40 test views.
    "smoke": {"recipe": {"iterations": 600, "snapshots": [300],
                         "refine": {"every": 200, "until": 400}},
              "fit_seconds": 1200, "test_views": 40, "train_views": 10, "timing_views": 8, "expect_tets": 2_000_000},
    "fixed-200k": {"recipe": {"iterations": 20000, "snapshots": [2500, 5000, 10000, 15000]},
                   "fit_seconds": 12600, "expect_tets": 1_400_000},
    "fixed-400k": {"recipe": {"points": 400_000, "iterations": 16000, "snapshots": [2000, 4000, 8000, 12000]},
                   "fit_seconds": 12600, "expect_tets": 2_800_000},
    "refine": {"recipe": {"iterations": 20000, "snapshots": [3000, 6000, 9000, 12000, 16000], "refine": {}},
               "fit_seconds": 14400, "expect_tets": 10_000_000},
    # Corner colour's peak: refine-corner-lego (64ecd04) went from 4806 to 5832 MiB reserved at the switch on its
    # 1.22M-tet mesh, 1.21 times (not Phase 1's 1.8 per hit segment: per-tet arrays dominate). Its mesh grows to
    # 5600 MiB in tet colour, about 6800 after the switch. Its first budget, 4000 MiB, was below the first stage's
    # 4792 MiB peak, so it never grew (MIN_BUDGET_MIB now refuses that).
    "refine-corner": {"recipe": {"iterations": 16000, "snapshots": [3000, 6000, 9000, 12000],
                                 "refine": {"budget_mib": 5600}, "corner_at": 9000},
                      "fit_seconds": 14400, "expect_tets": 5_000_000},
}
# The next lego arms (Book, 2026-11-20; GENERALISE.md): refine's recipe, each with the same ten train views held out
# (fit.HOLDOUT) so train, held-out and test PSNR are all reported; refine-holdout is refine itself on that split,
# every other arm's baseline. TV weights from the CPU ball (test_hqref's 40 px ball, refine, 480 iterations): 1e-2
# clearly visible (train -1.45 dB), 2.5e-3 its quarter (held-out +1.1 dB, test +0.8 dB over none).
HOLDOUT = [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]
_REFINE = {"iterations": 20000, "snapshots": [3000, 6000, 9000, 12000, 16000], "refine": {}, "holdout": HOLDOUT}
ARMS.update({
    "refine-holdout": {"recipe": dict(_REFINE), "fit_seconds": 14400, "expect_tets": 10_000_000},
    "refine-tv-hi": {"recipe": dict(_REFINE, tv={"density": 1e-2, "color": 1e-2}), "fit_seconds": 14400,
                     "expect_tets": 10_000_000},
    "refine-tv-lo": {"recipe": dict(_REFINE, tv={"density": 2.5e-3, "color": 2.5e-3}), "fit_seconds": 14400,
                     "expect_tets": 10_000_000},
    "refine-sh1lo": {"recipe": dict(_REFINE, lr_sh1=0.0005), "fit_seconds": 14400, "expect_tets": 10_000_000},
    "refine-vertex": {"recipe": dict(_REFINE, color="vertex"), "fit_seconds": 14400, "expect_tets": 10_000_000},
    # Stage 2 (MOVING.md), as a pair that differs only in "vertices" (Book, 2026-11-20). refine-cuda is refine-holdout
    # on the CUDA trainer with max_tets 6M: its memory a hit is far below tetref's, so its growth runs at 1.4x a
    # stage to the cap where tetref's was budget-held, and the cap keeps it near refine-lego's 5.75M; against
    # refine-holdout it shows what the renderer and that growth do to a fit (calib-2's question, end to end).
    # refine-move is refine-cuda with the vertices moving. fit_seconds is about twice the expected fit: calib-1
    # measured 0.097 s a step at 1.34M tets and 0.119 at 2M, so about 0.15 at 6M and 20k steps in about 3000 s;
    # moving adds the geometry backward and the swaps (budgets, transfer), about 1.5x. Neither runs before Book has
    # reviewed calib-2 and refine-holdout is in.
    "refine-cuda": {"recipe": dict(_REFINE, refine={"max_tets": 6_000_000}, renderer="cuda"),
                    "fit_seconds": 6000, "expect_tets": 6_000_000},
    "refine-move": {"recipe": dict(_REFINE, refine={"max_tets": 6_000_000}, renderer="cuda", vertices={}),
                    "fit_seconds": 9000, "expect_tets": 6_000_000},
    # BAR.md lever 1 (Book, 2026-11-20): refine-cuda with sub-pixel ray jitter, one field changed, after the CPU
    # ball's sign check (BAR.md "Ball checks": test +1.19 dB, held-out +1.31 over refine, every one of 4 seeds). Jitter
    # costs no render time. Lever 2, the random background, lost 1.22 dB test on the same ball, so it has no arm
    # (Book's rule: an arm only on a positive sign); fit.py keeps it ("background": "random") and its tests.
    "refine-cuda-jitter": {"recipe": dict(_REFINE, refine={"max_tets": 6_000_000}, renderer="cuda", jitter=True),
                           "fit_seconds": 6000, "expect_tets": 6_000_000},
})
# The generalisation arms on the CUDA trainer (Book, 2026-11-20, after calib-2 approved it for fixed vertices): each is
# refine-cuda plus its one field, about 2 h a fit instead of 4.75 with tetref. The tetref arms above stay, unscheduled;
# refine-holdout against refine-cuda links the two. refine-cuda-vertex renders through the corner path (the vertex
# colours gathered to the corners), measured at 1.21x the memory and unmeasured in time on the card, so its cap is
# 9000 s; a fit truncated before 20k voids its comparison, as for refine-move.
_CUDA = dict(_REFINE, refine={"max_tets": 6_000_000}, renderer="cuda")
ARMS.update({
    "refine-cuda-tv-lo": {"recipe": dict(_CUDA, tv={"density": 2.5e-3, "color": 2.5e-3}), "fit_seconds": 6000,
                          "expect_tets": 6_000_000},
    "refine-cuda-tv-hi": {"recipe": dict(_CUDA, tv={"density": 1e-2, "color": 1e-2}), "fit_seconds": 6000,
                          "expect_tets": 6_000_000},
    "refine-cuda-sh1lo": {"recipe": dict(_CUDA, lr_sh1=0.0005), "fit_seconds": 6000, "expect_tets": 6_000_000},
    "refine-cuda-vertex": {"recipe": dict(_CUDA, color="vertex"), "fit_seconds": 9000, "expect_tets": 6_000_000},
})
# Jitter in the base recipe (Book, 2026-11-21): refine-cuda-jitter-lego (5f68038) tested 28.95, +1.04 over
# refine-cuda, its train-test gap 4.95 dB against 12.72 (gsplat's 4.07), still rising at 20k. What TV, SH1 or vertex
# colour do to an overfit model is not what they do to a jittered one, so every later arm is _JIT plus its one field;
# the refine-cuda-* arms above stay, unscheduled. refine-jit-move's cap is refine-move's. The run length is measured on
# refine-cuda-jitter itself with the overrides (README).
# 40k iterations from here (Book, 2026-11-21): refine-cuda-jitter at 40k (refine-cuda-jitter-40k-lego) tested 29.36,
# +0.41 over its 20k, flattening. The refine-jit arms run 40k with snapshots at 10k, 20k and 30k; the re-meshes stay at
# 1500 to 9000 and the rate decays over the 40k. Their caps from the measured loops: refine-cuda-jitter-40k 6638 s
# (12000, 1.8x); refine-move 6753 s for 20k (21000 for 40k, 1.55x); the vertex layout is not timed on the card (18000).
# _JIT stays refine-cuda-jitter's own recipe (20k), the 20k baseline; refine-jit is _JIT at 40k, the new baseline.
_JIT = dict(_CUDA, jitter=True)
_JIT40 = dict(_JIT, iterations=40000, snapshots=[10000, 20000, 30000])
ARMS.update({
    "refine-jit": {"recipe": dict(_JIT40), "fit_seconds": 12000, "expect_tets": 6_000_000},
    "refine-jit-tv-lo": {"recipe": dict(_JIT40, tv={"density": 2.5e-3, "color": 2.5e-3}), "fit_seconds": 12000,
                         "expect_tets": 6_000_000},
    "refine-jit-tv-hi": {"recipe": dict(_JIT40, tv={"density": 1e-2, "color": 1e-2}), "fit_seconds": 12000,
                         "expect_tets": 6_000_000},
    "refine-jit-sh1lo": {"recipe": dict(_JIT40, lr_sh1=0.0005), "fit_seconds": 12000, "expect_tets": 6_000_000},
    "refine-jit-vertex": {"recipe": dict(_JIT40, color="vertex"), "fit_seconds": 18000, "expect_tets": 6_000_000},
    "refine-jit-move": {"recipe": dict(_JIT40, vertices={}), "fit_seconds": 21000, "expect_tets": 6_000_000},
    # The motion unthrottled (Book, 2026-11-21; MOVING.md "After refine-move"): on refine-move-lego every swap after
    # real motion reverted and the all-or-nothing guard froze the vertices for about 1450 steps after a re-mesh. Local
    # revert and guard (only the vertices of inverted tets go back) with the budget at 0.5: "agc" on the CPU ball.
    "refine-jit-move2": {"recipe": dict(_JIT40, vertices={"revert": "local", "guard": "local", "budget": 0.5}),
                         "fit_seconds": 21000, "expect_tets": 6_000_000},
    # Ship's cap (Book, 2026-11-21): refine-cuda-jitter-40k-ship was budget-held from its second re-mesh at 3.50M tets
    # (27.70 test), its torch reserved 1.4 GB above allocated and NVML at 7204 MiB against memcap's 8000. The refine
    # budget at 7200 reserved (not 7400: a growth step predicts from the last stage's peak, and an overshoot past 8000
    # kills the run). Ship by convention; if the extra tets buy about 0.3 dB, a backward that recomputes each band's
    # hits instead of keeping them becomes worth its half day.
    "refine-jit-ship-b7200": {"recipe": dict(_JIT40, refine={"max_tets": 6_000_000, "budget_mib": 7200}),
                              "fit_seconds": 12000, "expect_tets": 6_000_000},
})
# SH1 at a tenth of its rate in the base too (Book, 2026-11-21): refine-jit-sh1lo-lego tested 29.72 (+0.37 over
# refine-jit), held-out 29.85, gap 4.23, better on every metric. _JS is its recipe; refine-js-sh1x takes SH1 one step
# further down; refine-js-vertex replaces refine-jit-vertex (not run); refine-js-move2 runs only once refine-jit-move2's
# rerun on 42e5393 completes without a crash.
_MOVE2 = {"revert": "local", "guard": "local", "budget": 0.5}
_JS = dict(_JIT40, lr_sh1=0.0005)
_MOVE5 = dict(_MOVE2, degenerate=True, degenerate_rule="anchor", orient="index")
ARMS.update({
    "refine-js": {"recipe": dict(_JS), "fit_seconds": 12000, "expect_tets": 6_000_000},
    "refine-js-sh1x": {"recipe": dict(_JS, lr_sh1=0.00015), "fit_seconds": 12000, "expect_tets": 6_000_000},
    "refine-js-vertex": {"recipe": dict(_JS, color="vertex"), "fit_seconds": 18000, "expect_tets": 6_000_000},
    "refine-js-move2": {"recipe": dict(_JS, vertices=dict(_MOVE2)), "fit_seconds": 21000, "expect_tets": 6_000_000},
    # refine-jit-move2's reruns died on a NaN (8543, then 4220 with the vertices finite). refine-jit-move3 is move2
    # with degenerate tets counted as inverted (moving.py "degenerate"; the CPU ball: test +0.28, held-out +0.36 over
    # move2, 2 seeds); a move2 rerun on this commit dumps the state at the first non-finite value (fit.py).
    "refine-jit-move3": {"recipe": dict(_JIT40, vertices=dict(_MOVE2, degenerate=True)), "fit_seconds": 21000,
                         "expect_tets": 6_000_000},
    # move3 with non-finite gradient rows masked instead of stopping (move2-r3's NaN: a float32 face flip on a flat
    # tet, an infinite segment, 0 x inf in the backward; MOVING.md).
    "refine-jit-move4": {"recipe": dict(_JIT40, vertices=dict(_MOVE2, degenerate=True), nonfinite="mask"),
                         "fit_seconds": 21000, "expect_tets": 6_000_000},
    # move4 with the leak closed and the root fixed (Book, 2026-11-22, after move3 stopped at 23346): exemptions from
    # the anchor, not the step, with an absolute height floor (moving.py degenerate_rule "anchor"), and face
    # orientation by index in render_geom (orient "index"). move3 ran 0.50 to 0.97 s a step, so 40k is about 10 h:
    # fit_seconds 36000; the stage profiles (fit.py PROFILE_EVERY, moving.py seconds) say where the time goes.
    "refine-jit-move5": {"recipe": dict(_JIT40, vertices=dict(_MOVE5), nonfinite="mask"),
                         "fit_seconds": 36000, "expect_tets": 6_000_000},
    # The density ceiling (Book, 2026-11-22): under 1% of any scene's region tets reach opacity 0.7, raw densities top
    # out at 210 to 280. On the CPU ball with a hard opaque surface (2 seeds), log density tested +0.67 dB and
    # optical thickness +0.71 over softplus, with 1.6% and 0.9% of tets at opacity 0.9 or more against none.
    "refine-js-logd": {"recipe": dict(_JS, density_param="log"), "fit_seconds": 12000, "expect_tets": 6_000_000},
    "refine-js-tau": {"recipe": dict(_JS, density_param="tau"), "fit_seconds": 12000, "expect_tets": 6_000_000},
    # refine-js-logd-lego tested 31.64 at 40k, +1.92 dB over refine-jit-sh1lo (29.72) at the same s/it: log density
    # is the new base (Book, 2026-11-22). Its motion arm is move5's vertices on it: log needs no size rescale through
    # a swap (sigma = exp(param) moves with its tet), unlike tau, which still refuses moving vertices.
    "refine-js-logd-move5": {"recipe": dict(_JS, density_param="log", vertices=dict(_MOVE5), nonfinite="mask"),
                             "fit_seconds": 36000, "expect_tets": 6_000_000},
    # More tets at sharp densities (Book, 2026-11-23; MEMO-capacity.md arm 1): lego's 6M was max_tets, not memory
    # (stages 5 and 6 at 6122 and 6582 MiB reserved). The stage fit puts about 7.5M under 7200 reserved, the budget
    # b7200 ran clean at; s/it about 0.21 against 0.178, so fit_seconds 14000 against logd's 12000.
    "refine-js-logd-t75": {"recipe": dict(_JS, density_param="log",
                                          refine={"max_tets": 7_500_000, "budget_mib": 7200}),
                           "fit_seconds": 14000, "expect_tets": 7_500_000},
    # Arm 2 (Book, 2026-11-24; MEMO-capacity.md, place.py): t75 was null (6.96M tets, test -0.02), so tets are placed,
    # not added: at logd's 6M, each new point where the score views' error rays end in its tet (refine "place"
    # "error"), under today's summed score. Expectation: edges hold 89% of logd's test error at 24.6 dB, and 4x4
    # supersampled scoring gains them only +0.49 (aliasing.py), so their error is geometry; a guess of 0 to +0.3 dB.
    # The CPU ball (40 px, about 7k tets, 12 seeds; fitting-limited, a weak gate for lego at 6M) against sum +
    # Dirichlet: test -0.20 +- 0.24, held-out -0.12 +- 0.25, not clearly worse. Its pair with the "consistent" score
    # tested -0.67 +- 0.19 (held-out -0.41 +- 0.15; the score alone -0.35 +- 0.21), clearly worse, so no arm runs it
    # (Book's rule: worse is a mean at or under -2 s.e.). Each re-mesh walks the hits of 100 views (about a minute
    # more a stage): fit_seconds 13000 against logd's 12000.
    "refine-js-logd-place-sum": {"recipe": dict(_JS, density_param="log", refine=dict(_JS["refine"], place="error")),
                                 "fit_seconds": 13000, "expect_tets": 6_000_000},
    # Lever 1 (MEMO-edges.md; decision 21, 2026-11-24): place-sum with density per vertex, log-linear in each tet,
    # colour per tet (vdensity.py, trainer.render_vertex), refined with the vertex field. The edge ball: +2.18 dB on
    # test edges, +1.41 held-out, over 3 seeds. The sanity pair on logd-lego's fixed 6M mesh (2404d29, 40k from
    # scratch, no refinement): vertex 32.930 test against tet 31.825 (+1.105; edges +0.89, inside +0.75, held-out
    # +1.29), 0.4436 s/it against 0.1779, peak allocated 6686 MiB (calib_vertex: 6749). The budget check reads a
    # refinement stage's reserved peak: logd's at 6.0M is 6362 MiB, plus calib's vertex excess (+1762) is about
    # 8124, so budget_mib was 8200 (Book, 2026-11-25) for lego, ficus and drums (515de92, held under the guard by the
    # stale peak: NVML 7016, 6896, 7536). From 2026-11-26 it is MAX_BUDGET_MIB, 7600: at 8200 ship grew into the
    # guard under fresh_stage_memory. fit_seconds: logd's loop shape (first 10k at 0.72 of the steady rate) at 0.4436 s/it is about
    # 16.5k s, with re-mesh and snapshot overhead about 17k; 26000 is 1.5x that.
    "refine-js-logd-vden": {"recipe": dict(_JS, density_param="log", density_layout="vertex",
                                           refine=dict(_JS["refine"], place="error", budget_mib=MAX_BUDGET_MIB)),
                            "budget_from_limit": True, "fit_seconds": 26000, "expect_tets": 6_000_000},
})
# Lever 1, per-vertex colour (decision 23; MEMO-edges.md): refine-js-logd-vden with colour per vertex under the
# const colour term (Book, 2026-11-26, after the edge ball: test +0.43 and held-out +0.47 over vden, within 0.01 of
# exact). Calib r2 (calib_vcolour on 1935229, campaign GPU, vden's fitted drums and lego): a step is 2.27 and 2.30 times
# vden's (0.917 and 0.862 s/it against 0.404 and 0.375), the scoring render 1.25 and 1.26 times (COLOR_FACTOR's
# vertex 1.5 covers it); torch peak allocated 220 and 86 MiB under vden's (per-vertex colour's parameters and Adam
# state are a sixth of per-tet's), reserved 320 MiB over. fit_seconds: vden-drums' loop (15556 s) at 2.27 is about
# 35.3k s, 53000 is 1.5x that. The -10k arm is the same run stopped at 10k (fit.py stop_at; Book: one night on the
# campaign GPU, against vden-drums' own 10k snapshot): vden-drums' 10k loop (3221 s) at 2.27 is about 7.3k s, 11000 is
# 1.5x that.
_VCOL = dict(ARMS["refine-js-logd-vden"]["recipe"], color="vertex", colour_term="const")
ARMS.update({
    "refine-js-logd-vcol": {"recipe": dict(_VCOL), "budget_from_limit": True, "fit_seconds": 53000,
                            "expect_tets": 6_000_000},
    "refine-js-logd-vcol-10k": {"recipe": dict(_VCOL, stop_at=10000), "budget_from_limit": True,
                                "fit_seconds": 11000, "expect_tets": 6_000_000},
})
# The control for ship vcol-10k r2 (Book, 2026-11-27): it tested 0.205 under vden-ship r3's 10k snapshot, but r3 ran
# on the second GPU (guard 9000) and r2 on the campaign GPU (8000, budget 7600, 24.5% fewer tets). refine-js-logd-vden-10k is
# vden stopped at 10k, the same card and budget as r2, so vcol is the only difference. fit_seconds: r3's 10k loop
# (2791 s on the second GPU) times the campaign GPU's 1.41 (vden-ship on b13c970, stages 0 to 3) is about 3.9k s; 6000 is 1.5x.
ARMS.update({
    "refine-js-logd-vden-10k": {"recipe": dict(ARMS["refine-js-logd-vden"]["recipe"], stop_at=10000),
                                "budget_from_limit": True, "fit_seconds": 6000, "expect_tets": 6_000_000},
})
# Ficus (Book, 2026-11-22): refine-jit-sh1lo-ficus-r2 tested 25.85, its foliage semi-transparent; its re-meshes put
# 80 to 92% of the points they added outside the hull into opaque tets a median 0.5 to 0.9 voxel past it. Shell
# placement seeds a canopy's envelope, not the leaves inside it, and its margin at exp(-d). refine-js-margin weights
# the margin like the inside (placement.py's outer_voxels = shell_voxels; reference/hull.py is unchanged);
# refine-js-fill seeds the region uniformly.
ARMS.update({
    "refine-js-margin": {"recipe": dict(_JS, placement=dict(hull.PLACEMENT, outer_voxels=4.0)),
                         "fit_seconds": 12000, "expect_tets": 6_000_000},
    "refine-js-fill": {"recipe": dict(_JS, placement=dict(hull.PLACEMENT, mode="fill")),
                       "fit_seconds": 12000, "expect_tets": 6_000_000},
})


def arm_plan(name: str, iterations: int | None = None, snapshots: list | None = None,
             fit_seconds: float | None = None, renderer: str | None = None, limit_mib: float = LIMIT_MIB) -> dict:
    """The arm's recipe overrides and limits, with any override applied and checked (fit.merged); an arm with
    "budget_from_limit" takes max_budget(limit_mib) as its refine budget."""
    import fit
    if name not in ARMS:
        raise ValueError(f"arm is one of {sorted(ARMS)}, not {name!r}")
    if (iterations is None) != (snapshots is None):
        raise ValueError("--iterations and --snapshots go together")
    arm = json.loads(json.dumps(ARMS[name]))
    if iterations is not None:
        arm["recipe"].update(iterations=iterations, snapshots=snapshots)
        arm["override"] = {"iterations": iterations, "snapshots": snapshots}
    if fit_seconds is not None:
        arm["fit_seconds"] = fit_seconds
        arm.setdefault("override", {})["fit_seconds"] = fit_seconds
    if renderer is not None:
        arm["recipe"]["renderer"] = renderer
        arm.setdefault("override", {})["renderer"] = renderer
    if arm.get("budget_from_limit"):
        arm["recipe"]["refine"] = dict(arm["recipe"]["refine"], budget_mib=max_budget(limit_mib))
    arm["limit_mib"] = limit_mib
    arm["merged"] = fit.merged(arm["recipe"])
    r = arm["merged"]["refine"]
    if r is not None and r["budget_mib"] < MIN_BUDGET_MIB:
        raise ValueError(f"refine budget {r['budget_mib']} MiB is under the first mesh's peak ({MIN_BUDGET_MIB}): "
                         "it would never grow")
    if r is not None and r["budget_mib"] > max_budget(limit_mib):
        raise ValueError(f"refine budget {r['budget_mib']} MiB is over MAX_BUDGET_MIB ({max_budget(limit_mib)} under "
                         f"a {limit_mib} MiB guard): reserved plus the process's {CONTEXT_MIB} MiB beyond it would "
                         "reach the guard")
    arm.setdefault("test_views", None)
    arm.setdefault("train_views", 25)
    arm.setdefault("timing_views", TIMING_VIEWS)
    arm.setdefault("expect_tets", arm["merged"]["refine"]["max_tets"] if arm["merged"]["refine"] else 3_000_000)
    return arm


def snapshot_renders(arm: dict, last: bool) -> int:
    """The renders score.py makes of a snapshot: test, train, and on the last the timed frames and their warmup."""
    import score
    test = arm["test_views"] or 200
    return test + arm["train_views"] + ((arm["timing_views"] + score.TIMING_WARMUP) if last else 0)


def score_limit(tets: int, renders: int, color: str = "tet") -> float:
    return SCORE_MARGIN * COLOR_FACTOR[color] * (SCORE_BASE_SECONDS + renders * (SCORE_PER_RENDER + SCORE_PER_TET * tets))


def lpips_limit(snapshots: int) -> float:
    return SCORE_MARGIN * (LPIPS_BASE_SECONDS + LPIPS_SECONDS * snapshots)


def last_color(merged: dict) -> str:
    """The layout the arm's snapshots end in (the corner switch, or its own colour): the costlier one to score."""
    return "corner" if merged["corner_at"] is not None else merged["color"]


def planned_seconds(arm: dict, rescore: bool = False) -> float:
    """The arm's whole span for the window check, the sum of its children's limits: its fit (unless rescoring), every
    snapshot's scoring at the arm's expected largest mesh and in its last layout, and LPIPS. With stop_at, only the
    snapshots before it and the last."""
    stop = arm["merged"].get("stop_at")
    n = len([s for s in arm["merged"]["snapshots"] if stop is None or s < stop]) + 1
    color = last_color(arm["merged"])
    scoring = sum(score_limit(arm["expect_tets"], snapshot_renders(arm, k == n - 1), color) for k in range(n))
    return (0 if rescore else arm["fit_seconds"] + PAUSE_SECONDS) + scoring + lpips_limit(n)


def child_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    env["PYTORCH_CUDA_ALLOC_CONF"] = ALLOC_CONF
    return env


def watched(cmd: list, seconds: float, env: dict | None = None, limit_mib: float = LIMIT_MIB) -> dict:
    """cmd in a child process group, its card memory watched (killed over limit_mib) and killed past seconds:
    {"exit", "timed_out", "wall_seconds", "nvml", "stdout_json", "stderr_tail"}."""
    nvml = memcap.Nvml()
    handle = nvml.card(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    t0 = time.perf_counter()
    child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
                             env=env or child_env())

    def kill():
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    with memcap.Watch(lambda: nvml.processes(handle), root_pid=child.pid, limit_mib=limit_mib, on_over=kill) as watch:
        try:
            stdout, stderr = child.communicate(timeout=max(1.0, seconds))
            timed_out = False
        except subprocess.TimeoutExpired:
            kill()
            stdout, stderr = child.communicate()
            timed_out = True
    result = {"exit": child.returncode, "timed_out": timed_out, "wall_seconds": time.perf_counter() - t0,
              "nvml": watch.result(), "stderr_tail": stderr[-3000:]}
    try:
        result["stdout_json"] = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        result["stdout_json"] = None
    return result


def project(points: np.ndarray, camera: dict) -> np.ndarray:
    """[n, 2] pixel coordinates (column, row) of world points; NaN behind the camera."""
    w2c = np.asarray(camera["w2c"], np.float64)
    K = np.asarray(camera["K"], np.float64)
    p = np.asarray(points, np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    z = p[:, 2:3]
    uv = (p[:, :2] / np.where(z > 0, z, np.nan)) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv - 0.5  # pixel (row i, column j) has its centre at (j + 0.5, i + 0.5)


def added_figure(scene_dir: Path, view: str, points: np.ndarray, transparent: np.ndarray, size: int, path: Path) -> dict:
    """The test view's photo, dimmed, with each added point a pixel: red if its tet was transparent, blue if not."""
    from PIL import Image
    data = blender.load_split(scene_dir, "test", size)
    import visuals
    i = visuals.view_index(data.names, view)
    img = (0.35 * data.images[i].astype(np.float64) + 0.65 * 255).astype(np.uint8)
    uv = project(points, tetloop.camera(data, i))
    col, row = np.rint(uv[:, 0]), np.rint(uv[:, 1])
    ok = np.isfinite(col) & np.isfinite(row) & (col >= 0) & (col < size) & (row >= 0) & (row < size)
    for flag, rgb in ((False, (40, 80, 230)), (True, (230, 30, 30))):
        sel = ok & (np.asarray(transparent, bool) == flag)
        img[row[sel].astype(int), col[sel].astype(int)] = rgb
    Image.fromarray(img, "RGB").save(path, format="PNG", optimize=True)
    return {"view": view, "points": int(len(points)), "in_view": int(ok.sum()),
            "transparent": int(np.asarray(transparent, bool).sum())}


def run(arm_name: str, scene_dir: Path, out: Path, arm: dict, gsplat_python: str | None, window_check: bool,
        device: str = "cuda", rescore: bool = False, build_dir: Path | None = None,
        limit_mib: float | None = None) -> int:
    """The arm on the scene into out; with rescore, out's fit again (it must hold one): every snapshot without a
    score is scored, and LPIPS taken where it is missing, the rest of study.json kept."""
    guard_mib = limit_mib if limit_mib is not None else arm.get("limit_mib", LIMIT_MIB)
    if rescore:
        report = json.loads((out / "study.json").read_text())
        if report["arm"] != arm_name or report["scene"] != scene_dir.name:
            print(f"study: {out} holds {report['arm']} on {report['scene']}", file=sys.stderr)
            return 2
        arm = report["plan"]
    else:
        report = {"format": FORMAT, "arm": arm_name, "scene": scene_dir.name, "plan": arm, "steps": {},
                  "snapshots": [], "complete": False, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    save = lambda: (out / "study.json").write_text(json.dumps(report, indent=1))  # noqa: E731
    fit_dir = out / "fit"
    seconds = planned_seconds(arm, rescore)
    if window_check:
        now = datetime.now(windows.PACIFIC)
        start = windows.planned_start(now, seconds)
        wait = (start - now).total_seconds()
        if wait > 1:
            print(f"study: {seconds:.0f} s would cross a quiet window; start after "
                  f"{start.astimezone(windows.PACIFIC):%Y-%m-%d %H:%M %Z} ({wait:.0f} s)", file=sys.stderr)
            return 3
    if rescore:
        report.setdefault("rescored", []).append(datetime.now(windows.PACIFIC).isoformat())
        failed = report["steps"]["fit"]["exit"] != 0
    else:
        out.mkdir(parents=True)
        report["started"] = datetime.now(windows.PACIFIC).isoformat()
        report["planned_seconds"] = seconds
        report["limit_mib"] = guard_mib
        save()
        recipe_path = out / "recipe.json"
        recipe_path.write_text(json.dumps(arm["recipe"]))
        fit_cmd = [sys.executable, "-I", str(HERE / "fit.py"), "--scene-dir", str(scene_dir), "--out", str(fit_dir),
                   "--recipe", str(recipe_path), "--seconds", str(arm["fit_seconds"]), "--device", device,
                   "--build-dir", str(build_dir or out / "build"), "--guard-mib", str(guard_mib)]
        report["steps"]["fit"] = watched(fit_cmd, arm["fit_seconds"] + PAUSE_SECONDS, limit_mib=guard_mib)
        failed = report["steps"]["fit"]["exit"] != 0
    fit_log = json.loads((fit_dir / "fit.json").read_text()) if (fit_dir / "fit.json").exists() else None
    report["fit"] = None if fit_log is None else {k: fit_log.get(k) for k in (
        "stages", "remesh", "corner", "complete", "truncated", "stopped_at", "iterations_run", "loop_seconds",
        "paused_seconds", "wall_seconds", "mesh_seconds")}
    save()
    snaps = fit_log["snapshots"] if fit_log else []
    size = arm["merged"]["size"]
    rows = {row["iteration"]: row for row in report["snapshots"]}
    report["snapshots"] = []
    renders = []
    for k, snap in enumerate(snaps):
        last = k == len(snaps) - 1
        r = out / "renders" / f"test-{snap['iteration']:06d}.npz"
        row = rows.get(snap["iteration"])
        if row is not None and row.get("score") is not None:
            report["snapshots"].append(row)
            renders.append(r)
            continue
        r.parent.mkdir(exist_ok=True)
        cmd = [sys.executable, "-I", str(HERE / "score.py"), "--scene-dir", str(scene_dir),
               "--mesh", str(fit_dir / snap["mesh"]), "--model", str(fit_dir / snap["model"]), "--renders", str(r),
               "--train-views", str(arm["train_views"]), "--device", device,
               "--holdout", ",".join(str(v) for v in arm["merged"]["holdout"])]
        if arm["test_views"]:
            cmd += ["--test-views", str(arm["test_views"])]
        if last:
            cmd += ["--timing-views", str(arm["timing_views"]), "--figures", str(out / "figures"),
                    "--figure-views", ",".join(FIGURE_VIEWS)]
        limit = score_limit(snap["tets"], snapshot_renders(arm, last), snap.get("color") or "tet")
        step = watched(cmd, limit)
        row = dict(snap, score=step["stdout_json"], score_limit_seconds=limit,
                   score_step={k: v for k, v in step.items() if k != "stdout_json"})
        report["snapshots"].append(row)
        failed |= step["exit"] != 0
        if step["exit"] == 0:
            renders.append(r)
        save()
    missing = [r for r, row in zip(renders, [x for x in report["snapshots"] if x.get("score") is not None])
               if "lpips" not in row]
    if gsplat_python and missing:
        lp = out / f"lpips-{len(report['steps']) - 1}.json"
        cmd = [gsplat_python, "-I", str(HERE / "lpips_score.py"), "--scene-dir", str(scene_dir), "--out", str(lp)]
        for r in missing:
            cmd += ["--renders", str(r)]
        step = watched(cmd, lpips_limit(len(missing)), env=dict(os.environ))
        report["steps"][lp.stem] = {k: v for k, v in step.items() if k != "stdout_json"}
        if step["exit"] == 0:
            values = json.loads(lp.read_text())
            for row in report["snapshots"]:
                v = values.get(f"test-{row['iteration']:06d}.npz")
                if v:
                    row["lpips"] = {"views": v["views"], "lpips_vgg": v["lpips_vgg"], "lpips_vgg_3dgs": v["lpips_vgg_3dgs"]}
        failed |= step["exit"] != 0
        save()
    for x in (report["fit"] or {}).get("remesh") or []:
        pts = fit_dir / f"added-{x['stage']}.npy"
        flags = fit_dir / f"added-{x['stage']}-transparent.npy"
        if pts.exists() and flags.exists():
            (out / "figures").mkdir(exist_ok=True)
            names = {Path(n).stem for n in blender.load_split(scene_dir, "test", size, with_images=False).names}
            x["figures"] = {v: added_figure(scene_dir, v, np.load(pts), np.load(flags), size,
                                            out / "figures" / f"added-{x['stage']}-{v}.png")
                            for v in ADDED_VIEWS if v in names}
    report["complete"] = True
    report["finished"] = datetime.now(windows.PACIFIC).isoformat()
    report["failed"] = bool(failed)
    save()
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gsplat-python")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--snapshots")
    ap.add_argument("--fit-seconds", type=float)
    ap.add_argument("--no-window-check", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rescore", action="store_true", help="score OUT's fit again where a snapshot has no score")
    ap.add_argument("--renderer", choices=("tetref", "cuda"), help="the training renderer (default the arm's: tetref)")
    ap.add_argument("--limit-mib", type=float, help="the card-memory guard (default by card: CARD_LIMIT_MIB)")
    ap.add_argument("--build-dir", help="a trainer build to load (trainer.py --prebuild; its build.json and ext/), "
                                        "not compiled again; default OUT/build, built on first use")
    args = ap.parse_args(argv)
    try:
        snaps = None if args.snapshots is None else [int(s) for s in args.snapshots.split(",") if s]
        limit = args.limit_mib if args.limit_mib is not None else card_limit(card_name())
        arm = arm_plan(args.arm, args.iterations, snaps, args.fit_seconds, args.renderer, limit)
    except ValueError as e:
        print(f"study: {e}", file=sys.stderr)
        return 2
    out = Path(args.out)
    if args.rescore != (out / "study.json").exists() or (not args.rescore and out.exists()):
        print(f"study: {out} " + ("holds no study to rescore" if args.rescore else "exists"), file=sys.stderr)
        return 2
    return run(args.arm, Path(args.scene_dir), out, arm, args.gsplat_python, not args.no_window_check, args.device,
               args.rescore, Path(args.build_dir) if args.build_dir else None, limit)


if __name__ == "__main__":
    sys.exit(main())
