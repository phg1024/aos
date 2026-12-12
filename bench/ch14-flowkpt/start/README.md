# Facial landmarks by flow matching: the starting point

This is the flow-matching landmark model from `../upstream` (commit 12909448), with its data handling,
metric, checkpoints and configuration cleaned up. The model, the objective and the hyperparameters are the
source's. `CHANGES.md` lists every change and the upstream line it replaces.

## Running

1. **Split the data, once.** The test manifest goes somewhere else: `--test-out` must be outside `--out`.
   ```
   python -I splits.py --data-300w $DATA_300W --data-300vw $DATA_300VW --vw-readme $DATA_300VW/ReadMe.txt --out manifests --test-out <elsewhere>/test.json
   ```
2. **Train.** Hydra reads `conf/`, and paths come from the environment.
   ```
   DATA_300W=... DATA_300VW=... AOS_CH14_MANIFESTS=manifests python -I train.py train.precision=fp16
   ```
3. **Score a checkpoint** on a manifest:
   ```
   python -I evaluate.py --checkpoint runs/.../checkpoints/step_00002500.pt --manifest M.json --out scores.json
   ```
4. **Resume** exactly with `train.resume=<checkpoint>`.

Every command is a script in this directory: `train.py`, `predict.py`, `evaluate.py`, `splits.py`, `frames.py`
(pre-extracted 300-VW frames) and `cache.py` (the feature cache). Each puts its own directory on the import
path, so `python -I <copy of this directory>/<script>.py` works from any directory and any copy. `-I` keeps
the current directory and `PYTHONPATH` off the path, so running a `flowkpt` module with `-m` finds no `flowkpt`.

## Conventions every run shares

- **Splits are by identity.** 300-VW is split by whole video; the official categories 1–3 are the test.
  300-W train and validation come from AFW, HELEN (all of it; see CHANGES.md) and LFPW train. Common
  (LFPW test), challenging (IBUG) and private (indoor/outdoor) are the test.
- **Crops** come from the ground-truth landmarks: their box, a margin on each side, squared and resized
  to 224.
  - Training draws the margins at random per (seed, epoch, sample), each from 0.1 to 0.3.
  - Validation and test use a fixed 0.2.
- **The metric** is NME by the outer eye corners (points 37 and 46), in the original image's pixels,
  per set, with the failure rate above 0.08 and AUC. `evaluate.py` scores the whole validation split.
  Train-time validation is a monitor: a fixed 1,000-item subset of it every 500 steps
  (`train.monitor_items`, `train.eval_interval_steps`).
- **Precision** is `train.precision` and `eval.precision`: fp16 by default, with a GradScaler for
  training. fp32 and bf16 are options. On the campaign GPU bf16 is emulated and about 4x slower.
- **Frames.** `data.frames` is on: 300-VW frames are read as pre-extracted jpg from `paths.frames`
  (`AOS_CH14_FRAMES`), not decoded from the video per sample.
- **Feature cache.** `data.feature_cache` is off: it holds cached DINOv2 features
  (`python -I cache.py`), and it fixes the training crops.
- **Logs.** `<run>/metrics.jsonl` records each step's loss and each validation's scores.
  `<run>/checkpoints/` holds full checkpoints.
