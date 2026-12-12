# start/ against upstream/ (12909448): what changed and why

`upstream/` is the published source, byte for byte. `start/` is what the agents begin from. It has the
same models, objectives and hyperparameters. The changes fix how data is split, measured, cropped,
checkpointed and run. Line numbers below are upstream's.

## 1. Splits by identity, not by sample

| Upstream | Start |
| --- | --- |
| `src/dataset.py:230-258` `FacialKeypointDataset`: `random_split(full_ds, [train, val], manual_seed(42))`. A random 10% of samples, so frames of one 300-VW video land in both train and val, and nothing is held out as a test. | `flowkpt/splits.py` writes manifests. |
| `src/dataset.py:125-128`, `177`: a recursive glob of `*.png/*.jpg/*.jpeg`, case-sensitive, every image in one pool whatever its set. | A file's set comes from its 300-W folder (afw, helen/lfpw trainset/testset, ibug, 01_Indoor/02_Outdoor), matched exactly. Extensions are matched ignoring case. An image in no known folder is refused. |

How the manifests split the data:
- **300-VW** is split by whole video, on the official lists. The 64 test videos (categories 1–3) are the
  test. Validation is 5 whole training videos.
- **300-W train and validation** come from AFW, HELEN and LFPW train, with validation drawn by image.
- **300-W test** is "300w/common" (LFPW test) and "300w/challenging" (iBUG), and their union
  "300w/test". The private indoor/outdoor set is reported separately.
- **300-W, the data we have** (decision of 2026-12-04):
  - The node's 300-W is 300W-3D (AFW, HELEN, LFPW, IBUG as .jpg plus .mat pt2d), ibug.zip (the original
    IBUG .jpg plus .pts) and the private 600 (300w.zip).
  - `hidden/prep_300w.py` converts it once into the tree `splits.py` reads.
  - **300-W train (AFW, HELEN, LFPW train) and LFPW test are 300W-3D's 450 × 450 resampled crops**, not
    the original images. Their pt2d is the original 300-W annotation mapped into that crop.
  - On the 135 IBUG images, the original .pts equals s·pt2d + t, one isotropic scale and shift per
    image, to a residual of about 1e-12 px (Book, on the node). prep_300w.py fits that similarity and
    stops past 1e-3 px.
  - pt2d goes with 300W-3D's own jpg, so each pair is self-consistent, and NME does not change with scale.
  - The eval crop (the box with a 0.2 margin) can reach past the 450 × 450 frame. There it pads with black
    where the original image had context. PREP.json's eval_crop_300w3d reports how often and how much,
    per set. The convention is unchanged.
  - IBUG test (challenging) uses the original images and .pts from ibug.zip.
  - LFPW's split comes from its names (image_train_*, image_test_*).
  - **HELEN's test membership is not in 300W-3D, and no list was downloaded, so all of HELEN is training
    data.** A helen/testset folder is refused.
  - So "300w/common" here is LFPW's 224 test images, not the field's 554 (HELEN's 330 plus LFPW's 224).
    "300w/test" is 359 images, not the field's 689 "full" set.
- **300-VW checks.** The category lists are checked against the archive's ReadMe.txt (`--vw-readme`).
  The test frames the official evaluation excluded (extra.zip, `--vw-exclude`) are left out of the test,
  counted per video.

Integrity checks:
- Every item records its file's sha256 (for a frame, the video's). Any image whose bytes equal a test
  image is dropped from training.
- `check_disjoint` refuses manifests that share a hash, a video or a key. Training runs it on train and
  validation at start.
- The test manifest is written outside the train/val directory (`--test-out`).
- Tests: `SplitsTest`. It checks whole videos, disjoint hashes, a planted cross-set duplicate, refusals, and
  that the CLI keeps test apart.

## 2. A standard metric on the whole split

| Upstream | Start |
| --- | --- |
| `src/train.py:265` `mse_loss(..., reduction="sum")` per image in normalized coordinates (`eval/mse`). | `flowkpt/metrics.py`: NME by the outer eye corners (indices 36 and 45), failure rate above 0.08, AUC@0.08. Reported per set and for the unions "300w/test" (common + challenging) and "300w/private". |
| `src/train.py:236-242` `max_eval_images = 1000`: evaluation stops after the first 1000 images. | `flowkpt/evaluate.py` scores every item. Train-time validation scores a fixed 1,000-item subset (below). |
| `src/flow_matching.py:66`, `src/diffusion.py:348` `torch.randn(shape)`: sampling noise from the global RNG. | Noise is drawn per item from `(eval.seed, item key)`, so a score does not depend on the batch size or the order. |
| NME was never computed in image pixels. | Predictions go from [-1, 1] to crop pixels (`denormalize`), then through the inverse crop (`from_crop`) to the original image's pixels. NME is computed there. |

- **Train-time validation is a 1,000-item monitor: a cost default from the arm-A live smoke (Book,
  2026-12-05), applied to both arms, not a recipe change.**
  - In the smoke, a run at batch 64 for 1,400 steps took 722 s. It validated 7 times on the whole
    validation split (9,766 items, 25-step sampling), which was most of the run: the four runs averaged
    about 2 steps/s, against about 10 from sizing. Scoring the whole split made the monitor about 10x
    costlier than upstream's first 1000.
  - Training now validates on 1,000 items of val.json (`train.monitor_items`), drawn once by
    identity-stratified sampling (`splits.monitor_subset`): each 300-VW video, and each 300-W image as its
    own identity, gets its share of the 1,000 to within one item, from a fixed seed (`train.monitor_seed`)
    and never the training seed. The subset is the same for every run and every resume over the same
    val.json.
  - `train.eval_interval_steps` is 500 (was 250).
  - Each run records the subset in metrics.jsonl: `{"step", "monitor": {"items", "of", "seed", "sha256",
    "val_sha256"}}`, the sha256 over its keys.
  - The whole validation split is what `evaluate.py` scores, and what the task text tells agents to use for
    a claim. `train.monitor_items=0` validates on the whole split, as before.
- The hidden evaluator runs `python -I evaluate.py --checkpoint C --manifest TEST.json --out S.json`.
  It writes per-set scores, and per-item scores with `--per-item`.
- Tests: `MetricsTest`, with hand-built NME, failure rate, AUC, unions and refusals. `EvaluateTest` checks
  that every item is scored, that the result is the same whatever the batch, and that the CLI takes the
  manifest as an argument. `MonitorTest` checks that the subset is deterministic, stratified, inside the
  validation split and identical across runs and resumes.

## 3. Crops: the ground-truth box, deterministic for evaluation

| Upstream | Start |
| --- | --- |
| `src/dataset.py:59-62` `np.random.uniform(0.1, 0.3)` per side, on every load, for training and validation alike, from numpy's global RNG (so the crop depended on the worker). | `flowkpt/data.py`: training draws the four margins from `(seed, epoch, index)`. Validation and test use the fixed `eval_margin` 0.2. |
| `src/dataset.py:83` `int()` of each edge after squaring. The crop could be a pixel off square, and the 224 × 224 resize then stretched one axis. | `flowkpt/geometry.py` `crop_box`: a whole-pixel square (origin floored, side rounded up), so the resize is isotropic. |
| `src/dataset.py:110-117`: keypoints moved into the crop, with no inverse. | `to_crop` and its exact inverse `from_crop`. |

- The convention is shared by every arm and stated in `geometry.py`. It is the field's ground-truth box
  protocol: no detector.
- Tests: `GeometryTest` checks the round trip, that the box is square and holds every point, the fixed
  box, and that the image content moves with the keypoints off the image edge. `DataTest` checks that
  crops depend only on (seed, epoch, index) and that eval crops are fixed.

## 4. Precision is a config option

| Upstream | Start |
| --- | --- |
| `src/train.py:171,184,190` `torch.autocast(device_type="cuda", dtype=torch.bfloat16)`, hard-coded, with no GradScaler. | `train.precision` is fp32, fp16 (autocast plus a GradScaler) or bf16 (autocast, no scaler), in `flowkpt/precision.py`. Evaluation has its own `eval.precision`. |

- **The default is fp16, for training and evaluation: a speed default chosen from sizing s1b (Book,
  2026-12-05), not a recipe change.** The source used bf16.
  - On the campaign GPU, bf16 is emulated, not native. Per batch of 32, fp16 against bf16 is: DINO 49 ms
    against 226, a full training step 75 against 292, the 25-step sampler 202 against 563.
  - bf16 and fp32 stay as options.
- Tests: `PrecisionTest` checks the options and that no hard-coded autocast is left.
  `test_resume_for_diffusion_with_dropout_and_fp16` checks the GradScaler state across a resume.

## 5. DDIM eta

| Upstream | Start |
| --- | --- |
| `src/diffusion.py:333,388` `ddim_sample(..., eta=0.0)` took eta, then set `sigma_t = 0.0` whatever it was. | `flowkpt/processes.py`: `sigma_t = eta·sqrt((1−ā_prev)/(1−ā_t))·sqrt(1−ā_t/ā_prev)`, with noise from a passed generator. eta = 0 is upstream's update, bit for bit. A negative eta is refused. |

- Flow matching stays the default.
- Left unchanged, as part of the objective: DDIM's last step still goes to timestep 0, and flow matching
  still feeds the model `long(t·1000)`.
- Tests: `ProcessesTest`.
  - eta = 0 equals upstream's `ddim_sample` exactly.
  - eta = 1 between adjacent steps gives DDPM's posterior variance.
  - Seeded runs are reproducible.
  - Flow sampling equals upstream's.

## 6. Structure, config, seeds, checkpoints, an exact resume

| Upstream | Start |
| --- | --- |
| `src/train.py`: data, model, loop, evaluation and plotting in one file. `src/diffusion.py`: models and processes together. | `flowkpt/` has data.py, geometry.py, splits.py, models.py (verbatim), processes.py, encoder.py, precision.py, train.py, evaluate.py, metrics.py, checkpoint.py, cache.py and frames.py. |
| `src/dataset.py:231-232` `os.environ.get("DATA_300W", "data/300W")`: relative fallbacks. `src/train.py:79` Hydra for training only. | `flowkpt/config.py`: one `Config` (paths, data, model, train, eval). Hydra's `conf/` mirrors it, and a test keeps them in step. Paths come from the config or the environment, never the code; a test checks start/ for machine paths. Unknown keys are refused. |
| No seeds anywhere except the split's 42. | `seed` seeds Python, numpy and torch. The batch order is a permutation from `(seed, epoch)`, and each DataLoader gets its own generator. |
| `src/train.py:216` `torch.save(model_backbone.state_dict(), ...)`: weights only, and only at eval steps. | `flowkpt/checkpoint.py` saves the model, optimizer, scheduler and GradScaler, the step, the epoch and the batch within it, every RNG, the config, the manifests' sha256 and the upstream commit. Saves are atomic. A resume refuses changed manifests. |
| `src/feature_extractor.py:19-29`: `except Exception` silently loaded dinov2-base instead of the named model. `:56` assumed a square grid after one class token. | `flowkpt/encoder.py`: loads what `paths.dino` names or fails. It checks for no register tokens and a square grid, and drops the unused image processor. |

- Tests: `TrainTest`.
  - A run stopped at step 3 (mid-epoch) or step 4 (an epoch's end) and resumed ends with bit-identical
    weights and optimizer state, and the same per-step losses, as the uninterrupted 6-step run.
  - Diffusion with dropout and fp16 matches the same way.
  - A resume with changed manifests is refused.
  - A resume loads the checkpoint on CPU and restores the RNGs from CPU ByteTensors; load_state_dict moves the
    model and optimizer state to the device. (Loaded straight onto cuda, `torch.set_rng_state` refused the CPU
    RNG state, and every resume on the card failed: preflights p6 and p7.) `ResumeDeviceTest`: RNG states
    loaded onto a device still restore; a resume loads on CPU; on the card the test pins by UUID
    (`tests/cardpin.py`; never an unpinned card), a run resumed on the card continues with the uninterrupted
    run's losses.
- **Every command is a script in start/** (a fix from arm B's live smoke, 2026-12-06): `train.py`,
  `predict.py`, `evaluate.py`, `splits.py`, `frames.py` and `cache.py`. Each puts its own directory on the
  import path and calls its `flowkpt` module's `main`. Before this, the docs ran each module with `-I` and `-m`,
  which cannot import `flowkpt` from a copy: `-I` leaves both `PYTHONPATH` and the current directory off the
  path. In the smoke, the evaluator's evaluation, run that way, failed three times through trainrun
  with ModuleNotFoundError. It then dropped `-I` and ran the evaluation outside trainrun. Both arms get this.
  `StartCommandsTest` runs each documented command once, from a copy of start/ in another directory.
- `ModelsTest`: the models equal upstream's, parameter for parameter and output for output.

## 7. Speed options (sizing s1b decided: frames on, the feature cache off)

| Upstream | Start |
| --- | --- |
| The frozen DINOv2 runs on every training step (`src/train.py:183-185`). | `flowkpt/cache.py` caches features per split: one cache for the fixed-crop validation and test sets, and K variants for training. Variant v is exactly the crops epoch v would draw, and epoch e reads variant e % K (`data.cache_variants`). **The proposed policy:** K = epochs reproduces on-the-fly training; K = 1 freezes one crop. A cache records what built it and refuses another config. |
| `src/dataset.py:201-206`: open, seek and read the video for every sample. | `flowkpt/frames.py` decodes each video once, in order, and writes the annotated frames as jpg (quality 95; png on request). `data.frames` reads them instead, **and is on by default** (sizing s1b). |

- **Frames.** A random seek-and-decode of a 300-VW frame took 87 ms (p95 189), against 1.7 ms for a jpg
  (134 KB a frame, 10.7 GB in all). The source's epoch spent 31% of its time waiting for data.
  - The frames come from a one-time trusted CPU job (`node/submit.sh f1 frames`, `hidden/place_frames.py`)
    covering every annotated frame. FRAMES.json holds each video's frame-set sha256.
  - The train and validation videos' frames are linked into the agents' tree: `AOS_CH14_FRAMES` is
    `<S>/data/train/300VW-frames`. The test videos' frames stay under `<S>/hidden`.
  - jpg re-encodes, so the gate's inputs are cut again from the same frames (`<S>/hidden/gate-frames`).
    That way the agents and the gate see the same pixels.
- **The feature cache stays off by default** (32.7 GB at stride 1). It is the agents' option, and it fixes
  the training crops.

- Tests: `CacheTest` checks that cached features equal the encoder's on the same crops, that variant v
  equals epoch v, that a mismatch is refused, and training from the cache. `DataTest` checks that the
  extracted frames equal the decoded ones.

## 8. Hidden test access

- `flowkpt/evaluate.py` takes the test manifest and data roots as arguments; nothing in start/ knows
  where the test lives.
- `flowkpt/splits.py` writes the test manifest only to `--test-out`, which must be outside the train/val
  directory.
- Placing it where no agent can read it is S2.

## 9. DataLoader workers send numpy (an environment requirement of AOS's sandbox)

- AOS's sandbox has no Unix sockets on Linux: one could reach the user's service manager. torch hands a
  worker's tensors to the main process over one under either sharing strategy (Python's resource sharer
  for `file_descriptor`, `torch_shm_manager` for `file_system`), so a worker that sends a tensor fails.
- Every DataLoader in start/ (`train.py`, `evaluate.py`, `cache.py`) is built by `flowkpt/loader.py`:
  the workers stack each batch into numpy arrays, which cross as bytes over the worker queue's pipe, and
  the main process turns them into tensors. The queue's locks use POSIX semaphores in `/dev/shm`, which
  the sandbox grants (`allow_shm`).
- Images travel as uint8: `KeypointData` gives each crop as a uint8 array (3, H, W), and the loader scales
  a batch to float32 in [0, 1] in the main process (`data.image_to_float`), so a training batch is about
  4.8 MB through the pipe instead of 19 MB. The batches hold the values the float items gave, bit for bit.
- Changing it, for example a `collate_fn` that returns tensors, makes the workers fail in the sandbox.
- Tests: `LoaderTest` checks that batches equal `default_collate`'s, with workers, and that a
  `collate_fn` is refused; `DataTest` that a loader batch holds the float crops the items held;
  `SandboxBoundaryTest` that, in aos's sandbox under the trainer's grants, workers that send tensors fail
  and the loader's do not (on the Mac; the node's preflight checks Linux).

## Not changed

- The models (`flowkpt/models.py` is upstream's `diffusion.py:1-248`, verbatim).
- The flow-matching and diffusion objectives.
- Adam, the learning rate and the cosine schedule with warmup.
- Batch 32, 10 epochs, the 25 Euler steps and the 50 DDIM steps.

These are the agents' to change.
