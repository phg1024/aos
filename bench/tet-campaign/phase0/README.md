# Chapter 13, Phase 0: the gsplat baseline

Scripts for the plan's Phase 0 (`ch13-tet-campaign-plan.md`, draft 3): the two
envs, the dataset, and gsplat fits of lego, ficus, ship and drums at 400 × 400
on the 2080 Ti. The steps that download need the user's approval first: the
dataset, each env, and the LPIPS weights.

## Environment

| Variable | Used by | Meaning |
| --- | --- | --- |
| `AOS_CH13_SCRATCH` | all | absolute scratch directory on the node |
| `AOS_CH13_HOST` | `sync.sh` | the node's ssh name |
| `CONDA` | `build_env.sh` | a conda or mamba executable on the node |
| `AOS_DATASTORE` | `fetch_dataset.sh` | the DataStore directory |
| `AOS_GPU_NAME` | `job.sh`, `submit.sh` | part of the card's name, spaces as underscores: `RTX_2080_Ti` |
| `AOS_EXPECT_DRIVER` | `job.sh`, `submit.sh` | the recorded driver version: `595.99.02` |
| `AOS_RAY`, `AOS_RAY_ADDRESS` | `submit.sh` | the ray command and the cluster address |
| `AOS_RAY_RESOURCES` | `submit.sh` | `{"<host resource>":0.001,"vram_mib":8500}` |
| `AOS_P0_FIT_SECONDS` | `job.sh` | the limit for each fit, default 3600 |

## Order

1. `sync.sh` copies `phase0`, `node` and `reference` to `<scratch>/code`.
2. On the node, with no GPU: `env/build_env.sh tet`, `env/build_env.sh gsplat`,
   then `env/build_env.sh lpips-weights`. Each writes its locks to
   `<scratch>/envs/locks/<env>/`. Building gsplat compiles its CUDA code with
   8 jobs; a later rebuild can use `--from-lock`.
3. `data/fetch_dataset.sh <Drive file id>` puts the zip and its sha256 record in
   the DataStore. Then `python3 -I data/unpack.py <DataStore>/nerf_synthetic.zip
   <scratch>/data` unpacks the four scenes and writes their tree hashes.
4. `submit.sh tc1 toolchain`: both envs on the card, written to
   `<scratch>/phase0/runs/tc1/toolchain-{tet,gsplat}.json`.
5. `submit.sh p0 baseline`: lego with seeds 0, 1 and 2, then ficus, ship and
   drums with seed 0, each scored at 7k and 30k steps. Results go to
   `<scratch>/phase0/runs/p0/`; the table is in `summary.md`.

The Ray submission id is `ch13-p0-<mode>-<name>`. A used run name is refused.
Before each fit, `job.sh` runs the node check (`node/health.sh`) and waits
until the fit's limit fits between the quiet windows (`node/windows.py`).

## Tests

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_*.py'
    bash bench/tet-campaign/tests/test_phase0_scripts.sh
