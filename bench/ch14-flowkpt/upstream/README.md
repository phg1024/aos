# Generative Facial Keypoints

Research prototype for image-conditioned facial landmarks using frozen DINO image features and either a diffusion transformer decoder or a DiT-style flow-matching model.

## Setup

Use a Python environment with a compatible PyTorch/CUDA installation. The recovered training loop uses CUDA BF16 autocast; CPU training has not been validated.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export DATA_300W=/path/to/300W
export DATA_300VW=/path/to/300VW
python src/train.py
```

Download datasets separately under their applicable terms. 300-W expects images with matching `.pts` annotations. 300-VW expects sequence directories containing `vid.avi` and `annot/*.pts`. Missing datasets are skipped, but at least one populated dataset is required. DINOv2-base weights are downloaded by Transformers on first use.

Flow matching is the default: six DiT-style blocks, width 384, six attention heads, and 25 Euler sampling steps. Select the four-layer, width-256 diffusion decoder with:

```bash
python src/train.py model=diffusion
```

Hydra configuration lives in `conf/`; logs and checkpoints go into `runs/`.

## Preprocessing

This publication defaults to landmark-based face crops with randomized margins, square padding, and 224 × 224 resizing. Crop bounds use ground-truth annotations; a deployed system would require a face detector or other bounds. The older January demonstration used fixed 20% margins instead. Set `scale_only=True` in the dataset preprocessing call to use the full image instead.

## Publication changes

Source was gathered from the retained working tree, not reconstructed as an immutable January training snapshot. Private dataset paths were replaced with environment variables, the missing diffusion forward return was restored, cropping was made the default, and the image encoder defaults to DINOv2-base (the encoder used in the published inference demonstration). Requirements are unpinned because the original complete environment manifest was not recovered.

No datasets, private configuration, unrelated household code, logs, or trained checkpoints are distributed here. Checkpoints from the post are not available in this repository.

## Evaluation limits

The sample-level random split can mix adjacent video frames across training and validation. `eval/mse` is summed coordinate squared error per image, not standard normalized landmark error. DDIM currently uses a deterministic update regardless of `eta` and ends at timestep index zero. These are research limitations, not established benchmark results. Use sequence/subject splits and a defined metric before making comparisons.

The frozen encoder assumes patch tokens follow one class token and form a square grid. Default DINOv2-base matches that layout; other encoders require contract checks. The original training configuration and encoder provenance of each recovered checkpoint are not fully established.

## References

- [Project article](https://phg1024.github.io/blog/ai/facial-keypoint-diffusion/)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- [300-W](https://ibug.doc.ic.ac.uk/resources/300-W/) and [300-VW](https://ibug.doc.ic.ac.uk/resources/300-VW/)
