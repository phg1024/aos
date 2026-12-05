"""Command line training: python -I train.py [Hydra overrides], e.g. train.precision=fp16 model=diffusion.

Hydra builds the config from conf/ and writes into its run directory (runs/<date>/<time>), which is the
run_dir for metrics.jsonl and checkpoints/ unless run_dir is set.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's directory off sys.path

import hydra  # noqa: E402
from hydra.core.hydra_config import HydraConfig  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from flowkpt import train as trainer  # noqa: E402
from flowkpt.config import Config  # noqa: E402


@hydra.main(config_path="conf", config_name="config", version_base="1.2")
def main(cfg) -> None:
    d = OmegaConf.to_container(cfg, resolve=True)
    d["run_dir"] = d.get("run_dir") or HydraConfig.get().runtime.output_dir
    print(trainer.run(Config.from_dict(d)))


if __name__ == "__main__":
    main()
