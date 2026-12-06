"""Caches DINOv2 features for a manifest: flowkpt.cache's command line.

    python -I cache.py --manifest M.json --out DIR [--train --variants K] [--device cuda] [--precision fp32]

Run as a script from this directory's copy, wherever it is: under -I neither the current directory nor
PYTHONPATH is on the import path, so running flowkpt as a module finds no flowkpt. This script puts its own
directory on the path, as train.py and predict.py do. flowkpt/cache.py says what the arguments mean.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's directory off sys.path

from flowkpt import cache  # noqa: E402

if __name__ == "__main__":
    sys.exit(cache.main())
