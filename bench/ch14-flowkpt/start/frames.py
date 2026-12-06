"""Extracts the annotated 300-VW frames once: flowkpt.frames's command line.

    python -I frames.py --manifest M.json [--manifest M2.json ...] --data-300vw DIR --out DIR

Run as a script from this directory's copy, wherever it is: under -I neither the current directory nor
PYTHONPATH is on the import path, so running flowkpt as a module finds no flowkpt. This script puts its own
directory on the path, as train.py and predict.py do. flowkpt/frames.py says what the arguments mean.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's directory off sys.path

from flowkpt import frames  # noqa: E402

if __name__ == "__main__":
    sys.exit(frames.main())
