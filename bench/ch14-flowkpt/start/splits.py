"""Splits the data by identity into manifests: flowkpt.splits's command line.

    python -I splits.py --data-300w DIR --data-300vw DIR --vw-readme README --out DIR --test-out FILE

Run as a script from this directory's copy, wherever it is: under -I neither the current directory nor
PYTHONPATH is on the import path, so running flowkpt as a module finds no flowkpt. This script puts its own
directory on the path, as train.py and predict.py do. flowkpt/splits.py says what the arguments mean.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script's directory off sys.path

from flowkpt import splits  # noqa: E402

if __name__ == "__main__":
    sys.exit(splits.main())
