"""The reference renderer, tetref, as a candidate: the round-1 start (campaign/startpkg.py writes this
package; do not edit it by hand in the repository)."""

from .vectorized import prepare, render

__all__ = ["prepare", "render"]
