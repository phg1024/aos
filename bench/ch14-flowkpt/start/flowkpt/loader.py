"""DataLoaders whose workers send numpy arrays, never tensors: what AOS's sandbox requires.

A torch DataLoader with workers normally collates each batch into tensors in the worker and hands them to the
main process through shared memory. Under either torch sharing strategy that handover needs a stream Unix
socket: Python's resource sharer passes the segment's file descriptor over one (file_descriptor, Linux's
default), and torch_shm_manager is reached over one (file_system, macOS's only strategy). AOS's sandbox on
Linux allows no stream Unix socket, since one could reach the user's service manager, so a worker that sends a
tensor fails there.

Here the workers stack each batch into numpy arrays (numpy_collate), which cross to the main process as
pickled bytes over the worker queue's pipe; images travel as uint8 (KeypointData's crops), a quarter of the
float bytes. The main process scales the images to float (data.image_to_float) and turns the batch into
tensors (torch.utils.data.default_convert, which shares nothing). The queue's locks still need POSIX
semaphores, which the sandbox's allow_shm grants. The values are those the float items gave through
default_collate: the same stacking, dtypes and nesting. Use dataloader() wherever a DataLoader is built; a
collate that returns tensors makes the workers fail.
"""

from __future__ import annotations

import collections.abc
import numbers

import numpy as np
import torch

from . import data


def numpy_collate(batch: list):
    """default_collate's stacking, into numpy: tensors and arrays are stacked, numbers become an array, mappings
    and sequences are collated field by field, anything else (strings) is kept as a list."""
    first = batch[0]
    if isinstance(first, torch.Tensor):
        return np.stack([b.numpy() for b in batch])
    if isinstance(first, np.ndarray):
        return np.stack(batch)
    if isinstance(first, (bool, numbers.Number, np.generic)) and not isinstance(first, str):
        return np.asarray(batch)
    if isinstance(first, collections.abc.Mapping):
        return {k: numpy_collate([b[k] for b in batch]) for k in first}
    if isinstance(first, tuple) and hasattr(first, "_fields"):
        return type(first)(*(numpy_collate(list(s)) for s in zip(*batch)))
    if isinstance(first, (tuple, list)):
        return [numpy_collate(list(s)) for s in zip(*batch)]
    return list(batch)


class Batches:
    """A DataLoader with numpy_collate in its workers, yielding batches converted to tensors in this process:
    a uint8 "image" becomes float32 in [0, 1] first."""

    def __init__(self, loader: torch.utils.data.DataLoader):
        self.loader = loader

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            image = batch.get("image") if isinstance(batch, dict) else None
            if isinstance(image, np.ndarray) and image.dtype == np.uint8:
                batch["image"] = data.image_to_float(image)
            yield torch.utils.data.default_convert(batch)


def dataloader(dataset, **kwargs) -> Batches:
    """torch.utils.data.DataLoader(dataset, **kwargs) with numpy_collate; collate_fn may not be given."""
    if "collate_fn" in kwargs:
        raise ValueError("the workers must collate to numpy (flowkpt.loader): no collate_fn")
    return Batches(torch.utils.data.DataLoader(dataset, collate_fn=numpy_collate, **kwargs))
