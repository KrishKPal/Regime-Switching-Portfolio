"""Walk-forward (expanding-window) train/test split generation."""

from __future__ import annotations

import numpy as np

from .config import MAX_SPLITS, MIN_TRAIN, TEST_WINDOW


def expanding_splits(
    n: int,
    n_splits: int = MAX_SPLITS,
    min_train: int = MIN_TRAIN,
    test: int = TEST_WINDOW,
):
    """Generate expanding-window walk-forward splits.

    Each split's training set grows to include all prior data (expanding,
    not rolling), and test windows are contiguous and non-overlapping. The
    number of splits actually returned is capped by how much data is
    available — it will be less than `n_splits` whenever
    ``min_train + n_splits * test > n``.
    """
    splits, start = [], min_train
    while start + test <= n and len(splits) < n_splits:
        splits.append((np.arange(start), np.arange(start, start + test)))
        start += test
    return splits
