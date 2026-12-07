import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regime_portfolio.splits import expanding_splits


def test_splits_are_non_overlapping_and_expanding():
    splits = expanding_splits(n=1000, n_splits=6, min_train=504, test=63)
    assert len(splits) > 0
    prev_test_end = None
    prev_train_len = 0
    for train_idx, test_idx in splits:
        # Training set only grows (expanding window).
        assert len(train_idx) >= prev_train_len
        prev_train_len = len(train_idx)
        # No index appears in both train and test.
        assert set(train_idx).isdisjoint(set(test_idx))
        # Test windows are contiguous and non-overlapping across folds.
        if prev_test_end is not None:
            assert test_idx[0] == prev_test_end
        prev_test_end = test_idx[-1] + 1
        # Every training index precedes every test index (no lookahead).
        assert train_idx.max() < test_idx.min()


def test_splits_respect_data_length_cap():
    # With only 600 points and min_train=504, test=63, exactly one fold fits.
    splits = expanding_splits(n=600, n_splits=10, min_train=504, test=63)
    assert len(splits) == 1


def test_splits_respect_requested_cap():
    # Plenty of data, but n_splits should still cap the count.
    splits = expanding_splits(n=5000, n_splits=3, min_train=504, test=63)
    assert len(splits) == 3
