"""HMM-based regime detection with a hysteresis overlay.

Design note (why 2 states, not 3)
----------------------------------
A 3-state Gaussian HMM was tried first, intending to learn Bull/Bear/Crisis
directly. It failed to separate Bull from Bear: two of the three states had
near-identical mom_21 / vol_21 / VIX profiles, and the fitted transition
matrix flipped between them almost every day — not a stable regime, just
noise. The model here instead fits a 2-state HMM for Crisis vs. Calm (which
*does* separate cleanly, since crisis periods have a distinct
volatility/VIX signature), and derives Bull/Bear deterministically from the
sign of 21-day momentum within the Calm state. This is a simpler model than
originally intended, kept because it's the one that actually works — the
honest result of a negative finding, not the original plan.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from .config import HYSTERESIS_BAND, RANDOM_SEED


def fit_hmm(X: np.ndarray) -> GaussianHMM:
    """Fit a 2-state Gaussian HMM (Crisis vs. Calm) on standardized features."""
    model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=200, random_state=RANDOM_SEED)
    model.fit(X)
    return model


def label_states(model: GaussianHMM, X: np.ndarray, feat_frame: pd.DataFrame):
    """Map the HMM's raw state indices to {'Crisis', 'CalmMomentum'} by volatility."""
    states = model.predict(X)
    prof = feat_frame.assign(state=states).groupby("state").mean()
    crisis = prof["vol_21"].idxmax()
    calm = [s for s in prof.index if s != crisis][0]
    mapping = {crisis: "Crisis", calm: "CalmMomentum"}
    return states, mapping, prof


def next_regime(prev_regime, base_regime, mom_21, band: float = HYSTERESIS_BAND):
    """Apply hysteresis: once in Bull/Bear, require momentum to cross the
    opposite sign by more than `band` before switching, to avoid whipsawing
    on small, noisy crossings of zero.
    """
    if base_regime == "Crisis":
        return "Crisis"
    if prev_regime in ("Bull", "Bear") and abs(mom_21) < band:
        return prev_regime
    return "Bull" if mom_21 > 0 else "Bear"


def apply_hysteresis(base_regimes, mom_series, band: float = HYSTERESIS_BAND):
    out, prev = [], None
    for b, m in zip(base_regimes, mom_series):
        prev = next_regime(prev, b, m, band)
        out.append(prev)
    return out
