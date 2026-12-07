import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regime_portfolio.regimes import apply_hysteresis, next_regime


def test_crisis_overrides_momentum():
    # Crisis always wins, regardless of momentum sign or prior regime.
    assert next_regime("Bull", "Crisis", mom_21=0.5) == "Crisis"
    assert next_regime("Bear", "Crisis", mom_21=-0.5) == "Crisis"
    assert next_regime(None, "Crisis", mom_21=0.0) == "Crisis"


def test_hysteresis_prevents_whipsaw_near_zero():
    # Starting Bull, a small negative momentum blip within the band should
    # NOT flip the regime to Bear.
    assert next_regime("Bull", "CalmMomentum", mom_21=0.005, band=0.01) == "Bull"
    assert next_regime("Bull", "CalmMomentum", mom_21=-0.005, band=0.01) == "Bull"


def test_regime_flips_once_band_is_cleared():
    assert next_regime("Bull", "CalmMomentum", mom_21=-0.02, band=0.01) == "Bear"
    assert next_regime("Bear", "CalmMomentum", mom_21=0.02, band=0.01) == "Bull"


def test_first_observation_has_no_prior_regime():
    # prev_regime=None (first step of the backtest) must still classify cleanly.
    assert next_regime(None, "CalmMomentum", mom_21=0.02) == "Bull"
    assert next_regime(None, "CalmMomentum", mom_21=-0.02) == "Bear"


def test_apply_hysteresis_sequence():
    base = ["CalmMomentum", "CalmMomentum", "CalmMomentum", "Crisis", "CalmMomentum"]
    mom = [0.02, 0.005, -0.005, 0.0, -0.02]
    out = apply_hysteresis(base, mom, band=0.01)
    assert out == ["Bull", "Bull", "Bull", "Crisis", "Bear"]
