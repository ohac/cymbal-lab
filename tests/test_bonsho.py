"""Unit tests for the Bonshō (除夜の鐘) physical modal synthesis module."""

from dataclasses import replace

import numpy as np

from cymbal_lab.bonsho import (
    BonshoStrike,
    bonsho_presets,
    build_bonsho_modes,
    render_bonsho,
)


def test_bonsho_presets_produce_finite_deep_fundamentals():
    presets = bonsho_presets()
    assert set(presets.keys()) == {
        "large_temple",
        "deep_giant",
        "medium_clear",
        "chomeiji_calibrated",
        "joya_large_calibrated",
        "syouhouji_calibrated",
        "joya_syouhouji_deep",
    }
    f0s = {}
    for pid, spec in presets.items():
        bank = build_bonsho_modes(spec)
        min_modes = 16 if spec.calibrated_partials is not None else 40
        assert bank.freqs_hz.size >= min_modes
        assert np.all(np.isfinite(bank.freqs_hz))
        assert np.all(bank.sigmas > 0.0)
        f0s[pid] = bank.fundamental_hz
    # Physical scaling: giant bell < large bell < medium bell < Chomei-ji bell
    assert f0s["deep_giant"] < f0s["large_temple"] < f0s["medium_clear"] < f0s["chomeiji_calibrated"]
    assert f0s["joya_large_calibrated"] < f0s["medium_clear"]


def test_unari_doublet_splitting_and_determinism():
    spec = bonsho_presets()["large_temple"]
    strikes = [BonshoStrike(0.05, 0.85)]
    a1, parts1, bank1 = render_bonsho(spec, strikes, 2.5, sample_rate=48_000)
    a2, _, _ = render_bonsho(spec, strikes, 2.5, sample_rate=48_000)
    assert np.array_equal(a1, a2)
    assert np.all(np.isfinite(a1))
    assert float(np.max(np.abs(parts1["bell_dry"]))) > 0.1
    assert float(np.max(np.abs(parts1["shumoku"]))) > 0.05

    spec_no_unari = replace(spec, unari_enabled=False)
    bank_no = build_bonsho_modes(spec_no_unari)
    # Without unari, (2,0) doublet pair has identical frequency
    idx = np.where((bank_no.m_orders == 2) & (bank_no.n_orders == 0))[0]
    assert len(idx) == 2
    assert abs(bank_no.freqs_hz[idx[0]] - bank_no.freqs_hz[idx[1]]) < 1e-12
    # With unari, (2,0) doublet splits by base_beat_hz
    idx_u = np.where((bank1.m_orders == 2) & (bank1.n_orders == 0))[0]
    assert abs(bank1.freqs_hz[idx_u[1]] - bank1.freqs_hz[idx_u[0]] - spec.base_beat_hz) < 1e-6


def test_zero_strikes_is_exact_silence():
    spec = bonsho_presets()["medium_clear"]
    a, _, _ = render_bonsho(spec, [], 0.5, sample_rate=48_000)
    assert np.all(a == 0.0)
