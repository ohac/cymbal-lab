"""Unit tests for metallic bells & percussion (Boxing Bell, Cowbell, Agogô, Triangle, Singing Bowl)."""

import numpy as np

from cymbal_lab.metallic_bells import metallic_bell_presets, render_metallic_bell


def test_metallic_bell_presets_and_determinism():
    presets = metallic_bell_presets()
    assert set(presets.keys()) == {
        "boxing_bell",
        "cowbell",
        "agogo_low",
        "agogo_high",
        "triangle",
        "singing_bowl",
    }
    for pid, spec in presets.items():
        a1, parts = render_metallic_bell(spec, [(0.02, 0.9)], 1.0, sample_rate=48_000)
        a2, _ = render_metallic_bell(spec, [(0.02, 0.9)], 1.0, sample_rate=48_000)
        assert np.array_equal(a1, a2), pid
        assert np.all(np.isfinite(a1)), pid
        assert float(np.max(np.abs(parts["bell"]))) > 0.1, pid


def test_boxing_bell_zero_events_silence_and_overlap():
    spec = metallic_bell_presets()["boxing_bell"]
    z, _ = render_metallic_bell(spec, [], 0.3, sample_rate=48_000)
    assert np.all(z == 0.0)
    # Rapid 3-strike round-start should ring continuously without NaN/clip
    a, _ = render_metallic_bell(spec, [(0.02, 0.92), (0.28, 0.90), (0.54, 0.95)], 2.0, sample_rate=48_000)
    assert np.all(np.isfinite(a))
    assert float(np.max(np.abs(a))) <= 0.9601
