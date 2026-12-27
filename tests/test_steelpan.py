"""Unit tests for Steelpan (スティールパン) physical modal synthesis."""

import numpy as np

from cymbal_lab.steelpan import (
    render_steelpan_note,
    render_steelpan_sequence,
    steelpan_presets,
)


def test_steelpan_determinism_and_harmonic_tuning():
    spec = steelpan_presets()["tenor_lead"]
    a1 = render_steelpan_note(spec, 72, 0.85, 1.5, sample_rate=48_000)
    a2 = render_steelpan_note(spec, 72, 0.85, 1.5, sample_rate=48_000)
    assert np.array_equal(a1, a2)
    assert np.all(np.isfinite(a1))
    # Verify strong harmonic energy at f0 (C5 ~ 523.25 Hz) and 2*f0 (~1046.5 Hz)
    sp = np.abs(np.fft.rfft(a1 * np.hanning(len(a1))))
    fr = np.fft.rfftfreq(len(a1), 1.0 / 48_000)
    p1 = float(np.max(sp[(fr >= 500) & (fr <= 550)]))
    p2 = float(np.max(sp[(fr >= 1020) & (fr <= 1080)]))
    assert p1 > 0.1 * float(np.max(sp))
    assert p2 > 0.15 * p1


def test_steelpan_empty_sequence_is_silence():
    spec = steelpan_presets()["double_second"]
    z = render_steelpan_sequence(spec, [], 0.3, sample_rate=48_000)
    assert np.all(z == 0.0)
