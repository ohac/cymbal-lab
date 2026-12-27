"""Unit tests for specialty cymbals (Splash, China, Gong, Accent Bell)."""

import numpy as np

from cymbal_lab.specialty_cymbals import (
    SpecialtyStrike,
    build_specialty_modes,
    render_specialty,
    specialty_presets,
)


def test_specialty_presets_finite_and_distinct():
    presets = specialty_presets()
    assert set(presets.keys()) == {
        "splash_8_thin",
        "splash_10_dark",
        "china_18_trash",
        "china_14_mini",
        "gong_24_dark",
        "accent_6_bell",
    }
    for pid, spec in presets.items():
        bank = build_specialty_modes(spec)
        assert bank.freqs_hz.size >= 16, pid
        assert np.all(np.isfinite(bank.freqs_hz))
        assert np.all(bank.sigmas > 0.0)


def test_specialty_render_determinism_and_silence():
    spec = specialty_presets()["china_18_trash"]
    a1, parts1, _ = render_specialty(spec, [SpecialtyStrike(0.02, 0.9)], 1.0, sample_rate=48_000)
    a2, _, _ = render_specialty(spec, [SpecialtyStrike(0.02, 0.9)], 1.0, sample_rate=48_000)
    assert np.array_equal(a1, a2)
    assert np.all(np.isfinite(a1))
    assert float(np.max(np.abs(parts1["modal"]))) > 0.1
    assert float(np.max(np.abs(parts1["trash_noise"]))) > 0.05

    zero, _, _ = render_specialty(spec, [], 0.2, sample_rate=48_000)
    assert np.all(zero == 0.0)


def test_china_band_focus_and_gong_darkness():
    # China emphasizes 800-2000 Hz over 250-800 Hz
    ch_spec = specialty_presets()["china_18_trash"]
    ch, _, _ = render_specialty(ch_spec, [SpecialtyStrike(0.01, 0.9)], 1.0, sample_rate=48_000, enable_trash_noise=False)
    sp = np.abs(np.fft.rfft(ch * np.hanning(len(ch)))) ** 2
    fr = np.fft.rfftfreq(len(ch), 1.0 / 48_000)
    e_low = float(np.sum(sp[(fr >= 250) & (fr < 800)]))
    e_mid = float(np.sum(sp[(fr >= 800) & (fr < 2500)]))
    assert e_mid > 3.0 * e_low

    # Gong concentrates energy below 800 Hz
    gn_spec = specialty_presets()["gong_24_dark"]
    gn, _, _ = render_specialty(gn_spec, [SpecialtyStrike(0.01, 0.9)], 2.0, sample_rate=48_000, enable_trash_noise=False)
    spg = np.abs(np.fft.rfft(gn * np.hanning(len(gn)))) ** 2
    frg = np.fft.rfftfreq(len(gn), 1.0 / 48_000)
    e_sub = float(np.sum(spg[(frg >= 40) & (frg < 800)]))
    e_hi = float(np.sum(spg[frg >= 1000]))
    assert e_sub > 50.0 * e_hi
