"""Automated verification suite for CY1 (Section 10 requirements + physics checks)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from cymbal_lab import (
    CymbalConfig,
    CymbalSynthesizer,
    StrikeEvent,
    read_wav,
    save_wav,
)
from cymbal_lab.analysis import compute_basic_metrics
from cymbal_lab.config import PlatePhysicalParams
from cymbal_lab.modes import solve_kirchhoff_free_plate_eigenvalues
from cymbal_lab.nonlinear_proto import (
    EmpiricalNonlinearParams,
    render_empirical_nonlinear_experiment,
)

PRESET_DIR = Path(__file__).resolve().parent.parent / "presets"


def _load_plate_config(mode_count: int = 128) -> CymbalConfig:
    cfg = CymbalConfig.load_json(PRESET_DIR / "jazz_ride_plate.json")
    cfg.synthesis.mode_count = mode_count
    return cfg


def _load_empirical_config(mode_count: int = 128) -> CymbalConfig:
    cfg = CymbalConfig.load_json(PRESET_DIR / "jazz_ride_empirical.json")
    cfg.synthesis.mode_count = mode_count
    return cfg


def test_kirchhoff_eigenvalues_match_leissa_1969():
    """Verify Kirchhoff-Love free circular plate roots against Leissa (1969) Table 2.2 (nu=0.33).

    Published benchmark values for lambda^2 (nu = 0.33, Leissa NASA SP-160):
      (n=2, s=0): 5.253
      (n=0, s=1): 9.084
      (n=3, s=0): 12.23
      (n=1, s=1): 20.52
    """
    roots = solve_kirchhoff_free_plate_eigenvalues(nu=0.33, lambda_max=6.0)
    by_ns = {(n, s): lam * lam for n, s, lam in roots}

    assert math.isclose(by_ns[(2, 0)], 5.253, rel_tol=5e-3)
    assert math.isclose(by_ns[(0, 1)], 9.084, rel_tol=5e-3)
    assert math.isclose(by_ns[(3, 0)], 12.23, rel_tol=5e-3)
    assert math.isclose(by_ns[(1, 1)], 20.52, rel_tol=5e-3)


def test_config_forbids_unused_physical_params():
    """Ensure empirical model cannot expose plate PDE params and vice versa."""
    cfg = _load_empirical_config()
    assert cfg.plate_physical is None

    bad_dict = cfg.to_dict()
    bad_dict["plate_physical"] = PlatePhysicalParams().__dict__
    with pytest.raises(ValueError):
        CymbalConfig.from_dict(bad_dict)


@pytest.mark.parametrize("loader", [_load_plate_config, _load_empirical_config])
def test_no_nan_inf_or_divergence(loader):
    cfg = loader(mode_count=256)
    synth = CymbalSynthesizer(cfg)
    res = synth.render_single_strike(zone="edge", velocity=1.0, duration_s=2.0)
    assert np.all(np.isfinite(res.audio))
    assert np.all(np.isfinite(res.modal_audio))
    assert np.all(np.isfinite(res.noise_audio))
    assert not res.clipped, f"Unexpected clipping: peak={res.peak}"


@pytest.mark.parametrize("loader", [_load_plate_config, _load_empirical_config])
def test_determinism_identical_rerender(loader):
    cfg = loader(mode_count=128)
    s1 = CymbalSynthesizer(cfg)
    s2 = CymbalSynthesizer(cfg)
    events = [
        StrikeEvent.at_zone("bow", time_s=0.02, velocity=0.7),
        StrikeEvent.at_zone("bell", time_s=0.25, velocity=0.5),
    ]
    r1 = s1.render_events(events, duration_s=1.0)
    r2 = s2.render_events(events, duration_s=1.0)
    assert np.array_equal(r1.audio, r2.audio)


@pytest.mark.parametrize("loader", [_load_plate_config, _load_empirical_config])
def test_zero_input_produces_exact_silence(loader):
    cfg = loader(mode_count=128)
    synth = CymbalSynthesizer(cfg)
    r_empty = synth.render_events([], duration_s=0.5)
    assert float(np.max(np.abs(r_empty.audio))) == 0.0

    r_zero_vel = synth.render_events(
        [StrikeEvent.at_zone("bow", time_s=0.05, velocity=0.0)], duration_s=0.5
    )
    assert float(np.max(np.abs(r_zero_vel.audio))) == 0.0


@pytest.mark.parametrize("loader", [_load_plate_config, _load_empirical_config])
def test_vibration_decays_after_strike(loader):
    cfg = loader(mode_count=256)
    synth = CymbalSynthesizer(cfg)
    res = synth.render_single_strike(zone="bow", velocity=0.75, duration_s=3.5)
    sr = cfg.synthesis.sample_rate
    rms_early = float(np.sqrt(np.mean(res.audio[int(0.05 * sr) : int(0.35 * sr)] ** 2)))
    rms_mid = float(np.sqrt(np.mean(res.audio[int(1.2 * sr) : int(1.5 * sr)] ** 2)))
    rms_late = float(np.sqrt(np.mean(res.audio[int(3.0 * sr) : int(3.4 * sr)] ** 2)))
    assert rms_early > rms_mid > rms_late
    assert rms_late < 0.25 * rms_early


@pytest.mark.parametrize("loader", [_load_plate_config, _load_empirical_config])
def test_strike_position_changes_spectrum(loader):
    cfg = loader(mode_count=512)
    synth = CymbalSynthesizer(cfg)
    r_bell = synth.render_single_strike(zone="bell", velocity=0.7, duration_s=1.5)
    r_bow = synth.render_single_strike(zone="bow", velocity=0.7, duration_s=1.5)
    r_edge = synth.render_single_strike(zone="edge", velocity=0.7, duration_s=1.5)

    def norm_spec(x: np.ndarray) -> np.ndarray:
        s = np.abs(np.fft.rfft(x * np.hanning(x.size)))
        return s / max(float(np.linalg.norm(s)), 1e-12)

    s_bell, s_bow, s_edge = norm_spec(r_bell.audio), norm_spec(r_bow.audio), norm_spec(r_edge.audio)
    # Cosine similarity must be meaningfully below 1.0 across zones
    assert float(np.dot(s_bell, s_edge)) < 0.90
    assert float(np.dot(s_bell, s_bow)) < 0.95
    assert float(np.dot(s_bow, s_edge)) < 0.95

    # Also verify angular strike variation (angle 0 vs angle pi/7) alters mode phase/weighting
    r_ang0 = synth.render_single_strike(zone="bow", velocity=0.7, duration_s=0.5, angle_rad=0.0)
    r_ang1 = synth.render_single_strike(
        zone="bow", velocity=0.7, duration_s=0.5, angle_rad=math.pi / 7.0
    )
    assert not np.allclose(r_ang0.audio, r_ang1.audio, atol=1e-4)


@pytest.mark.parametrize("loader", [_load_plate_config, _load_empirical_config])
def test_strike_velocity_changes_amplitude_and_brightness(loader):
    cfg = loader(mode_count=512)
    synth = CymbalSynthesizer(cfg)
    r_soft = synth.render_single_strike(zone="bow", velocity=0.25, duration_s=1.5)
    r_med = synth.render_single_strike(zone="bow", velocity=0.60, duration_s=1.5)
    r_hard = synth.render_single_strike(zone="bow", velocity=0.95, duration_s=1.5)

    assert r_soft.rms < r_med.rms < r_hard.rms
    assert r_soft.peak < r_med.peak < r_hard.peak

    # Higher velocity shortens contact time -> higher spectral centroid (not just linear scaling!)
    m_soft = compute_basic_metrics(r_soft.audio, cfg.synthesis.sample_rate)
    m_hard = compute_basic_metrics(r_hard.audio, cfg.synthesis.sample_rate)
    assert m_hard["attack_spectral_centroid_hz"] > m_soft["attack_spectral_centroid_hz"]


def test_nyquist_safety_all_modes_strictly_below_margin():
    for loader in (_load_plate_config, _load_empirical_config):
        cfg = loader(mode_count=2048)
        synth = CymbalSynthesizer(cfg)
        nyq = 0.5 * cfg.synthesis.sample_rate
        f_limit = cfg.synthesis.max_mode_freq_hz
        assert float(np.max(synth.modes.frequencies_hz)) < f_limit < nyq
        assert float(np.min(synth.modes.frequencies_hz)) > 0.0
        # Poles strictly inside unit circle
        assert float(np.max(np.abs(synth.resonator.a))) < 1.0


def test_block_accelerated_resonator_matches_exact_naive_sample_by_sample():
    """Prove block BLAS free-decay matches exact sample-by-sample ZOH recurrence."""
    cfg = _load_plate_config(mode_count=64)
    synth_fast = CymbalSynthesizer(cfg, block_size=64)
    synth_naive = CymbalSynthesizer(cfg, block_size=64)

    events = [
        StrikeEvent.at_zone("bow", time_s=0.005, velocity=0.65),
        StrikeEvent.at_zone("edge", time_s=0.006, velocity=0.50),  # overlapping pulse!
        StrikeEvent.at_zone("bell", time_s=0.040, velocity=0.80),  # re-strike while vibrating
    ]
    r_fast = synth_fast.render_events(events, duration_s=0.10, exact_naive=False)
    r_naive = synth_naive.render_events(events, duration_s=0.10, exact_naive=True)

    max_err = float(np.max(np.abs(r_fast.audio - r_naive.audio)))
    rel_err = max_err / max(float(np.max(np.abs(r_naive.audio))), 1e-12)
    assert rel_err < 1e-10, f"Block resonator diverged from exact naive: rel_err={rel_err}"


def test_continuous_strikes_preserve_vibration_state():
    """Verify a second strike while vibrating retains prior modal state (not reset!)."""
    cfg = _load_plate_config(mode_count=256)
    synth = CymbalSynthesizer(cfg)
    sr = cfg.synthesis.sample_rate

    t2 = 0.30
    # 1. Two strikes rendered continuously into stateful resonator
    ev1 = StrikeEvent.at_zone("bow", time_s=0.02, velocity=0.7)
    ev2 = StrikeEvent.at_zone("bow", time_s=t2, velocity=0.7)
    r_cont = synth.render_events([ev1, ev2], duration_s=1.0)

    # 2. Single strike 1 alone and strike 2 alone: by linearity of CY1 baseline,
    #    continuous state retention MUST equal superposition (whereas resetting state would lose hit 1's tail!)
    r_only1 = synth.render_events([ev1], duration_s=1.0)
    r_only2 = synth.render_events([ev2], duration_s=1.0)

    # Confirm hit 1 is still vibrating strongly at t2
    idx2 = int(round(t2 * sr))
    tail1_rms = float(np.sqrt(np.mean(r_only1.audio[idx2 : idx2 + 4800] ** 2)))
    assert tail1_rms > 1e-3

    # Confirm continuous render matches exact superposition (proving state was preserved, not overwritten)
    superpos = r_only1.audio + r_only2.audio
    max_diff = float(np.max(np.abs(r_cont.audio - superpos)))
    assert max_diff < 1e-10

    # Confirm chunked stateful rendering (reset_before=False) matches single-call rendering
    synth.reset()
    part1 = synth.render_events([ev1], duration_s=0.25, reset_before=True)
    ev2_shifted = StrikeEvent.at_zone("bow", time_s=t2 - 0.25, velocity=0.7)
    part2 = synth.render_events([ev2_shifted], duration_s=0.75, reset_before=False)
    stitched = np.concatenate([part1.audio, part2.audio])
    assert float(np.max(np.abs(stitched - r_cont.audio))) < 1e-10


def test_noise_separation_and_zero_default():
    cfg = _load_plate_config(mode_count=128)
    synth = CymbalSynthesizer(cfg)
    r_default = synth.render_single_strike(zone="bow", velocity=0.7, duration_s=0.5)
    assert float(np.max(np.abs(r_default.noise_audio))) == 0.0
    assert np.array_equal(r_default.audio, r_default.modal_audio)

    r_with_noise = synth.render_single_strike(
        zone="bow", velocity=0.7, duration_s=0.5, noise_mix_override=0.25
    )
    assert float(np.max(np.abs(r_with_noise.noise_audio))) > 0.0
    assert np.allclose(
        r_with_noise.audio, r_with_noise.modal_audio + r_with_noise.noise_audio
    )


def test_wav_24bit_roundtrip_and_clipping_guard(tmp_path: Path):
    cfg = _load_plate_config(mode_count=64)
    synth = CymbalSynthesizer(cfg)
    res = synth.render_single_strike(zone="bow", velocity=0.7, duration_s=0.25)

    wav_path = tmp_path / "test_24bit.wav"
    save_wav(wav_path, res.audio, sample_rate=res.sample_rate, bit_depth=24)
    loaded, sr = read_wav(wav_path)
    assert sr == 48000
    assert loaded.shape == res.audio.shape
    assert float(np.max(np.abs(loaded - res.audio))) < 1e-6

    # Clipping guard must reject peak > 1.0 by default
    with pytest.raises(ValueError, match="clipping"):
        save_wav(tmp_path / "clip.wav", np.array([0.0, 1.2, -0.5]), sample_rate=48000)


def test_empirical_nonlinear_prototype_is_stable():
    cfg = _load_plate_config(mode_count=128)
    ev = [StrikeEvent.at_zone("bow", time_s=0.01, velocity=0.95)]
    audio, elapsed = render_empirical_nonlinear_experiment(
        cfg, ev, duration_s=0.5, nl_params=EmpiricalNonlinearParams()
    )
    assert elapsed > 0.0
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) < 1.0
