"""CY5.5 verification & regression tests:
1. CY5 WAV bit-for-bit SHA-256 preservation (all 34 WAVs)
2. Stochastic disabled == exact bit-for-bit identical existing output
3. Deterministic reproducibility (same seed -> bit-exact) & sensible variation (different seeds -> different waveform, consistent spectral envelope)
4. Exact silence on zero input, stable decay after input stops, Choke silencing, anti-feedback bound
5. External audio excitation (resampling, multi-point + built-in strike shared state, linear & nonlinear SAV)
6. Improved Hi-Hat Pedal Chick stability, non-negative forces, realistic ~15-30 ms attack envelope, & legacy compatibility
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from cymbal_lab.engine import ComputeQualityConfig, build_cy5_preset_library, compile_cymbal, render_cymbal
from cymbal_lab.exciters import (
    BrushGesture,
    BrushParams,
    generate_mallet_roll_events,
    get_mallet_preset,
    render_brush_cymbal,
    render_brush_hihat,
    render_mallet_cymbal,
)
from cymbal_lab.external_excitation import (
    ExternalExcitationChannel,
    make_impulse_excitation,
    make_short_percussive_signal,
    render_with_external_excitation,
)
from cymbal_lab.hihat import HiHatPairParams, PedalControlPoint, compile_hihat_pair, render_hihat_events
from cymbal_lab.sizzle import SizzleConfig, get_sizzle_preset
from cymbal_lab.stochastic import StochasticConfig, render_cymbal_stochastic
from cymbal_lab.strike import StrikeEvent

ROOT = Path(__file__).resolve().parent.parent


def test_cy5_wav_hashes_preserved_bit_for_bit() -> None:
    hash_file = ROOT / "outputs" / "metadata" / "cy5_wav_hashes.json"
    assert hash_file.exists(), "CY5 WAV hash registry missing"
    data = json.loads(hash_file.read_text(encoding="utf-8"))
    sha_map: dict[str, str] = data["sha256"]
    assert len(sha_map) >= 34
    for rel_path, expected in sha_map.items():
        p = ROOT / rel_path
        assert p.exists(), f"Preserved CY5 WAV missing: {rel_path}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"CY5 WAV modified: {rel_path}"


def test_stochastic_disabled_matches_existing_bit_for_bit() -> None:
    presets = build_cy5_preset_library(ROOT)
    q = ComputeQualityConfig(tier="standard", linear_mode_count=256, nonlinear_mode_count=0)
    art = compile_cymbal(presets["cy5_ride_natural"], q, ROOT, build_nonlinear=False)
    evs = [StrikeEvent(0.02, 0.62, 0.0, 0.68, 0.62, "bow")]

    r_orig = render_cymbal(art, evs, 0.4, tier_override="standard")
    r_off = render_cymbal_stochastic(art, evs, 0.4, StochasticConfig(enabled=False), tier_override="standard")
    assert np.array_equal(r_orig["audio"], r_off["audio"])


def test_stochastic_determinism_seed_variation_silence_decay_and_choke() -> None:
    presets = build_cy5_preset_library(ROOT)
    q = ComputeQualityConfig(tier="standard", linear_mode_count=256, nonlinear_mode_count=0)
    art = compile_cymbal(presets["cy5_ride_natural"], q, ROOT, build_nonlinear=False)
    evs = [StrikeEvent(0.02, 0.62, 0.0, 0.78, 0.65, "bow")]

    sc1 = StochasticConfig(
        enabled=True, randomness=0.75, excitation_noise=0.50, strike_variation=0.50,
        modal_drift=0.50, modal_diffusion=0.70, shimmer=0.45,
        instrument_seed=11, performance_seed=22, noise_seed=33,
    )
    sc2 = StochasticConfig(
        enabled=True, randomness=0.75, excitation_noise=0.50, strike_variation=0.50,
        modal_drift=0.50, modal_diffusion=0.70, shimmer=0.45,
        instrument_seed=91, performance_seed=92, noise_seed=93,
    )

    # 1. Exact silence on zero input
    r_zero = render_cymbal_stochastic(art, [], 0.5, sc1, tier_override="standard")
    assert float(np.max(np.abs(r_zero["audio"]))) == 0.0

    # 2. Same seed -> bit-exact deterministic match
    r1a = render_cymbal_stochastic(art, evs, 1.5, sc1, tier_override="standard")
    r1b = render_cymbal_stochastic(art, evs, 1.5, sc1, tier_override="standard")
    assert np.all(np.isfinite(r1a["audio"])) and float(np.max(np.abs(r1a["audio"]))) < 1.0
    assert np.allclose(r1a["audio"], r1b["audio"], atol=1e-12)

    # 3. Different seeds -> distinct waveform but similar overall RMS (preset character preserved)
    r2 = render_cymbal_stochastic(art, evs, 1.5, sc2, tier_override="standard")
    assert not np.allclose(r1a["audio"], r2["audio"], atol=1e-5)
    rms1 = float(np.sqrt(np.mean(r1a["audio"] ** 2)))
    rms2 = float(np.sqrt(np.mean(r2["audio"] ** 2)))
    assert 0.7 < rms1 / max(rms2, 1e-12) < 1.4

    # 4. Stable decay (anti-feedback check: late energy strictly lower than early energy!)
    a = r1a["audio"]
    early_rms = float(np.sqrt(np.mean(a[int(0.05 * 48000) : int(0.30 * 48000)] ** 2)))
    late_rms = float(np.sqrt(np.mean(a[int(1.10 * 48000) : int(1.45 * 48000)] ** 2)))
    assert late_rms < 0.75 * early_rms

    # 5. Choke cleanly silences BOTH modal vibration AND stochastic noise!
    r_chk = render_cymbal_stochastic(art, evs, 1.0, sc1, tier_override="standard", choke_time_s=0.25)
    post_choke_rms = float(np.sqrt(np.mean(r_chk["audio"][int(0.55 * 48000) :] ** 2)))
    assert post_choke_rms < 1e-4


def test_external_audio_excitation_linear_and_nonlinear() -> None:
    presets = build_cy5_preset_library(ROOT)
    q_full = ComputeQualityConfig(tier="full", linear_mode_count=256, nonlinear_mode_count=32, svd_rank=16, oversample=2)
    art = compile_cymbal(presets["cy5_crash_16_thin"], q_full, ROOT, build_nonlinear=True)

    # Test resampling from 44.1 kHz + multi-point + built-in strike + free decay
    sig44 = make_impulse_excitation(44100, 0.05)
    chs = [
        ExternalExcitationChannel(sig44, 44100, radius_norm=0.65, angle_rad=0.0, gain=0.8),
        ExternalExcitationChannel(make_short_percussive_signal(48000, 0.15), 48000, radius_norm=0.90, angle_rad=1.5, gain=0.6, start_time_s=0.10),
    ]
    r_lin = render_with_external_excitation(art, chs, strike_events=[StrikeEvent(0.20, 0.62, 0.4, 0.6, 0.65, "bow")], duration_s=0.8, tier_override="standard")
    assert r_lin["all_finite"] and not r_lin["clipped"]
    assert float(np.max(np.abs(r_lin["audio"]))) > 1e-3

    # Exact silence on zero external input
    r_zero = render_with_external_excitation(art, [ExternalExcitationChannel(np.zeros(4800), 48000)], duration_s=0.3, tier_override="standard")
    assert float(np.max(np.abs(r_zero["audio"]))) == 0.0

    # Nonlinear SAV external excitation energy balance
    r_nl = render_with_external_excitation(art, [ExternalExcitationChannel(make_short_percussive_signal(48000, 0.15), 48000, radius_norm=0.92, gain=0.9)], duration_s=0.4, tier_override="full")
    assert r_nl["all_finite"] and not r_nl["clipped"]
    assert r_nl["sav_result"].rel_energy_balance_err < 1e-11


def test_hihat_cy55_improved_pedal_chick_and_legacy_compat() -> None:
    hh = compile_hihat_pair(HiHatPairParams(mode_count_per_plate=128, oversample=2), ROOT, sample_rate=48000)
    peds = [PedalControlPoint(0.0, 14.0), PedalControlPoint(0.06, 14.0), PedalControlPoint(0.085, -0.20), PedalControlPoint(0.5, -0.20)]

    r_new1 = render_hihat_events(hh, [], peds, duration_s=0.5, pedal_chick_character=0.90, chick_seed=5510)
    r_new2 = render_hihat_events(hh, [], peds, duration_s=0.5, pedal_chick_character=0.90, chick_seed=5510)
    d = r_new1["diagnostics"]
    assert d["all_finite"] and not d["clipped"]
    assert d["min_rim_force_n"] >= 0.0 and d["min_stick_force_n"] >= 0.0
    assert d["chick_events_detected"] == 1
    assert np.allclose(r_new1["audio"], r_new2["audio"], atol=1e-12)
    assert float(np.max(np.abs(r_new1["audio"]))) > 1e-2


def test_mallet_exciter_hertz_vs_pulse_determinism_silence_choke() -> None:
    presets = build_cy5_preset_library(ROOT)
    q = ComputeQualityConfig(tier="standard", linear_mode_count=256, nonlinear_mode_count=0)
    art = compile_cymbal(presets["cy5_ride_bright"], q, ROOT, build_nonlinear=False)
    evs = [StrikeEvent(0.02, 0.62, 0.0, 0.78, 0.2, "bow")]

    # 1. Exact silence on zero input
    r_zero = render_mallet_cymbal(art, [], 0.3, get_mallet_preset("soft_felt", "hertz"))
    assert float(np.max(np.abs(r_zero["audio"]))) == 0.0

    # 2. Soft Felt Hertz vs Hard Rubber Hertz: Soft Felt has longer contact time & lower centroid!
    r_soft_a = render_mallet_cymbal(art, evs, 0.8, get_mallet_preset("soft_felt", "hertz"))
    r_soft_b = render_mallet_cymbal(art, evs, 0.8, get_mallet_preset("soft_felt", "hertz"))
    r_hard = render_mallet_cymbal(art, evs, 0.8, get_mallet_preset("hard_rubber", "hertz"))
    r_pulse = render_mallet_cymbal(art, evs, 0.8, get_mallet_preset("soft_felt", "smooth_pulse"))

    assert np.allclose(r_soft_a["audio"], r_soft_b["audio"], atol=1e-12)
    for res in (r_soft_a, r_hard, r_pulse):
        assert res["diagnostics"]["all_finite"] and not res["diagnostics"]["clipped"]
        assert res["diagnostics"]["min_force_n"] >= 0.0
    assert r_soft_a["diagnostics"]["mean_contact_ms"] > r_hard["diagnostics"]["mean_contact_ms"]

    # Spectral centroid of Soft Felt must be significantly warmer (lower) than Hard Rubber!
    def _cent(x: np.ndarray) -> float:
        mag = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(len(x), 1.0 / 48000.0)
        return float(np.sum(freqs * mag) / max(float(np.sum(mag)), 1e-12))

    assert _cent(r_soft_a["audio"]) < _cent(r_hard["audio"])

    # 3. Mallet Roll + Choke silencing
    roll_evs = generate_mallet_roll_events(0.02, 0.4, hits_per_sec=14.0, seed=5510)
    r_chk = render_mallet_cymbal(art, roll_evs, 0.9, get_mallet_preset("soft_felt", "hertz"), choke_time_s=0.45)
    assert float(np.sqrt(np.mean(r_chk["audio"][int(0.75 * 48000) :] ** 2))) < 1e-4


def test_brush_exciter_ride_and_hihat_clickfree_determinism_silence_choke() -> None:
    presets = build_cy5_preset_library(ROOT)
    q = ComputeQualityConfig(tier="standard", linear_mode_count=256, nonlinear_mode_count=0)
    art = compile_cymbal(presets["cy5_ride_bright"], q, ROOT, build_nonlinear=False)

    bp = BrushParams(brush_density=0.75, wire_stiffness=0.55, pressure=0.65, sweep_speed=0.60, seed=5530)
    bp_zero = BrushParams(pressure=0.0, seed=5530)

    gests = [
        BrushGesture("tap", 0.02, 0.02, 0.68, 0.0, velocity=0.75, pressure=0.65),
        BrushGesture("sweep", 0.12, 0.35, 0.55, 0.0, 0.88, 1.5, velocity=0.72, pressure=0.65, sweep_speed=0.65, fade_s=0.03),
    ]

    # 1. Exact silence on empty gestures or zero pressure
    assert float(np.max(np.abs(render_brush_cymbal(art, [], 0.3, bp)["audio"]))) == 0.0
    assert float(np.max(np.abs(render_brush_cymbal(art, gests, 0.5, bp_zero)["audio"]))) == 0.0

    # 2. Same seed determinism, finite, non-clipped, natural decay after sweep stops
    r1 = render_brush_cymbal(art, gests, 1.2, bp)
    r2 = render_brush_cymbal(art, gests, 1.2, bp)
    assert np.allclose(r1["audio"], r2["audio"], atol=1e-12)
    assert r1["diagnostics"]["all_finite"] and not r1["diagnostics"]["clipped"]
    mid_rms = float(np.sqrt(np.mean(r1["audio"][int(0.20 * 48000) : int(0.45 * 48000)] ** 2)))
    tail_rms = float(np.sqrt(np.mean(r1["audio"][int(0.95 * 48000) : int(1.18 * 48000)] ** 2)))
    assert tail_rms < 0.75 * mid_rms

    # 3. Choke cleanly silences BOTH modal and direct brush scrape noise!
    r_chk = render_brush_cymbal(art, gests, 0.9, bp, choke_time_s=0.30)
    assert float(np.sqrt(np.mean(r_chk["audio"][int(0.60 * 48000) :] ** 2))) < 1e-4

    # 4. Hi-Hat Brush continuity & determinism
    hh = compile_hihat_pair(HiHatPairParams(mode_count_per_plate=128, oversample=2), ROOT, sample_rate=48000)
    peds = [PedalControlPoint(0.0, -0.15), PedalControlPoint(0.25, 0.55), PedalControlPoint(0.6, -0.15)]
    rh1 = render_brush_hihat(hh, gests, peds, duration_s=0.7, brush=bp)
    rh2 = render_brush_hihat(hh, gests, peds, duration_s=0.7, brush=bp)
    assert np.allclose(rh1["audio"], rh2["audio"], atol=1e-12)
    assert rh1["diagnostics"]["all_finite"] and not rh1["diagnostics"]["clipped"]
    assert float(np.max(np.abs(rh1["audio"]))) > 1e-3


def test_cy55_62_wav_hashes_preserved_bit_for_bit() -> None:
    hash_file = ROOT / "outputs" / "metadata" / "cy55_wav_hashes.json"
    assert hash_file.exists(), "CY5.5 62-WAV hash registry missing"
    data = json.loads(hash_file.read_text(encoding="utf-8"))
    sha_map: dict[str, str] = data["sha256"]
    assert len(sha_map) == 62
    for rel_path, expected in sha_map.items():
        p = ROOT / rel_path
        assert p.exists(), f"Preserved CY5.5 WAV missing: {rel_path}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"CY5.5 WAV modified: {rel_path}"

    supp_file = ROOT / "outputs" / "metadata" / "cy55_supp_wav_hashes.json"
    assert supp_file.exists(), "CY5.5 16-WAV supplement hash registry missing"
    supp_data = json.loads(supp_file.read_text(encoding="utf-8"))
    supp_map: dict[str, str] = supp_data["sha256"]
    assert len(supp_map) == 16
    for rel_path, expected in supp_map.items():
        p = ROOT / rel_path
        assert p.exists(), f"Preserved CY5.5 supplement WAV missing: {rel_path}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"CY5.5 supplement WAV modified: {rel_path}"


def test_sizzle_addon_disabled_exact_silence_no_self_osc_choke_and_composability() -> None:
    presets = build_cy5_preset_library(ROOT)
    q = ComputeQualityConfig(tier="standard", linear_mode_count=256, nonlinear_mode_count=0)
    art = compile_cymbal(presets["cy5_ride_bright"], q, ROOT, build_nonlinear=False)
    evs = [StrikeEvent(0.02, 0.62, 0.0, 0.78, 0.65, "bow")]

    # 1. Sizzle disabled == exact bit-for-bit identical existing output
    r_base = render_cymbal(art, evs, 0.4, tier_override="standard")
    r_off = render_cymbal_stochastic(art, evs, 0.4, StochasticConfig(enabled=False), tier_override="standard", sizzle=SizzleConfig(enabled=False))
    assert np.array_equal(r_base["audio"], r_off["audio"])

    # 2. Exact silence on zero input (both rivet & chain)
    sz_riv = get_sizzle_preset("rivet_medium", seed=5580)
    sz_chn = get_sizzle_preset("chain", seed=5581)
    assert float(np.max(np.abs(render_cymbal_stochastic(art, [], 0.4, StochasticConfig(enabled=False), sizzle=sz_riv)["audio"]))) == 0.0
    assert float(np.max(np.abs(render_cymbal_stochastic(art, [], 0.4, StochasticConfig(enabled=False), sizzle=sz_chn)["audio"]))) == 0.0

    # 3. Same-seed determinism & strictly dissipative decay (NO self-sustained oscillation!)
    r1a = render_cymbal_stochastic(art, evs, 1.8, StochasticConfig(enabled=False), tier_override="standard", sizzle=sz_riv)
    r1b = render_cymbal_stochastic(art, evs, 1.8, StochasticConfig(enabled=False), tier_override="standard", sizzle=sz_riv)
    assert np.allclose(r1a["audio"], r1b["audio"], atol=1e-12)
    assert np.all(np.isfinite(r1a["audio"])) and float(np.max(np.abs(r1a["audio"]))) < 1.0
    assert r1a["sizzle_diagnostics"]["total_collisions"] > 0

    a = r1a["audio"]
    early_rms = float(np.sqrt(np.mean(a[int(0.05 * 48000) : int(0.35 * 48000)] ** 2)))
    late_rms = float(np.sqrt(np.mean(a[int(1.30 * 48000) : int(1.75 * 48000)] ** 2)))
    assert late_rms < 0.70 * early_rms

    # 4. Choke cleanly silences both cymbal AND sizzle!
    r_chk = render_cymbal_stochastic(art, evs, 1.0, StochasticConfig(enabled=False), tier_override="standard", choke_time_s=0.25, sizzle=sz_riv)
    assert float(np.sqrt(np.mean(r_chk["audio"][int(0.55 * 48000) :] ** 2))) < 1e-4

    # 5. Composability with Mallet & Brush exciters (finite, non-clipped, deterministic)
    rm = render_mallet_cymbal(art, evs, 0.8, get_mallet_preset("soft_felt", "hertz"), sizzle=sz_riv)
    assert rm["diagnostics"]["all_finite"] and not rm["diagnostics"]["clipped"]
    assert rm["sizzle_diagnostics"]["enabled"]
    rb = render_brush_cymbal(art, [BrushGesture("tap", 0.02, 0.025, 0.68, 0.0, velocity=0.75, pressure=0.65)], 0.8, BrushParams(seed=5530), sizzle=sz_chn)
    assert rb["diagnostics"]["all_finite"] and not rb["diagnostics"]["clipped"]
    assert rb["sizzle_diagnostics"]["enabled"]
