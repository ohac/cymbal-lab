"""CY4 verification & regression tests:
1. CY3 WAV bit-for-bit SHA-256 preservation
2. Exact damped 3-level SAV pre-warping frequency & decay accuracy
3. 3D Fresnel near-field radiation physical sanity & low-mid support
4. CY4 Light / Standard / Full engine determinism, energy balance, and compression-only Hertz
5. Extended reference analyzer (1/3-octave T60 & ESPRIT) accuracy on synthetic ground-truth signal
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cymbal_lab.cy4_audit import exact_damped_prewarp, exact_three_level_sav_poles
from cymbal_lab.cy4_calibration import (
    CY4PresetConfig,
    build_cy4_calibrated_system,
    render_cy4_engine,
)
from cymbal_lab.reference_analysis import (
    compute_third_octave_decay,
    esprit_tail_modes,
)
from cymbal_lab.strike import StrikeEvent

ROOT = Path(__file__).resolve().parent.parent


def test_cy3_wav_hashes_preserved_bit_for_bit() -> None:
    hash_file = ROOT / "outputs" / "metadata" / "cy3_wav_hashes.json"
    assert hash_file.exists(), "CY3 WAV hash registry missing"
    data = json.loads(hash_file.read_text(encoding="utf-8"))
    sha_map: dict[str, str] = data["sha256"]
    assert len(sha_map) >= 36
    for rel_path, expected in sha_map.items():
        p = ROOT / rel_path
        assert p.exists(), f"Preserved CY3 WAV missing: {rel_path}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"CY3 WAV modified: {rel_path}"


def test_exact_damped_sav_prewarp_matches_target_pole() -> None:
    fs = 96000.0
    dt = 1.0 / fs
    freqs = np.array([200.0, 1000.0, 4000.0, 8000.0, 13000.0, 16000.0])
    sigmas = np.array([1.2, 2.0, 4.5, 8.0, 14.0, 18.0])
    omegas = 2.0 * math.pi * freqs
    omega_d = np.sqrt(omegas**2 - sigmas**2)

    w_pre, s_pre, valid = exact_damped_prewarp(omegas, sigmas, dt)
    assert np.all(valid)
    w_eff, s_eff = exact_three_level_sav_poles(w_pre, s_pre, dt)

    freq_err_cents = np.abs(1200.0 * np.log2(w_eff / omega_d))
    damp_err_pct = np.abs(100.0 * (s_eff - sigmas) / sigmas)
    assert float(np.max(freq_err_cents)) < 1e-4
    assert float(np.max(damp_err_pct)) < 1e-4


def test_cy4_light_standard_full_determinism_and_physics() -> None:
    preset = CY4PresetConfig(
        name="cy4_test",
        output_gain=7.5,
        reference_impulse_scale=0.115,
    )
    sys_bundle = build_cy4_calibrated_system(preset, ROOT, sample_rate=48000, apply_hammering=True)

    # Fresnel near-field radiation must produce finite positive weights with strong low-mid radiative modes
    bank = sys_bundle["bank"]
    low_mid_mask = (bank.frequencies_hz >= 300.0) & (bank.frequencies_hz <= 1200.0)
    assert np.any(low_mid_mask)
    assert float(np.max(bank.radiation_weights[low_mid_mask])) > 0.03
    assert np.all(np.isfinite(bank.radiation_weights))
    assert float(np.min(bank.radiation_weights)) >= 0.0

    events = [
        StrikeEvent(0.02, 0.62, 0.0, 0.65, 0.62, "bow"),
        StrikeEvent(0.18, 0.19, 0.3, 0.60, 0.62, "bell"),
    ]

    for tier in ("light", "standard", "full"):
        r1 = render_cy4_engine(sys_bundle, preset, events, duration_s=0.35, tier=tier)  # type: ignore[arg-type]
        r2 = render_cy4_engine(sys_bundle, preset, events, duration_s=0.35, tier=tier)  # type: ignore[arg-type]
        a1, a2 = r1["audio"], r2["audio"]
        assert np.all(np.isfinite(a1))
        assert float(np.max(np.abs(a1))) < 1.0
        assert np.allclose(a1, a2, rtol=0.0, atol=1e-12), f"{tier} non-deterministic"
        if r1["stick_diagnostics"] is not None:
            for dg in r1["stick_diagnostics"]:
                assert dg.min_force_n >= 0.0
                assert dg.total_impulse_ns > 0.0
        if r1["sav_result"] is not None:
            assert r1["sav_result"].rel_energy_balance_err < 1e-11
            assert r1["sav_result"].sav_min_arg > 0.0


def test_reference_analysis_t60_and_esprit_recover_ground_truth() -> None:
    sr = 48000
    t = np.arange(int(3.0 * sr), dtype=np.float64) / sr
    # Synthetic ground truth: two known damped sinusoids at 500 Hz (T60=3.0s) and 1600 Hz (T60=1.5s)
    sig1 = math.log(1000.0) / 3.0
    sig2 = math.log(1000.0) / 1.5
    x = 0.6 * np.exp(-sig1 * t) * np.sin(2.0 * math.pi * 500.0 * t) + 0.4 * np.exp(-sig2 * t) * np.sin(
        2.0 * math.pi * 1600.0 * t
    )

    toct = compute_third_octave_decay(x, sr, onset_s=0.0, noise_floor_dbfs=-110.0)
    by_fc = {int(b["fc_hz"]): b for b in toct["bands"]}
    assert by_fc[500]["estimated_t60_s"] is not None
    assert abs(by_fc[500]["estimated_t60_s"] - 3.0) < 0.25
    assert by_fc[1600]["estimated_t60_s"] is not None
    assert abs(by_fc[1600]["estimated_t60_s"] - 1.5) < 0.20

    esp = esprit_tail_modes(x, sr, onset_s=0.0, band_hz=(250.0, 2200.0), n_components=4)
    freqs_est = [c["freq_hz"] for c in esp["components"]]
    assert any(abs(f - 500.0) < 2.0 for f in freqs_est), f"500 Hz not recovered: {freqs_est}"
    assert any(abs(f - 1600.0) < 3.0 for f in freqs_est), f"1600 Hz not recovered: {freqs_est}"
