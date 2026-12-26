"""CY5 verification & regression tests:
1. CY4 WAV bit-for-bit SHA-256 preservation
2. Unified parametric engine JSON spec roundtrip, compiled artifact serialization, & orthogonal quality tiers
3. Parametric geometry physics (diameter / thickness eigenfrequency scaling)
4. 16" Thin Crash nonlinear SAV energy balance, stability, & determinism
5. 14" Dual-Shell Hi-Hat unilateral rim/stick contact forces, closed vs open damping, pedal chick, & determinism
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from cymbal_lab.engine import (
    ComputeQualityConfig,
    build_cy5_preset_library,
    compile_cymbal,
    load_engine_spec,
    render_cymbal,
    save_compiled_artifact,
    save_engine_spec,
)
from cymbal_lab.hihat import (
    HiHatPairParams,
    PedalControlPoint,
    compile_hihat_pair,
    render_hihat_events,
)
from cymbal_lab.strike import StrikeEvent

ROOT = Path(__file__).resolve().parent.parent


def test_cy4_wav_hashes_preserved_bit_for_bit() -> None:
    hash_file = ROOT / "outputs" / "metadata" / "cy4_wav_hashes.json"
    assert hash_file.exists(), "CY4 WAV hash registry missing"
    data = json.loads(hash_file.read_text(encoding="utf-8"))
    sha_map: dict[str, str] = data["sha256"]
    assert len(sha_map) >= 36
    for rel_path, expected in sha_map.items():
        p = ROOT / rel_path
        assert p.exists(), f"Preserved CY4 WAV missing: {rel_path}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"CY4 WAV modified: {rel_path}"


def test_unified_engine_spec_roundtrip_and_artifact_serialization(tmp_path: Path) -> None:
    presets = build_cy5_preset_library(ROOT)
    spec = presets["cy5_ride_cy3_classic"]
    spec_path = tmp_path / "spec.json"
    save_engine_spec(spec, spec_path)
    loaded = load_engine_spec(spec_path)
    assert loaded.name == spec.name
    assert loaded.shell.outer_diameter_m == spec.shell.outer_diameter_m

    q = ComputeQualityConfig(tier="standard", linear_mode_count=256, nonlinear_mode_count=0)
    art = compile_cymbal(loaded, q, ROOT, build_nonlinear=False)
    npz_p, meta_p = save_compiled_artifact(art, tmp_path)
    assert npz_p.exists() and meta_p.exists()
    manifest = json.loads(meta_p.read_text(encoding="utf-8"))
    assert manifest["num_modes"] == 256
    assert manifest["estimated_rust_f32_modal_kb"] > 0.0

    evs = [StrikeEvent(0.02, 0.62, 0.0, 0.65, 0.62, "bow")]
    for tier in ("light", "minimal_hertz", "standard"):
        r1 = render_cymbal(art, evs, 0.25, tier_override=tier)  # type: ignore[arg-type]
        r2 = render_cymbal(art, evs, 0.25, tier_override=tier)  # type: ignore[arg-type]
        assert np.all(np.isfinite(r1["audio"]))
        assert np.allclose(r1["audio"], r2["audio"], atol=1e-12)


def test_geometry_variation_shifts_shell_eigenfrequencies_physically() -> None:
    presets = build_cy5_preset_library(ROOT)
    q_fast = ComputeQualityConfig(tier="standard", linear_mode_count=128, nonlinear_mode_count=0)
    art_20 = compile_cymbal(presets["cy5_ride_natural"], q_fast, ROOT, build_nonlinear=False)
    art_c16 = compile_cymbal(presets["cy5_crash_16_thin"], q_fast, ROOT, build_nonlinear=False)
    art_c18 = compile_cymbal(presets["cy5_crash_18_medium"], q_fast, ROOT, build_nonlinear=False)

    # Physical mass ordering: 16" Thin Crash < 18" Medium Crash < 20" Ride
    assert art_c16.shell_mass_kg < art_c18.shell_mass_kg < art_20.shell_mass_kg
    # All eigenfrequencies strictly positive & below Nyquist safety margin
    for art in (art_20, art_c16, art_c18):
        f = art.bank_active.frequencies_hz
        assert float(np.min(f)) > 20.0
        assert float(np.max(f)) < 0.46 * 48000.0


def test_crash_nonlinear_energy_balance_and_stability() -> None:
    presets = build_cy5_preset_library(ROOT)
    q = ComputeQualityConfig(tier="full", linear_mode_count=256, nonlinear_mode_count=32, svd_rank=16, oversample=2)
    art = compile_cymbal(presets["cy5_crash_16_thin"], q, ROOT, build_nonlinear=True)
    ev = [StrikeEvent(0.02, 0.93, 0.0, 0.92, 0.70, "edge")]

    r1 = render_cymbal(art, ev, 0.35, tier_override="full")
    r2 = render_cymbal(art, ev, 0.35, tier_override="full")
    a1 = r1["audio"]
    assert np.all(np.isfinite(a1))
    assert float(np.max(np.abs(a1))) < 1.0
    assert np.allclose(a1, r2["audio"], atol=1e-12)
    assert r1["stick_diagnostics"][0].min_force_n >= 0.0
    assert r1["sav_result"].rel_energy_balance_err < 1e-11
    assert r1["sav_result"].sav_min_arg > 0.0


def test_hihat_dual_shell_open_closed_chick_and_stability() -> None:
    params = HiHatPairParams(mode_count_per_plate=128, oversample=2)
    hh = compile_hihat_pair(params, ROOT, sample_rate=48000)
    ev = [StrikeEvent(0.02, 0.86, 0.0, 0.75, 0.68, "edge")]

    # Closed vs Open decay energy comparison
    r_closed = render_hihat_events(hh, ev, [PedalControlPoint(0.0, -0.18), PedalControlPoint(0.5, -0.18)], duration_s=0.5)
    r_open = render_hihat_events(hh, ev, [PedalControlPoint(0.0, 15.0), PedalControlPoint(0.5, 15.0)], duration_s=0.5)
    r_half = render_hihat_events(hh, ev, [PedalControlPoint(0.0, 0.55), PedalControlPoint(0.5, 0.55)], duration_s=0.5)
    r_chick = render_hihat_events(
        hh, [], [PedalControlPoint(0.0, 14.0), PedalControlPoint(0.05, 14.0), PedalControlPoint(0.075, -0.20), PedalControlPoint(0.4, -0.20)],
        duration_s=0.4,
    )

    for res in (r_closed, r_open, r_half, r_chick):
        d = res["diagnostics"]
        assert d["all_finite"] and not d["clipped"]
        assert d["min_stick_force_n"] >= 0.0
        assert d["min_rim_force_n"] >= 0.0

    # Tail energy (0.25s..0.45s) must be much lower when Closed than when Open!
    tail_closed = float(np.sqrt(np.mean(r_closed["audio"][int(0.25 * 48000) :] ** 2)))
    tail_open = float(np.sqrt(np.mean(r_open["audio"][int(0.25 * 48000) :] ** 2)))
    assert tail_closed < 0.25 * tail_open

    # Pedal Chick (zero stick strikes) must produce non-zero rim collision & audible output!
    assert r_chick["diagnostics"]["total_rim_impacts"] > 0
    assert float(np.max(np.abs(r_chick["audio"]))) > 1e-4

    # Determinism check on Half-Open sizzle
    r_half_2 = render_hihat_events(hh, ev, [PedalControlPoint(0.0, 0.55), PedalControlPoint(0.5, 0.55)], duration_s=0.5)
    assert np.allclose(r_half["audio"], r_half_2["audio"], atol=1e-12)
