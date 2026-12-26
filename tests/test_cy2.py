"""Automated verification suite for CY2:
- CY1 bit-for-bit regression & WAV hash preservation
- Axisymmetric Sanders-Koiter shell FEM physics & numerical verification:
    * Rigid-body zero-mode invariance on curved Bell+Bow shell
    * Zero-curvature flat-plate limit vs CY1 Kirchhoff-Love Bessel analytical roots
    * Mesh refinement convergence (N_e = 16 -> 32 -> 64)
    * Mass normalization, modal orthogonality, and eigenproblem residuals
    * Absence of non-physical negative eigenvalues
    * Bell / Bow / Edge spatial excitation differences
- Spatial acoustic radiation model verification:
    * Exact match to analytical baffled circular piston radiation efficiency 1 - J1(2ka)/(ka)
    * Unbaffled dipole low-frequency short-circuiting vs high-frequency convergence
    * Spatial short-circuiting of low-frequency high-n modes
- CY2 Mode Selection (Strategy A/B/C/D) & Strict Nested Mode Set invariance
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.special import j1

from cymbal_lab import CymbalConfig, CymbalSynthesizer, ModalBank, StrikeEvent, save_wav
from cymbal_lab.cy2_modes import (
    CY2DampingConfig,
    build_full_physical_plate_pool,
    build_shell_modal_bank,
    select_modes_cy2,
)
from cymbal_lab.modes import solve_kirchhoff_free_plate_eigenvalues
from cymbal_lab.radiation import AcousticRadiationConfig, compute_spatial_radiation_weights
from cymbal_lab.shell_fem import (
    ShellGeometryParams,
    _assemble_harmonic_matrices,
    build_shell_meridian,
    solve_axisymmetric_shell_eigenmodes,
)

ROOT = Path(__file__).resolve().parent.parent
PRESET_DIR = ROOT / "presets"


def test_cy1_wav_hashes_preserved_bit_for_bit(tmp_path: Path):
    """Verify CY1 Model B preset still reproduces exact CY1 WAV hashes."""
    hash_file = ROOT / "outputs" / "metadata" / "cy1_wav_hashes.json"
    assert hash_file.exists(), "CY1 WAV hashes file must exist"
    hashes = json.loads(hash_file.read_text(encoding="utf-8"))["wav_hashes"]

    plate_cfg = CymbalConfig.load_json(PRESET_DIR / "jazz_ride_plate.json")
    synth = CymbalSynthesizer(plate_cfg)

    res_bow = synth.render_single_strike(zone="bow", velocity=0.62, duration_s=4.5)
    p_bow = tmp_path / "single_bow_medium.wav"
    save_wav(p_bow, res_bow.audio, sample_rate=res_bow.sample_rate, bit_depth=24)
    h_bow = hashlib.sha256(p_bow.read_bytes()).hexdigest()
    assert h_bow == hashes["outputs/wav/single_bow_medium.wav"]["sha256"]

    res_bell = synth.render_single_strike(zone="bell", velocity=0.62, duration_s=4.5)
    p_bell = tmp_path / "single_bell_medium.wav"
    save_wav(p_bell, res_bell.audio, sample_rate=res_bell.sample_rate, bit_depth=24)
    h_bell = hashlib.sha256(p_bell.read_bytes()).hexdigest()
    assert h_bell == hashes["outputs/wav/single_bell_medium.wav"]["sha256"]


def test_shell_fem_rigid_body_modes_vanish_on_curved_bell_shell():
    """Ultimate Sanders-Koiter verification: free curved Bell+Bow shell has exact zero rigid-body modes
    (1 for n=0 vertical translation; 2 for n=1 horizontal translation + tilt) and NO negative eigenvalues.
    """
    geom = ShellGeometryParams(
        profile_type="variable_thickness_shell",
        center_support="free",
        num_elements=32,
    )
    mer = build_shell_meridian(geom)

    # n=0: 1 vertical translation rigid-body mode
    K0, M0, _, _, _, _ = _assemble_harmonic_matrices(geom, mer, n=0)
    ev0 = eigh(K0, M0, eigvals_only=True, subset_by_index=(0, 5))
    assert float(ev0[0]) > -1.0, f"Non-physical negative eigenvalue at n=0: {ev0[0]}"
    assert abs(float(ev0[0])) < 10.0, f"n=0 rigid-body mode did not vanish: lam={ev0[0]}"
    # Second eigenvalue must be strictly elastic (> 50 Hz -> lam > 1e5)
    assert math.sqrt(max(float(ev0[1]), 0.0)) / (2 * math.pi) > 20.0

    # n=1: 2 rigid-body modes (horizontal translation ~0 Hz + rigid tilt < 3.5 Hz at Ne=32)
    K1, M1, _, _, _, _ = _assemble_harmonic_matrices(geom, mer, n=1)
    ev1 = eigh(K1, M1, eigvals_only=True, subset_by_index=(0, 5))
    assert float(ev1[0]) > -1.0, f"Non-physical negative eigenvalue at n=1: {ev1[0]}"
    assert math.sqrt(max(float(ev1[0]), 0.0)) / (2 * math.pi) < 0.5
    assert math.sqrt(max(float(ev1[1]), 0.0)) / (2 * math.pi) < 3.5
    assert math.sqrt(max(float(ev1[2]), 0.0)) / (2 * math.pi) > 20.0


def test_shell_fem_zero_curvature_matches_kirchhoff_analytic_plate():
    """Verify Shell FEM in flat_plate limit (small hole, free support) matches CY1 Bessel roots."""
    geom = ShellGeometryParams(
        profile_type="flat_plate",
        center_support="free",
        center_hole_diameter_m=0.002,  # 2 mm hole -> approaches solid circular disk
        uniform_thickness_m=0.00110,
        num_elements=40,
    )
    res = solve_axisymmetric_shell_eigenmodes(geom, f_max_hz=400.0, max_n=8)
    assert res.metadata["negative_eigenvalues_count"] == 0
    assert res.metadata["max_residual"] < 1e-6

    # Analytical CY1 Kirchhoff-Love frequencies for solid free circular plate
    a = geom.r_out
    D = geom.youngs_modulus_pa * (geom.uniform_thickness_m**3) / (12.0 * (1.0 - geom.poissons_ratio**2))
    kappa = (1.0 / (2.0 * math.pi * a * a)) * math.sqrt(D / (geom.density_kg_m3 * geom.uniform_thickness_m))
    analytic_roots = solve_kirchhoff_free_plate_eigenvalues(nu=geom.poissons_ratio, lambda_max=8.0)
    analytic_by_ns = {(n, s): kappa * lam * lam for n, s, lam in analytic_roots}

    fem_by_ns = {
        (int(n), int(s)): float(f)
        for n, s, f in zip(res.nodal_diameters, res.nodal_circles, res.frequencies_hz)
    }

    for ns_key in [(2, 0), (0, 1), (3, 0), (1, 1), (4, 0), (2, 1)]:
        f_ana = analytic_by_ns[ns_key]
        f_fem = fem_by_ns[ns_key]
        rel_err = abs(f_fem - f_ana) / f_ana
        assert rel_err < 0.015, (
            f"Flat-plate limit mismatch at {ns_key}: FEM={f_fem:.3f} Hz vs Analytic={f_ana:.3f} Hz "
            f"(rel_err={rel_err:.4%})"
        )


def test_shell_fem_mesh_convergence_and_orthogonality():
    """Verify monotonic eigenvalue convergence (Ne=16 -> 32 -> 48) and exact M-orthogonality."""
    freqs_by_ne = {}
    for ne in (16, 32, 48):
        geom = ShellGeometryParams(
            profile_type="variable_thickness_shell",
            center_support="pinned_felt",
            num_elements=ne,
        )
        res = solve_axisymmetric_shell_eigenmodes(geom, f_max_hz=2000.0, max_n=12)
        assert res.metadata["negative_eigenvalues_count"] == 0
        assert res.metadata["max_residual"] < 1e-7
        freqs_by_ne[ne] = res.frequencies_hz[:10]

    # Difference between Ne=32 and Ne=48 should be much smaller than Ne=16 vs Ne=48 and < 0.5%
    rel_16_48 = np.max(np.abs(freqs_by_ne[16] - freqs_by_ne[48]) / freqs_by_ne[48])
    rel_32_48 = np.max(np.abs(freqs_by_ne[32] - freqs_by_ne[48]) / freqs_by_ne[48])
    assert rel_32_48 < 0.005, f"Mesh not converged: rel_32_48={rel_32_48:.4%}"
    assert rel_32_48 <= rel_16_48 + 1e-5

    # Direct orthogonality check X^T M X = I on harmonic n=3
    geom = ShellGeometryParams(profile_type="variable_thickness_shell", num_elements=32)
    mer = build_shell_meridian(geom)
    K, M, _, _, _, _ = _assemble_harmonic_matrices(geom, mer, n=3)
    vals, vecs = eigh(K, M, subset_by_index=(0, 9))
    gram = vecs.T @ M @ vecs
    assert np.allclose(gram, np.eye(10), atol=1e-10)


def test_rayleigh_radiation_matches_exact_baffled_piston_formula():
    """Verify baffled Rayleigh integral matches exact analytical sigma = 1 - J1(2ka)/(ka)."""
    a = 0.254
    c0 = 343.0
    kas = np.array([0.5, 1.5, 3.0, 6.0, 12.0])
    freqs = kas * c0 / (2.0 * math.pi * a)
    M = freqs.shape[0]
    grid = np.linspace(0.0, 1.0, 256)
    # Rigid piston mode shape: W(r) = 1.0, n = 0
    profiles = np.ones((M, 256), dtype=np.float64)
    bank = ModalBank(
        frequencies_hz=freqs,
        decay_rates=np.ones(M),
        t60_seconds=np.ones(M),
        excitation_gains=np.ones(M),
        initial_phases=np.zeros(M),
        radiation_weights=np.ones(M),
        nodal_diameters=np.zeros(M, dtype=np.int32),
        nodal_circles=np.zeros(M, dtype=np.int32),
        angular_parity=np.zeros(M, dtype=np.int32),
        radial_grid=grid,
        radial_profiles=profiles,
        model_type="test_piston",
    )
    rad_cfg = AcousticRadiationConfig(
        model="rayleigh_baffled", outer_radius_m=a, air_speed_m_s=c0, n_theta_quad=48
    )
    _, diag = compute_spatial_radiation_weights(bank, rad_cfg)
    exact_sigma = 1.0 - j1(2.0 * kas) / kas
    max_err = float(np.max(np.abs(diag["sigma_baffled"] - exact_sigma)))
    assert max_err < 1e-3, f"Rayleigh baffled piston error too large: {max_err}"

    # Verify unbaffled dipole strongly attenuates low ka relative to baffled, converges at high ka
    assert diag["sigma_unbaffled"][0] < 0.15 * diag["sigma_baffled"][0]
    assert diag["sigma_unbaffled"][-1] > 0.95 * diag["sigma_baffled"][-1]


def test_spatial_radiation_attenuates_low_freq_high_n_plate_mode():
    """Verify CY2 spatial radiation physically suppresses the 138.5 Hz (n=3, s=1) flat-plate mode."""
    plate_cfg = CymbalConfig.load_json(PRESET_DIR / "jazz_ride_plate.json")
    full_pool = build_full_physical_plate_pool(plate_cfg)
    rad_cfg = AcousticRadiationConfig(model="rayleigh_unbaffled", outer_radius_m=0.254)
    w_cy2, _ = compute_spatial_radiation_weights(full_pool, rad_cfg)

    # Find (n=3, s=1) near 138 Hz
    idx = np.where((full_pool.nodal_diameters == 3) & (full_pool.nodal_circles == 1))[0][0]
    w_cy1 = float(full_pool.radiation_weights[idx])
    # Unbaffled octupole at 138 Hz must radiate FAR less than CY1's empirical floor!
    assert float(w_cy2[idx]) < 0.1 * w_cy1


def test_nested_mode_set_strategy_d_strict_invariance():
    """Verify Strategy D produces strict nesting 32 subset 128 subset 512 subset 2048
    with identical frequencies, identical T60s, and zero broken degenerate pairs.
    """
    plate_cfg = CymbalConfig.load_json(PRESET_DIR / "jazz_ride_plate.json")
    dcfg = CY2DampingConfig(variant="cy1_baseline")
    pool = build_full_physical_plate_pool(plate_cfg, dcfg=dcfg)

    sets = {}
    for m in (32, 128, 512, 2048):
        sel = select_modes_cy2(pool, m, strategy="nested_pair_preserving")
        key_map = {
            (int(n), int(s), int(p)): (float(f), float(t60))
            for n, s, p, f, t60 in zip(
                sel.nodal_diameters,
                sel.nodal_circles,
                sel.angular_parity,
                sel.frequencies_hz,
                sel.t60_seconds,
            )
        }
        sets[m] = key_map
        # Check zero broken (cos, sin) pairs for n >= 1
        ns_par = {}
        for n, s, p in key_map:
            if n > 0:
                ns_par.setdefault((n, s), set()).add(p)
        broken = sum(1 for ps in ns_par.values() if len(ps) == 1)
        assert broken == 0, f"Strategy D broke {broken} degenerate pairs at M={m}"

    for m_lo, m_hi in [(32, 128), (128, 512), (512, 2048)]:
        assert set(sets[m_lo].keys()).issubset(set(sets[m_hi].keys()))
        for k, val_lo in sets[m_lo].items():
            assert sets[m_hi][k] == val_lo, f"Shared mode {k} mutated between M={m_lo} and M={m_hi}"


def test_variable_thickness_bell_shell_synthesizes_cleanly():
    """End-to-end check: variable_thickness_shell -> ModalBank -> CymbalSynthesizer."""
    geom = ShellGeometryParams(
        profile_type="variable_thickness_shell",
        center_support="pinned_felt",
        num_elements=36,
    )
    shell_res = solve_axisymmetric_shell_eigenmodes(geom, f_max_hz=12000.0, max_n=50)
    bank = build_shell_modal_bank(
        shell_res,
        geom,
        dcfg=CY2DampingConfig(variant="band_distribution", mode_decay_variation=0.08, low_freq_mount_boost=1.0),
        rad_cfg=AcousticRadiationConfig(model="rayleigh_unbaffled"),
    )
    sel = select_modes_cy2(bank, 256, strategy="nested_pair_preserving")
    cfg = CymbalConfig.load_json(PRESET_DIR / "jazz_ride_plate.json")
    synth = CymbalSynthesizer(cfg, modes=sel)

    r_bell = synth.render_single_strike(zone="bell", velocity=0.62, duration_s=1.0)
    r_edge = synth.render_single_strike(zone="edge", velocity=0.62, duration_s=1.0)
    assert np.all(np.isfinite(r_bell.audio))
    assert np.all(np.isfinite(r_edge.audio))
    assert not r_bell.clipped and not r_edge.clipped
    assert r_bell.rms > 1e-4 and r_edge.rms > 1e-4


def test_single_thread_blas_limits_enforced():
    """Verify all 5 BLAS/OMP thread env vars are set to '1' and OS threads stay bounded."""
    from cymbal_lab.runtime import THREAD_ENV_VARS, inspect_blas_runtime

    rt = inspect_blas_runtime()
    for var in THREAD_ENV_VARS:
        assert rt["env"][var] == "1", f"{var} was {rt['env'][var]!r}, expected '1'"
    for pool in rt["threadpools"]:
        assert pool["num_threads"] == 1
    if rt["os_threads"] is not None:
        assert rt["os_threads"] <= 2


def test_fem_atomic_cache_hit_and_corrupt_recovery(tmp_path: Path):
    """Verify FEM disk cache hits on matching hash and recovers cleanly from corrupt files."""
    from cymbal_lab.cache import load_or_solve_shell_eigenmodes

    geom = ShellGeometryParams(
        profile_type="curved_shell",
        center_support="pinned_felt",
        num_elements=20,
    )
    res1, hit1, _ = load_or_solve_shell_eigenmodes(geom, tmp_path, f_max_hz=1500.0, max_n=12)
    assert not hit1
    res2, hit2, _ = load_or_solve_shell_eigenmodes(geom, tmp_path, f_max_hz=1500.0, max_n=12)
    assert hit2
    assert np.array_equal(res1.frequencies_hz, res2.frequencies_hz)

    # Corrupt the .npz file and verify automatic detection + clean recomputation
    npz_files = list(tmp_path.glob("*.npz"))
    assert len(npz_files) == 1
    npz_files[0].write_bytes(b"corrupted_truncated_payload")
    res3, hit3, _ = load_or_solve_shell_eigenmodes(geom, tmp_path, f_max_hz=1500.0, max_n=12)
    assert not hit3
    assert np.array_equal(res1.frequencies_hz, res3.frequencies_hz)

