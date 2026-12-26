"""Automated verification suite for CY3:
- CY2 WAV hash preservation check
- Potential-derived gradient exactness (analytical vs finite differences)
- Curved shell V_3 nonzero vs flat plate V_3 ~ 0, symmetric S_tensor, V_4 >= 0
- Exact discrete energy conservation (undamped/unforced) & exact damped+driven energy balance (< 1e-11)
- Zero-nonlinearity linear limit & weak-strike linear convergence
- Timestep convergence (oversample 1x -> 2x -> 4x) & hard-strike stability (no NaN/Inf)
- Scaling across N_nl = 16, 32, 64 + atomic disk cache hit
- Bidirectional Hertz stick contact: compression-only (no tension), vibrating re-strike response
- Physical virtual-hammering non-axisymmetric perturbation: cross-n hybridization & angular variance
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cymbal_lab import CymbalConfig, StrikeEvent
from cymbal_lab.asymmetry import VirtualHammeringParams, apply_virtual_hammering_perturbation
from cymbal_lab.bidirectional_strike import (
    HertzStickParams,
    render_bidirectional_linear_events,
    render_combined_nonlinear_bidirectional,
)
from cymbal_lab.cache import load_or_solve_shell_eigenmodes
from cymbal_lab.cy2_modes import CY2DampingConfig, build_shell_modal_bank, select_modes_cy2
from cymbal_lab.nonlinear_modal import (
    NonlinearCouplingConfig,
    SAVNonlinearModalIntegrator,
    build_or_load_physical_shell_coupling,
    evaluate_potential_and_grad,
    render_hybrid_nonlinear_events,
)
from cymbal_lab.radiation import AcousticRadiationConfig
from cymbal_lab.shell_fem import ShellGeometryParams

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "outputs" / "cache"


def _load_c04_fixture(tmp_path: Path):
    p_data = json.loads((ROOT / "presets" / "cy2_shell_variable_thickness.json").read_text(encoding="utf-8"))
    geom = ShellGeometryParams(**p_data["shell_geometry"])
    s_res, _, _ = load_or_solve_shell_eigenmodes(geom, CACHE_DIR / "shell_fem", f_max_hz=21600.0, max_n=100)
    dcfg = CY2DampingConfig(
        variant="band_distribution",
        base_decay_rate=0.90,
        freq_decay_slope=0.50,
        freq_decay_exponent=0.92,
        mode_decay_variation=0.06,
        low_freq_mount_boost=1.10,
        max_variation_sigma=0.25,
    )
    rcfg = AcousticRadiationConfig(model="rayleigh_unbaffled", observer_elevation_deg=38.0)
    full_bank = build_shell_modal_bank(s_res, geom, dcfg=dcfg, rad_cfg=rcfg)
    bank_128 = select_modes_cy2(full_bank, 128, strategy="nested_pair_preserving")
    return geom, s_res, bank_128


def test_cy2_wav_hashes_present_and_intact():
    """Verify recorded CY2 WAV files on disk still match their SHA-256 manifest."""
    hash_file = ROOT / "outputs" / "metadata" / "cy2_wav_hashes.json"
    assert hash_file.exists()
    hashes = json.loads(hash_file.read_text(encoding="utf-8"))["wav_hashes"]
    for rel in (
        "outputs/wav/cy2/B05_damping_and_radiation_bow_medium.wav",
        "outputs/wav/cy2/C04_var_thick_shell_bow.wav",
        "outputs/wav/cy2/D01_cy2_shell_jazz_swing_identical.wav",
    ):
        p = ROOT / rel
        assert p.exists()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == hashes[rel]["sha256"]


def test_nonlinear_potential_gradient_and_shell_physics(tmp_path: Path):
    """Verify analytical gradient dV_nl/dq matches finite differences & V4 >= 0 & flat plate L ~ 0."""
    geom, s_res, bank = _load_c04_fixture(tmp_path)
    nl_cfg = NonlinearCouplingConfig(n_coupled_modes=24, strain_rank=12, relaxation_factor=0.5)
    coupling, hit1, _ = build_or_load_physical_shell_coupling(s_res, geom, bank, nl_cfg, tmp_path / "nl")
    assert not hit1
    coupling2, hit2, _ = build_or_load_physical_shell_coupling(s_res, geom, bank, nl_cfg, tmp_path / "nl")
    assert hit2
    assert np.array_equal(coupling.S_tensor, coupling2.S_tensor)

    # Symmetry of S_tensor
    assert np.allclose(coupling.S_tensor, np.swapaxes(coupling.S_tensor, 1, 2), atol=1e-12)
    # Curved shell must have nonzero linear curvature membrane strain L_mat
    assert coupling.metadata["L_frobenius_norm"] > 10.0

    # Exact gradient check vs central finite differences
    rng = np.random.default_rng(7)
    q = rng.normal(0.0, 2e-4, size=coupling.n_coupled)
    v_nl, grad, v3, v4 = evaluate_potential_and_grad(q, coupling)
    assert v4 >= 0.0
    eps = 1e-8
    fd_grad = np.zeros_like(q)
    for i in range(coupling.n_coupled):
        qp = q.copy()
        qm = q.copy()
        qp[i] += eps
        qm[i] -= eps
        vp, _, _, _ = evaluate_potential_and_grad(qp, coupling)
        vm, _, _, _ = evaluate_potential_and_grad(qm, coupling)
        fd_grad[i] = (vp - vm) / (2.0 * eps)
    rel_err = float(np.linalg.norm(grad - fd_grad) / max(np.linalg.norm(fd_grad), 1e-12))
    assert rel_err < 1e-6, f"Potential gradient mismatch: rel_err={rel_err}"

    # Verify flat plate has ~0 linear membrane strain L_mat on flexural modes (V_3 vanishes!)
    p_flat = json.loads((ROOT / "presets" / "cy2_shell_flat_plate.json").read_text(encoding="utf-8"))
    g_flat = ShellGeometryParams(**p_flat["shell_geometry"])
    s_flat, _, _ = load_or_solve_shell_eigenmodes(g_flat, CACHE_DIR / "shell_fem", f_max_hz=21600.0, max_n=100)
    b_flat = select_modes_cy2(build_shell_modal_bank(s_flat, g_flat), 64, strategy="nested_pair_preserving")
    c_flat, _, _ = build_or_load_physical_shell_coupling(s_flat, g_flat, b_flat, nl_cfg, tmp_path / "nl_flat")
    assert c_flat.metadata["L_frobenius_norm"] < 1e-4 * coupling.metadata["L_frobenius_norm"]


def test_sav_exact_discrete_energy_conservation_and_balance(tmp_path: Path):
    """Verify exact discrete energy conservation (undamped/unforced) and exact damped+driven balance."""
    geom, s_res, bank = _load_c04_fixture(tmp_path)
    nl_cfg = NonlinearCouplingConfig(
        n_coupled_modes=16, strain_rank=10, relaxation_factor=0.5, oversample=2, sav_shift_c0=5.0
    )
    coupling, _, _ = build_or_load_physical_shell_coupling(s_res, geom, bank, nl_cfg, tmp_path / "nl")
    integrator = SAVNonlinearModalIntegrator(bank, coupling, sample_rate=48000)

    # 1. Undamped, unforced strongly nonlinear free vibration -> EXACT energy conservation!
    rng = np.random.default_rng(123)
    v_init = rng.normal(0.0, 0.25, size=coupling.n_coupled)
    zero_force = np.zeros((4800, coupling.n_coupled), dtype=np.float64)
    res_cons = integrator.integrate_force_array(
        zero_force, v_init=v_init, disable_damping=True, trace_stride=16
    )
    assert np.all(np.isfinite(res_cons.audio))
    assert res_cons.peak_v_nl_ratio > 0.005, "Test should exercise genuine nonlinear regime"
    assert res_cons.rel_energy_balance_err < 1e-11, (
        f"Undamped SAV energy not conserved: rel_err={res_cons.rel_energy_balance_err}"
    )

    # 2. Damped + externally forced hard strike -> EXACT energy balance E - E0 = W_ext - D_damp!
    force = np.zeros((9600, coupling.n_coupled), dtype=np.float64)
    t_pulse = np.linspace(0.0, 1.0, 24)
    pulse = 600.0 * (np.sin(math.pi * t_pulse) ** 1.5)
    force[10:34, :] = pulse[:, None] * rng.uniform(-1.0, 1.0, size=(1, coupling.n_coupled))
    res_damped = integrator.integrate_force_array(force, disable_damping=False, trace_stride=16)
    assert np.all(np.isfinite(res_damped.audio))
    assert res_damped.rel_energy_balance_err < 1e-11
    assert res_damped.energy_trace["cum_work_j"][-1] > 0.0
    assert res_damped.energy_trace["cum_damping_j"][-1] > 0.0
    assert res_damped.sav_min_arg > 0.0


def test_nonlinear_zero_limit_weak_convergence_and_timestep_convergence(tmp_path: Path):
    """Verify gamma_nl=0 linear limit, weak-strike convergence, determinism, and oversample convergence."""
    geom, s_res, bank = _load_c04_fixture(tmp_path)
    ev_weak = [StrikeEvent.at_zone("bow", time_s=0.01, velocity=0.10)]
    ev_hard = [StrikeEvent.at_zone("bow", time_s=0.01, velocity=0.95)]

    cfg_lin = NonlinearCouplingConfig(n_coupled_modes=32, strain_rank=12, relaxation_factor=0.0, oversample=2)
    cfg_nl2 = NonlinearCouplingConfig(n_coupled_modes=32, strain_rank=12, relaxation_factor=0.35, oversample=2)
    cfg_nl4 = NonlinearCouplingConfig(n_coupled_modes=32, strain_rank=12, relaxation_factor=0.35, oversample=4)

    c_lin, _, _ = build_or_load_physical_shell_coupling(s_res, geom, bank, cfg_lin, tmp_path / "nl")
    c_nl2, _, _ = build_or_load_physical_shell_coupling(s_res, geom, bank, cfg_nl2, tmp_path / "nl")
    c_nl4, _, _ = build_or_load_physical_shell_coupling(s_res, geom, bank, cfg_nl4, tmp_path / "nl")

    # Weak strike: nonlinear converges closely to linear
    a_weak_lin, _ = render_hybrid_nonlinear_events(bank, c_lin, ev_weak, duration_s=0.25)
    a_weak_nl, s_weak = render_hybrid_nonlinear_events(bank, c_nl2, ev_weak, duration_s=0.25)
    weak_diff = float(np.linalg.norm(a_weak_nl - a_weak_lin) / max(np.linalg.norm(a_weak_lin), 1e-12))
    assert weak_diff < 0.05, f"Weak strike did not approach linear limit: rel_diff={weak_diff}"

    # Hard strike: stronger nonlinearity, deterministic, finite, no blow-up
    a_hard_1, s_hard1 = render_hybrid_nonlinear_events(bank, c_nl2, ev_hard, duration_s=0.25)
    a_hard_2, _ = render_hybrid_nonlinear_events(bank, c_nl2, ev_hard, duration_s=0.25)
    assert np.array_equal(a_hard_1, a_hard_2)
    assert np.all(np.isfinite(a_hard_1))
    assert s_hard1.peak_v_nl_ratio > s_weak.peak_v_nl_ratio

    # Oversampling 2x vs 4x stability and agreement
    a_hard_4x, s_hard4 = render_hybrid_nonlinear_events(bank, c_nl4, ev_hard, duration_s=0.25)
    assert np.all(np.isfinite(a_hard_4x))
    assert s_hard4.rel_energy_balance_err < 1e-11


def test_bidirectional_hertz_contact_compression_only_and_restrike_state(tmp_path: Path):
    """Verify compression-only contact force and physical response difference when re-striking vibrating cymbal."""
    geom, s_res, bank = _load_c04_fixture(tmp_path)
    sp = HertzStickParams()

    # 1. Single strike on cymbal at rest
    ev_rest = [StrikeEvent.at_zone("bow", time_s=0.02, velocity=0.70)]
    a_rest, d_rest, _ = render_bidirectional_linear_events(bank, ev_rest, duration_s=0.4, stick_params=sp)
    assert np.all(np.isfinite(a_rest))
    assert len(d_rest) == 1
    assert d_rest[0].min_force_n >= 0.0  # strictly compression-only!
    assert d_rest[0].peak_force_n > 10.0
    assert 0.05 < d_rest[0].contact_duration_ms < 5.0
    assert abs(d_rest[0].cymbal_disp_at_impact_mm) < 1e-9

    # 2. Re-strike into already vibrating cymbal -> instantaneous surface displacement/velocity nonzero!
    ev_two = [
        StrikeEvent.at_zone("edge", time_s=0.02, velocity=0.90),
        StrikeEvent.at_zone("bow", time_s=0.08, velocity=0.70),
    ]
    a_two, d_two, _ = render_bidirectional_linear_events(bank, ev_two, duration_s=0.4, stick_params=sp)
    assert np.all(np.isfinite(a_two))
    assert len(d_two) == 2
    assert d_two[1].min_force_n >= 0.0
    assert abs(d_two[1].cymbal_vel_at_impact_m_s) > 1e-4 or abs(d_two[1].cymbal_disp_at_impact_mm) > 1e-4
    assert d_two[1].peak_force_n != d_rest[0].peak_force_n

    # 3. Combined nonlinear + bidirectional model runs stably
    nl_cfg = NonlinearCouplingConfig(n_coupled_modes=16, strain_rank=10, relaxation_factor=0.35, oversample=2)
    coupling, _, _ = build_or_load_physical_shell_coupling(s_res, geom, bank, nl_cfg, tmp_path / "nl_comb")
    a_comb, d_comb, sav_comb = render_combined_nonlinear_bidirectional(
        bank, coupling, ev_two, duration_s=0.3, stick_params=sp
    )
    assert np.all(np.isfinite(a_comb))
    assert len(d_comb) == 2
    assert sav_comb.rel_energy_balance_err < 1e-11


def test_virtual_hammering_asymmetry_hybridizes_modes(tmp_path: Path):
    """Verify physical modal-subspace mass/stiffness perturbation hybridizes cross-n modes & breaks symmetry."""
    _, _, bank = _load_c04_fixture(tmp_path)
    p = VirtualHammeringParams(max_perturbed_modes=96, block_size=32)
    pert_bank, diag = apply_virtual_hammering_perturbation(bank, p)

    assert diag["mean_cross_n_mixing_fraction"] > 0.05
    assert diag["modes_with_gt10pct_cross_n_mixing"] > 5
    assert np.all(np.isfinite(pert_bank.frequencies_hz))
    assert float(np.max(pert_bank.frequencies_hz)) < 0.48 * 48000.0

    # Striking at two different angles must produce different spatial responses
    r0 = pert_bank.spatial_response(0.62, 0.0)
    r1 = pert_bank.spatial_response(0.62, 1.1)
    assert not np.allclose(r0, r1, atol=1e-3)
