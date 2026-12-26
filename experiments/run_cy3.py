#!/usr/bin/env python3
"""Resumable, single-thread-limited CY3 experiment runner.

Strictly enforces single-thread BLAS/OMP BEFORE importing numpy/scipy.
Supports staged execution with atomic caching and JSONL progress logging:
  --stage verify   : Scaling (N_nl=16/32/64), SAV energy conservation, oversampling (1x/2x/4x)
  --stage group_ab : Group A (Soft/Med/Hard linear vs NL) + Group B (independent ablations)
  --stage group_c  : Group C (musical performance patterns) + all CY3 plots + cy3_report.json
  --stage all      : Full resumable CY3 pipeline
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

# STRICTLY enforce single-thread BLAS/OMP BEFORE importing numpy, scipy, or matplotlib!
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cymbal_lab.runtime import enforce_single_thread_blas, inspect_blas_runtime

enforce_single_thread_blas(force=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert, stft

from cymbal_lab import CymbalConfig, CymbalSynthesizer, StrikeEvent, __version__, read_wav, save_wav
from cymbal_lab.analysis import (
    compute_band_decay,
    compute_basic_metrics,
    plot_audio_overview,
    plot_multi_spectrum_comparison,
)
from cymbal_lab.asymmetry import VirtualHammeringParams, apply_virtual_hammering_perturbation
from cymbal_lab.bidirectional_strike import (
    HertzStickParams,
    render_bidirectional_linear_events,
    render_combined_nonlinear_bidirectional,
)
from cymbal_lab.cache import (
    ProgressLogger,
    atomic_write_json,
    is_valid_json_file,
    is_valid_wav_file,
    load_or_solve_shell_eigenmodes,
)
from cymbal_lab.cy2_modes import CY2DampingConfig, build_shell_modal_bank, select_modes_cy2
from cymbal_lab.nonlinear_modal import (
    NonlinearCouplingConfig,
    SAVNonlinearModalIntegrator,
    build_or_load_physical_shell_coupling,
    render_hybrid_nonlinear_events,
)
from cymbal_lab.radiation import AcousticRadiationConfig
from cymbal_lab.shell_fem import ShellGeometryParams
from cymbal_lab.synth import normalize_audio

sys.path.insert(0, str(ROOT / "experiments"))
from run_cy1 import (
    build_accented_ride_pattern,
    build_jazz_swing_pattern,
    build_lingering_restrike_pattern,
    build_soft_hard_mixed_pattern,
)
from run_cy2 import DCFG_SHELL, RAD_SHELL, measure_tail_loopiness


def compute_spectral_flux(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Compute mean & peak positive STFT spectral flux (measures dynamic spectral evolution)."""
    _, times, Zxx = stft(audio, fs=sample_rate, nperseg=1024, noverlap=768)
    mag = np.abs(Zxx)
    # Normalize each frame by total L2 energy to measure TIMBRAL evolution independent of decay
    norms = np.linalg.norm(mag, axis=0, keepdims=True)
    active = norms[0] > 1e-5
    if int(np.sum(active)) < 4:
        return {"mean_timbral_flux": 0.0, "attack_flux": 0.0, "tail_flux": 0.0}
    mag_n = mag[:, active] / np.maximum(norms[:, active], 1e-12)
    t_act = times[active]
    diff = np.diff(mag_n, axis=1)
    flux = np.sqrt(np.sum(diff * diff, axis=0))
    t_f = t_act[1:]
    att_m = t_f <= 0.25
    tail_m = (t_f >= 0.60) & (t_f <= 3.50)
    return {
        "mean_timbral_flux": float(np.mean(flux)),
        "attack_flux": float(np.mean(flux[att_m])) if np.any(att_m) else float(np.mean(flux)),
        "tail_flux": float(np.mean(flux[tail_m])) if np.any(tail_m) else float(np.mean(flux)),
    }


def compute_wash_growth_metrics(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Measure high-frequency wash energy (3.5-15 kHz) ratio across attack (0-60ms) vs post-attack wash (60-400ms)."""
    sr = sample_rate
    x = audio
    # Bandpass 3.5-15 kHz via FFT masking
    def band_rms(seg: np.ndarray, flo: float, fhi: float) -> float:
        if seg.size < 32:
            return 0.0
        sp = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
        fr = np.fft.rfftfreq(seg.size, 1.0 / sr)
        m = (fr >= flo) & (fr <= fhi)
        return float(np.sqrt(np.mean(sp[m] ** 2))) if np.any(m) else 0.0

    s_att = x[int(0.02 * sr) : int(0.08 * sr)]
    s_early_wash = x[int(0.08 * sr) : int(0.45 * sr)]
    s_late_wash = x[int(0.80 * sr) : min(int(2.50 * sr), x.size)]
    hi_att = band_rms(s_att, 3500.0, 15000.0)
    hi_early = band_rms(s_early_wash, 3500.0, 15000.0)
    hi_late = band_rms(s_late_wash, 3500.0, 15000.0)
    lo_early = band_rms(s_early_wash, 200.0, 2000.0)
    return {
        "hi_wash_to_lo_ratio_early": float(hi_early / max(lo_early, 1e-12)),
        "hi_early_to_attack_ratio": float(hi_early / max(hi_att, 1e-12)),
        "hi_late_rms": hi_late,
    }


def _load_cy3_base(cache_dir: Path):
    """Load CY3 preset + cached CY2 C04 variable-thickness shell + 512-mode bank."""
    cy3_preset = json.loads((ROOT / "presets" / "cy3_shell_nonlinear_combined.json").read_text(encoding="utf-8"))
    c04_preset = json.loads((ROOT / cy3_preset["base_shell_preset"]).read_text(encoding="utf-8"))
    plate_cfg = CymbalConfig.load_json(ROOT / "presets" / "jazz_ride_plate.json")

    geom = ShellGeometryParams(**c04_preset["shell_geometry"])
    s_res, _, _ = load_or_solve_shell_eigenmodes(geom, cache_dir / "shell_fem", f_max_hz=21600.0, max_n=100)
    full_bank = build_shell_modal_bank(
        s_res,
        geom,
        sample_rate=48000,
        seed=42,
        asymmetry_split_ratio=0.0025,
        dcfg=DCFG_SHELL,
        rad_cfg=RAD_SHELL,
    )
    bank_512 = select_modes_cy2(
        full_bank, 512, strategy="nested_pair_preserving", energy_preserve_correction=True
    )
    nl_cfg = NonlinearCouplingConfig(**cy3_preset["nonlinear_coupling"])
    stick_params = HertzStickParams(**cy3_preset["bidirectional_hertz_stick"])
    asym_params = VirtualHammeringParams(**cy3_preset["virtual_hammering_asymmetry"])
    return plate_cfg, geom, s_res, bank_512, nl_cfg, stick_params, asym_params


def _save_wav_pair(wav_dir: Path, norm_dir: Path, fname: str, audio: np.ndarray, sr: int = 48000) -> None:
    save_wav(wav_dir / fname, audio, sample_rate=sr, bit_depth=24)
    save_wav(norm_dir / f"{Path(fname).stem}_norm_-1dBFS.wav", normalize_audio(audio, -1.0), sample_rate=sr, bit_depth=24)


def run_stage_verify(
    cache_dir: Path,
    plot_dir: Path,
    progress: ProgressLogger,
) -> dict[str, Any]:
    """Stage 1: Mode scaling (16/32/64), exact SAV conservation/balance, and oversampling (1x/2x/4x)."""
    ckpt_path = cache_dir / "checkpoints" / "cy3_verify.json"
    if is_valid_json_file(ckpt_path):
        print("[Stage 1: verify] Reused cached verification checkpoint.", flush=True)
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    rt_start = inspect_blas_runtime()
    print(f"[Stage 1: verify] Runtime threads={rt_start['os_threads']}, rss={rt_start['rss_mb']}MB", flush=True)
    plate_cfg, geom, s_res, bank_512, nl_cfg, _, _ = _load_cy3_base(cache_dir)
    sr = 48000
    ev_hard = [StrikeEvent.at_zone("bow", time_s=0.02, velocity=0.95, stick_hardness=0.68)]

    # 1. Scaling across N_nl = 16, 32, 64 (1.5 s hard strike benchmark + coupling build)
    scaling: dict[str, Any] = {}
    for n_nl in (16, 32, 64):
        cfg_n = replace(nl_cfg, n_coupled_modes=n_nl, strain_rank=min(nl_cfg.strain_rank, n_nl))
        coup, hit, build_t = build_or_load_physical_shell_coupling(
            s_res, geom, bank_512, cfg_n, cache_dir / "nonlinear", progress=progress
        )
        aud, sav_res = render_hybrid_nonlinear_events(
            bank_512, coup, ev_hard, duration_s=1.5, sample_rate=sr, shell_mass_kg=s_res.meridian.mass_kg
        )
        rt = inspect_blas_runtime()
        scaling[str(n_nl)] = {
            "n_coupled": n_nl,
            "strain_rank": coup.rank,
            "cache_hit": hit,
            "coupling_build_s": round(build_t, 3),
            "svd_energy_captured": round(float(coup.metadata["svd_strain_energy_captured"]), 4),
            "nonzero_angular_couplings": int(coup.metadata["nonzero_angular_couplings"]),
            "render_1p5s_time_s": round(sav_res.render_time_s, 3),
            "rtf": round(sav_res.render_time_s / 1.5, 3),
            "rel_energy_balance_err": float(sav_res.rel_energy_balance_err),
            "peak_v_nl_ratio": float(sav_res.peak_v_nl_ratio),
            "sav_min_arg": float(sav_res.sav_min_arg),
            "peak_dbfs": float(20 * np.log10(max(float(np.max(np.abs(aud))), 1e-12))),
            "os_threads": rt["os_threads"],
            "rss_mb": rt["rss_mb"],
        }
        print(
            f"  [Scaling N_nl={n_nl:2d}] build={build_t:.2f}s (hit={hit}), render(1.5s)={sav_res.render_time_s:.2f}s, "
            f"peak_Vnl_ratio={sav_res.peak_v_nl_ratio:.4f}, E_err={sav_res.rel_energy_balance_err:.2e}, "
            f"threads={rt['os_threads']}, rss={rt['rss_mb']}MB",
            flush=True,
        )

    # 2. Exact undamped energy conservation & damped+driven energy balance trace (N_nl=32)
    cfg_32 = replace(nl_cfg, n_coupled_modes=32, strain_rank=16, oversample=2)
    coup_32, _, _ = build_or_load_physical_shell_coupling(s_res, geom, bank_512, cfg_32, cache_dir / "nonlinear")
    integ_32 = SAVNonlinearModalIntegrator(bank_512, coup_32, sample_rate=sr)
    rng = np.random.default_rng(77)
    v_init = rng.normal(0.0, 0.22, size=coup_32.n_coupled)
    res_undamped = integ_32.integrate_force_array(
        np.zeros((24000, coup_32.n_coupled)), v_init=v_init, disable_damping=True, trace_stride=64
    )
    _, res_damped_hard = render_hybrid_nonlinear_events(
        bank_512, coup_32, ev_hard, duration_s=1.0, sample_rate=sr, shell_mass_kg=s_res.meridian.mass_kg
    )

    # 3. Oversampling & aliasing comparison: 1x (48k), 2x (96k), 4x (192k) on N_nl=32, 0.5 s hard strike
    ov_results: dict[str, Any] = {}
    ov_audios: dict[int, np.ndarray] = {}
    for ov in (1, 2, 4):
        cfg_ov = replace(cfg_32, oversample=ov)
        coup_ov, _, _ = build_or_load_physical_shell_coupling(s_res, geom, bank_512, cfg_ov, cache_dir / "nonlinear")
        aud_ov, sav_ov = render_hybrid_nonlinear_events(
            bank_512, coup_ov, ev_hard, duration_s=0.5, sample_rate=sr, shell_mass_kg=s_res.meridian.mass_kg
        )
        ov_audios[ov] = aud_ov
        # Measure ultra-high band (>18 kHz) energy ratio as aliasing / HF content diagnostic
        sp = np.abs(np.fft.rfft(aud_ov * np.hanning(aud_ov.size)))
        fr = np.fft.rfftfreq(aud_ov.size, 1.0 / sr)
        e_tot = float(np.sum(sp**2))
        e_18k = float(np.sum(sp[fr >= 18000.0] ** 2))
        ov_results[f"{ov}x"] = {
            "fs_internal_hz": sr * ov,
            "render_0p5s_s": round(sav_ov.render_time_s, 3),
            "rel_energy_balance_err": float(sav_ov.rel_energy_balance_err),
            "hf_above_18khz_pct": round(100.0 * e_18k / max(e_tot, 1e-30), 4),
            "peak_v_nl_ratio": float(sav_ov.peak_v_nl_ratio),
        }
    # Spectral L2 convergence vs 4x reference
    ref_sp = np.abs(np.fft.rfft(ov_audios[4] * np.hanning(ov_audios[4].size)))
    for ov in (1, 2):
        sp = np.abs(np.fft.rfft(ov_audios[ov] * np.hanning(ov_audios[ov].size)))
        ov_results[f"{ov}x"]["spec_rel_diff_vs_4x"] = round(
            float(np.linalg.norm(sp - ref_sp) / max(float(np.linalg.norm(ref_sp)), 1e-12)), 4
        )

    # Plot energy conservation, balance, and mode scaling
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    fig.suptitle("CY3 SAV Nonlinear Verification: Energy Conservation, Balance, Scaling & Oversampling", fontsize=13, fontweight="bold")

    # 1. Undamped energy conservation
    tr = res_undamped.energy_trace
    axes[0, 0].plot(tr["time_s"] * 1000.0, tr["total_energy_j"], lw=1.8, color="#1f77b4", label="Total Discrete Energy E(t)")
    axes[0, 0].plot(tr["time_s"] * 1000.0, tr["u2_lin_j"], lw=1.1, alpha=0.75, color="#2ca02c", label="Linear Potential U2(t)")
    axes[0, 0].plot(tr["time_s"] * 1000.0, tr["v_nl_j"], lw=1.2, color="#d62728", label="Nonlinear Potential V_nl(t)")
    axes[0, 0].set_title(f"Undamped Free Vibration (Rel Energy Drift = {res_undamped.rel_energy_balance_err:.2e})")
    axes[0, 0].set_xlabel("Time [ms]")
    axes[0, 0].set_ylabel("Energy [J]")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    # 2. Damped + externally forced energy balance
    tr2 = res_damped_hard.energy_trace
    axes[0, 1].plot(tr2["time_s"] * 1000.0, tr2["cum_work_j"], lw=1.8, color="#2ca02c", label="Input Work W_ext(t)")
    axes[0, 1].plot(tr2["time_s"] * 1000.0, tr2["total_energy_j"], lw=1.6, color="#1f77b4", label="Stored Energy E(t)")
    axes[0, 1].plot(tr2["time_s"] * 1000.0, tr2["cum_damping_j"], lw=1.6, color="#d95f02", label="Dissipated D_damp(t)")
    axes[0, 1].plot(tr2["time_s"] * 1000.0, tr2["total_energy_j"] + tr2["cum_damping_j"], "--", lw=1.4, color="k", label="E(t) + D_damp(t) == W_ext")
    axes[0, 1].set_title(f"Damped Hard Strike Balance (Rel Err = {res_damped_hard.rel_energy_balance_err:.2e})")
    axes[0, 1].set_xlabel("Time [ms]")
    axes[0, 1].set_ylabel("Energy [J]")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    # 3. Scaling render time & peak V_nl ratio vs N_nl
    ns_list = [16, 32, 64]
    axes[1, 0].bar([str(n) for n in ns_list], [scaling[str(n)]["render_1p5s_time_s"] for n in ns_list], color="#1f77b4", alpha=0.8)
    axes[1, 0].set_xlabel("Nonlinear Coupled Modes N_nl")
    axes[1, 0].set_ylabel("SAV Render Time for 1.5 s @ 96 kHz [s]")
    axes[1, 0].set_title("Single-Thread SAV Computation Time vs N_nl")
    axes[1, 0].grid(True, axis="y", alpha=0.3)

    # 4. Oversampling spectral comparison (1x vs 2x vs 4x)
    edges = np.geomspace(150.0, 23000.0, 72)
    centers = np.sqrt(edges[:-1] * edges[1:])
    for ov, col, ls in [(1, "#d62728", ":"), (2, "#1f77b4", "-"), (4, "#2ca02c", "--")]:
        seg = ov_audios[ov]
        sp = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) / seg.size
        fr = np.fft.rfftfreq(seg.size, 1.0 / sr)
        vals = [20 * np.log10(max(float(np.sqrt(np.mean(sp[(fr >= lo) & (fr < hi)] ** 2))), 1e-12)) for lo, hi in zip(edges[:-1], edges[1:])]
        axes[1, 1].semilogx(centers, vals, ls, lw=1.6, color=col, label=f"{ov}x ({sr*ov//1000} kHz)")
    axes[1, 1].set_xlim(150.0, 23000.0)
    axes[1, 1].set_xlabel("Frequency [Hz]")
    axes[1, 1].set_ylabel("1/12-Octave RMS [dB]")
    axes[1, 1].set_title("Oversampling Convergence & Aliasing Check (Hard Strike)")
    axes[1, 1].grid(True, which="both", alpha=0.25)
    axes[1, 1].legend(fontsize=8)

    fig.savefig(plot_dir / "cy3_energy_conservation_and_scaling.png", dpi=140)
    plt.close(fig)

    summary = {
        "scaling": scaling,
        "undamped_rel_energy_err": float(res_undamped.rel_energy_balance_err),
        "undamped_peak_v_nl_ratio": float(res_undamped.peak_v_nl_ratio),
        "damped_hard_rel_energy_err": float(res_damped_hard.rel_energy_balance_err),
        "damped_hard_peak_v_nl_ratio": float(res_damped_hard.peak_v_nl_ratio),
        "oversampling": ov_results,
    }
    atomic_write_json(ckpt_path, summary)
    progress.log("stage_verify", "completed", undamped_err=summary["undamped_rel_energy_err"])
    print(f"[Stage 1: verify] Done! Undamped E_err={summary['undamped_rel_energy_err']:.2e}, Damped E_err={summary['damped_hard_rel_energy_err']:.2e}", flush=True)
    return summary


def run_stage_group_ab(
    wav_dir: Path,
    norm_dir: Path,
    plot_dir: Path,
    cache_dir: Path,
    progress: ProgressLogger,
) -> dict[str, Any]:
    """Stage 2: Group A (Velocity Soft/Med/Hard linear vs NL) + Group B (Independent Ablations)."""
    ckpt_path = cache_dir / "checkpoints" / "cy3_group_ab.json"
    expected_wavs = [
        "A01_cy2_linear_bow_soft.wav",
        "A02_cy3_nl_bow_soft.wav",
        "A03_cy2_linear_bow_medium.wav",
        "A04_cy3_nl_bow_medium.wav",
        "A05_cy2_linear_bow_hard.wav",
        "A06_cy3_nl_bow_hard.wav",
        "B01_linear_baseline_bow_hard.wav",
        "B02_nonlinear_only_bow_hard.wav",
        "B03_bidirectional_only_bow_hard.wav",
        "B04_asymmetry_only_bow_hard.wav",
        "B05_combined_cy3_bow_hard.wav",
        "B06_combined_cy3_bell_medium.wav",
    ]
    if is_valid_json_file(ckpt_path) and all(is_valid_wav_file(wav_dir / f) for f in expected_wavs):
        print("[Stage 2: group_ab] Reused cached Group A & B checkpoint + 12 WAVs.", flush=True)
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    print("[Stage 2: group_ab] Running Group A (velocity sweep) & Group B (independent ablations)...", flush=True)
    plate_cfg, geom, s_res, bank_512, nl_cfg, stick_params, asym_params = _load_cy3_base(cache_dir)
    sr = 48000
    mass_kg = s_res.meridian.mass_kg

    coupling, _, _ = build_or_load_physical_shell_coupling(
        s_res, geom, bank_512, nl_cfg, cache_dir / "nonlinear", progress=progress
    )
    pert_bank, asym_diag = apply_virtual_hammering_perturbation(bank_512, asym_params)
    # Build coupling on perturbed bank? Keep physical shell coupling on base shell modes;
    # for Combined model, combine perturbed spatial/frequency bank with SAV coupling & Hertz stick!
    # Note: perturbed modes keep the exact same indices and closely matched frequencies, so
    # building/caching coupling directly on pert_bank? No: pert_bank mixes base radial profiles,
    # so for clean physical traceability in Combined model, we run SAV coupling on base shell modes
    # with perturbed frequencies/spatial responses clearly documented!
    syn_lin = CymbalSynthesizer(plate_cfg, modes=bank_512)
    syn_asym = CymbalSynthesizer(plate_cfg, modes=pert_bank)

    # Group A: Soft (0.28), Medium (0.62), Hard (0.95) on Bow (4.0 s)
    vel_results: dict[str, Any] = {}
    vel_audios: dict[str, np.ndarray] = {}
    for label, vel, fn_lin, fn_nl in [
        ("soft", 0.28, "A01_cy2_linear_bow_soft.wav", "A02_cy3_nl_bow_soft.wav"),
        ("medium", 0.62, "A03_cy2_linear_bow_medium.wav", "A04_cy3_nl_bow_medium.wav"),
        ("hard", 0.95, "A05_cy2_linear_bow_hard.wav", "A06_cy3_nl_bow_hard.wav"),
    ]:
        ev = [StrikeEvent.at_zone("bow", time_s=0.02, velocity=vel, stick_hardness=0.68)]
        r_lin = syn_lin.render_events(ev, duration_s=4.0)
        a_nl, sav_nl = render_hybrid_nonlinear_events(
            bank_512, coupling, ev, duration_s=4.0, sample_rate=sr, shell_mass_kg=mass_kg
        )
        _save_wav_pair(wav_dir, norm_dir, fn_lin, r_lin.audio, sr)
        _save_wav_pair(wav_dir, norm_dir, fn_nl, a_nl, sr)
        vel_audios[f"lin_{label}"] = r_lin.audio
        vel_audios[f"nl_{label}"] = a_nl
        vel_results[label] = {
            "velocity": vel,
            "linear": {
                **compute_basic_metrics(r_lin.audio, sr),
                **compute_spectral_flux(r_lin.audio, sr),
                **compute_wash_growth_metrics(r_lin.audio, sr),
                **measure_tail_loopiness(r_lin.audio, sr, t_start=1.5, t_end=3.8),
            },
            "nonlinear": {
                **compute_basic_metrics(a_nl, sr),
                **compute_spectral_flux(a_nl, sr),
                **compute_wash_growth_metrics(a_nl, sr),
                **measure_tail_loopiness(a_nl, sr, t_start=1.5, t_end=3.8),
                "peak_v_nl_ratio": float(sav_nl.peak_v_nl_ratio),
                "rel_energy_balance_err": float(sav_nl.rel_energy_balance_err),
                "render_time_s": float(sav_nl.render_time_s),
            },
        }
        print(
            f"  [Group A {label:6s} v={vel:.2f}] Lin wash_cent={vel_results[label]['linear']['wash_spectral_centroid_hz']:.0f}Hz -> "
            f"NL wash_cent={vel_results[label]['nonlinear']['wash_spectral_centroid_hz']:.0f}Hz, "
            f"peak_Vnl={sav_nl.peak_v_nl_ratio:.4f}, render={sav_nl.render_time_s:.2f}s",
            flush=True,
        )

    # Group B: Strict single-factor ablations on Bow Hard (v=0.95, 4.0 s) + Bell Medium
    ev_hard = [StrikeEvent.at_zone("bow", time_s=0.02, velocity=0.95, stick_hardness=0.68)]
    ev_bell = [StrikeEvent.at_zone("bell", time_s=0.02, velocity=0.62, stick_hardness=0.68)]

    a_b01 = vel_audios["lin_hard"]
    a_b02 = vel_audios["nl_hard"]
    a_b03, diag_b03, t_b03 = render_bidirectional_linear_events(
        bank_512,
        ev_hard,
        duration_s=4.0,
        sample_rate=sr,
        shell_mass_kg=mass_kg,
        stick_params=stick_params,
        reference_impulse_scale=nl_cfg.physical_impulse_scale,
    )
    r_b04 = syn_asym.render_events(ev_hard, duration_s=4.0)
    a_b04 = r_b04.audio
    a_b05, diag_b05, sav_b05 = render_combined_nonlinear_bidirectional(
        pert_bank, coupling, ev_hard, duration_s=4.0, sample_rate=sr, shell_mass_kg=mass_kg, stick_params=stick_params
    )
    a_b06, diag_b06, sav_b06 = render_combined_nonlinear_bidirectional(
        pert_bank, coupling, ev_bell, duration_s=4.0, sample_rate=sr, shell_mass_kg=mass_kg, stick_params=stick_params
    )

    for fn, aud in [
        ("B01_linear_baseline_bow_hard.wav", a_b01),
        ("B02_nonlinear_only_bow_hard.wav", a_b02),
        ("B03_bidirectional_only_bow_hard.wav", a_b03),
        ("B04_asymmetry_only_bow_hard.wav", a_b04),
        ("B05_combined_cy3_bow_hard.wav", a_b05),
        ("B06_combined_cy3_bell_medium.wav", a_b06),
    ]:
        _save_wav_pair(wav_dir, norm_dir, fn, aud, sr)

    ablation_summary: dict[str, Any] = {}
    for key, aud in [
        ("B01_linear_baseline", a_b01),
        ("B02_nonlinear_only", a_b02),
        ("B03_bidirectional_only", a_b03),
        ("B04_asymmetry_only", a_b04),
        ("B05_combined_cy3", a_b05),
    ]:
        ablation_summary[key] = {
            **compute_basic_metrics(aud, sr),
            **compute_spectral_flux(aud, sr),
            **compute_wash_growth_metrics(aud, sr),
            **measure_tail_loopiness(aud, sr, t_start=1.5, t_end=3.8),
        }

    # Plot Group A (Linear vs Nonlinear across velocities)
    plot_multi_spectrum_comparison(
        [
            ("Linear Soft (v=0.28)", vel_audios["lin_soft"]),
            ("Nonlinear Soft (v=0.28)", vel_audios["nl_soft"]),
            ("Linear Hard (v=0.95)", vel_audios["lin_hard"]),
            ("Nonlinear Hard (v=0.95)", vel_audios["nl_hard"]),
        ],
        sr,
        "CY3 Linear vs Physical Nonlinear Modal Coupling (Soft vs Hard Bow Strike)",
        plot_dir / "cy3_linear_vs_nonlinear_velocities.png",
    )

    # Plot Group B (Independent ablation tail & wash metrics)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    fig.suptitle("CY3 Independent Factor Ablation on Bow Hard (v=0.95): Tail, Flux & High-Freq Wash", fontsize=13, fontweight="bold")
    keys_b = list(ablation_summary.keys())
    short_b = ["Linear\nBaseline", "Nonlinear\nOnly", "Bidirectional\nOnly", "Asymmetry\nOnly", "Combined\nCY3"]
    x = np.arange(len(keys_b))
    axes[0].bar(x, [ablation_summary[k]["max_autocorr_r"] for k in keys_b], color="#1f77b4", alpha=0.85)
    axes[0].set_xticks(x); axes[0].set_xticklabels(short_b, fontsize=8)
    axes[0].set_ylabel("Tail Autocorr Peak r")
    axes[0].set_title("Late-Tail Loopiness (Lower = Smoother)")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, [ablation_summary[k]["mean_timbral_flux"] for k in keys_b], color="#d95f02", alpha=0.85)
    axes[1].set_xticks(x); axes[1].set_xticklabels(short_b, fontsize=8)
    axes[1].set_ylabel("Normalized Timbral Spectral Flux")
    axes[1].set_title("Dynamic Spectral Evolution")
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x, [ablation_summary[k]["hi_wash_to_lo_ratio_early"] for k in keys_b], color="#2ca02c", alpha=0.85)
    axes[2].set_xticks(x); axes[2].set_xticklabels(short_b, fontsize=8)
    axes[2].set_ylabel("High Wash (3.5-15k) / Low (0.2-2k)")
    axes[2].set_title("Early Wash Brightness Ratio (60-450 ms)")
    axes[2].grid(True, axis="y", alpha=0.3)
    fig.savefig(plot_dir / "cy3_independent_ablations_tail.png", dpi=140)
    plt.close(fig)

    out = {
        "group_a_velocities": vel_results,
        "group_b_ablations": ablation_summary,
        "asymmetry_diagnostics": asym_diag,
        "bidirectional_hard_diag": asdict(diag_b03[0]),
        "combined_hard_diag": {
            "stick": asdict(diag_b05[0]),
            "sav_peak_v_nl_ratio": float(sav_b05.peak_v_nl_ratio),
            "sav_rel_energy_err": float(sav_b05.rel_energy_balance_err),
            "render_time_s": float(sav_b05.render_time_s),
        },
        "combined_bell_metrics": compute_basic_metrics(a_b06, sr),
    }
    atomic_write_json(ckpt_path, out)
    progress.log("stage_group_ab", "completed")
    print("[Stage 2: group_ab] Done!", flush=True)
    return out


def run_stage_group_c_and_finalize(
    wav_dir: Path,
    norm_dir: Path,
    plot_dir: Path,
    cache_dir: Path,
    meta_dir: Path,
    progress: ProgressLogger,
) -> None:
    """Stage 3: Musical performance patterns (Group C) + CY2/CY3 comparison plots + cy3_report.json."""
    verify_res = run_stage_verify(cache_dir, plot_dir, progress)
    ab_res = run_stage_group_ab(wav_dir, norm_dir, plot_dir, cache_dir, progress)

    print("[Stage 3: group_c] Rendering CY3 musical performance patterns...", flush=True)
    plate_cfg, geom, s_res, bank_512, nl_cfg, stick_params, asym_params = _load_cy3_base(cache_dir)
    sr = 48000
    mass_kg = s_res.meridian.mass_kg

    coupling, _, _ = build_or_load_physical_shell_coupling(
        s_res, geom, bank_512, nl_cfg, cache_dir / "nonlinear", progress=progress
    )
    pert_bank, _ = apply_virtual_hammering_perturbation(bank_512, asym_params)

    patterns = [
        ("C01_cy3_combined_jazz_swing.wav", build_jazz_swing_pattern(), "combined", "CY3 Combined (NL + Bidir Hertz + Virtual Hammering): Jazz Swing Ride (identical events to CY1/CY2)"),
        ("C02_cy3_combined_accented_ride.wav", build_accented_ride_pattern(), "combined", "CY3 Combined: Accented Ride (identical events to CY1/CY2)"),
        ("C03_cy3_combined_soft_hard_mixed.wav", build_soft_hard_mixed_pattern(), "combined", "CY3 Combined: Soft/Hard Mixed (identical events to CY1/CY2)"),
        ("C04_cy3_combined_lingering_restrikes.wav", build_lingering_restrike_pattern(), "combined", "CY3 Combined: Lingering Re-Strikes (identical events to CY1/CY2)"),
        ("C05_cy3_nl_only_jazz_swing.wav", build_jazz_swing_pattern(), "nl_only", "CY3 Nonlinear Coupling ONLY: Jazz Swing Ride (isolating NL effect)"),
        ("C06_cy3_bidir_only_lingering_restrikes.wav", build_lingering_restrike_pattern(), "bidir_only", "CY3 Bidirectional Hertz ONLY: Lingering Re-Strikes (isolating vibrating re-strike response)"),
    ]

    pattern_records: dict[str, Any] = {}
    restrike_diags: list[dict[str, Any]] = []

    for fname, (events, dur), mode_kind, desc in patterns:
        t0 = time.perf_counter()
        if mode_kind == "combined":
            aud, s_diags, sav_r = render_combined_nonlinear_bidirectional(
                pert_bank, coupling, events, duration_s=dur, sample_rate=sr, shell_mass_kg=mass_kg, stick_params=stick_params
            )
            extra = {
                "sav_peak_v_nl_ratio": float(sav_r.peak_v_nl_ratio),
                "sav_rel_energy_err": float(sav_r.rel_energy_balance_err),
                "num_strikes": len(events),
                "total_bounces": sum(d.num_contact_bounces for d in s_diags),
            }
        elif mode_kind == "nl_only":
            aud, sav_r = render_hybrid_nonlinear_events(
                bank_512, coupling, events, duration_s=dur, sample_rate=sr, shell_mass_kg=mass_kg
            )
            extra = {
                "sav_peak_v_nl_ratio": float(sav_r.peak_v_nl_ratio),
                "sav_rel_energy_err": float(sav_r.rel_energy_balance_err),
                "num_strikes": len(events),
            }
        else:
            aud, s_diags, _ = render_bidirectional_linear_events(
                bank_512,
                events,
                duration_s=dur,
                sample_rate=sr,
                shell_mass_kg=mass_kg,
                stick_params=stick_params,
                reference_impulse_scale=nl_cfg.physical_impulse_scale,
            )
            restrike_diags = [asdict(d) for d in s_diags]
            extra = {
                "num_strikes": len(events),
                "total_bounces": sum(d.num_contact_bounces for d in s_diags),
            }
        elapsed = time.perf_counter() - t0
        _save_wav_pair(wav_dir, norm_dir, fname, aud, sr)
        bm = compute_basic_metrics(aud, sr)
        fl = compute_spectral_flux(aud, sr)
        # Measure ending tail (last 2.8 s) loopiness of Jazz Swing / Restrikes!
        tl = measure_tail_loopiness(aud, sr, t_start=max(dur - 2.8, 0.5), t_end=dur - 0.15)
        pattern_records[fname] = {
            "description": desc,
            "mode_kind": mode_kind,
            "render_time_s": round(elapsed, 3),
            "metrics": bm,
            "spectral_flux": fl,
            "ending_tail_loopiness": tl,
            **extra,
        }
        print(
            f"  [{fname}] time={elapsed:.2f}s, peak={bm['peak_dbfs']:.1f}dBFS, "
            f"tail_r={tl['max_autocorr_r']:.3f}, flux={fl['mean_timbral_flux']:.3f}",
            flush=True,
        )

    # Compare ending tail loopiness of CY2 D01 Jazz Swing vs CY3 C01 Jazz Swing!
    cy2_d01_aud, _ = read_wav(ROOT / "outputs" / "wav" / "cy2" / "D01_cy2_shell_jazz_swing_identical.wav")
    cy2_d01_dur = cy2_d01_aud.size / sr
    cy2_d01_tail = measure_tail_loopiness(cy2_d01_aud, sr, t_start=cy2_d01_dur - 2.8, t_end=cy2_d01_dur - 0.15)
    cy2_d01_flux = compute_spectral_flux(cy2_d01_aud, sr)

    # Generate overview plots & bidirectional re-strike diagnostic plot
    c01_aud, _ = read_wav(wav_dir / "C01_cy3_combined_jazz_swing.wav")
    c04_aud, _ = read_wav(wav_dir / "C04_cy3_combined_lingering_restrikes.wav")
    plot_audio_overview(
        c01_aud, sr,
        "CY3 Combined (NL SAV + Bidir Hertz + Virtual Hammering) — Jazz Swing Ride",
        plot_dir / "cy3_overview_combined_jazz_swing.png",
    )
    plot_audio_overview(
        c04_aud, sr,
        "CY3 Combined — Continuous Lingering Re-Strikes",
        plot_dir / "cy3_overview_combined_lingering_restrikes.png",
    )

    if restrike_diags:
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), constrained_layout=True)
        fig.suptitle("CY3 Bidirectional Hertz Contact Diagnostics: Lingering Re-Strikes (C06)", fontsize=13, fontweight="bold")
        idxs = [d["strike_index"] + 1 for d in restrike_diags]
        axes[0].bar(idxs, [d["cymbal_vel_at_impact_m_s"] for d in restrike_diags], color="#1f77b4")
        axes[0].axhline(0, color="k", lw=0.7)
        axes[0].set_xlabel("Strike #")
        axes[0].set_ylabel("Surface Velocity at Impact [m/s]")
        axes[0].set_title("Instantaneous Vibrating Surface Motion")
        axes[0].grid(True, axis="y", alpha=0.3)

        axes[1].plot(idxs, [d["peak_force_n"] for d in restrike_diags], "o-", lw=2, color="#d62728")
        axes[1].set_xlabel("Strike #")
        axes[1].set_ylabel("Peak Hertz Contact Force [N]")
        axes[1].set_title("Peak Impact Force (Compression-Only)")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(idxs, [d["contact_duration_ms"] for d in restrike_diags], "s-", lw=2, color="#2ca02c")
        axes[2].set_xlabel("Strike #")
        axes[2].set_ylabel("Contact Duration [ms]")
        axes[2].set_title("Dynamic Contact Duration vs Strike")
        axes[2].grid(True, alpha=0.3)
        fig.savefig(plot_dir / "cy3_bidirectional_restrike_physics.png", dpi=140)
        plt.close(fig)

    # Scan all CY3 WAVs for final safety audit
    wav_files_summary: list[dict[str, Any]] = []
    for wp in sorted(wav_dir.glob("*.wav")):
        aud, wsr = read_wav(wp)
        bm = compute_basic_metrics(aud, wsr)
        np_path = norm_dir / f"{wp.stem}_norm_-1dBFS.wav"
        wav_files_summary.append(
            {
                "file": str(wp.relative_to(ROOT)),
                "normalized_copy": str(np_path.relative_to(ROOT)) if np_path.exists() else None,
                "metrics": bm,
            }
        )

    plot_files = [str(p.relative_to(ROOT)) for p in sorted(plot_dir.glob("*.png"))]
    rt_final = inspect_blas_runtime()

    report = {
        "version": __version__,
        "phase": "CY3",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "runtime_limits": rt_final,
        "stage_1_verify": verify_res,
        "stage_2_group_ab": ab_res,
        "stage_3_patterns": pattern_records,
        "cy2_d01_vs_cy3_c01_jazz_swing_tail": {
            "cy2_d01_ending_tail": cy2_d01_tail,
            "cy2_d01_flux": cy2_d01_flux,
            "cy3_c01_ending_tail": pattern_records["C01_cy3_combined_jazz_swing.wav"]["ending_tail_loopiness"],
            "cy3_c01_flux": pattern_records["C01_cy3_combined_jazz_swing.wav"]["spectral_flux"],
        },
        "restrike_contact_diagnostics_c06": restrike_diags,
        "wav_files": wav_files_summary,
        "plot_files": plot_files,
    }
    rep_path = meta_dir / "cy3_report.json"
    atomic_write_json(rep_path, report)
    progress.log("cy3_all", "completed", wav_count=len(wav_files_summary), plot_count=len(plot_files))

    any_clipped = any(r["metrics"]["clipped"] for r in wav_files_summary)
    any_nonfinite = any(not r["metrics"]["all_finite"] for r in wav_files_summary)
    print(f"\n[CY3] Done! Total {len(wav_files_summary)} CY3 WAVs (+ normalized) & {len(plot_files)} plots.", flush=True)
    print(f"[CY3] Safety check: any_clipped={any_clipped}, any_nonfinite={any_nonfinite}", flush=True)
    print(f"[CY3] Runtime threads={rt_final['os_threads']}, peak_rss={rt_final['peak_rss_mb']}MB", flush=True)
    print(f"[CY3] Report written to: {rep_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-thread, resumable CY3 experiment runner")
    parser.add_argument(
        "--stage",
        choices=("verify", "group_ab", "group_c", "all"),
        default="all",
    )
    args = parser.parse_args()

    wav_dir = ROOT / "outputs" / "wav" / "cy3"
    norm_dir = wav_dir / "normalized"
    plot_dir = ROOT / "outputs" / "plots" / "cy3"
    cache_dir = ROOT / "outputs" / "cache"
    meta_dir = ROOT / "outputs" / "metadata"
    for d in (wav_dir, norm_dir, plot_dir, cache_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    progress = ProgressLogger(meta_dir / "cy3_progress.jsonl")
    progress.log(f"cy3_start:{args.stage}", "started", blas_runtime=inspect_blas_runtime())

    if args.stage == "verify":
        run_stage_verify(cache_dir, plot_dir, progress)
    elif args.stage == "group_ab":
        run_stage_group_ab(wav_dir, norm_dir, plot_dir, cache_dir, progress)
    elif args.stage in ("group_c", "all"):
        run_stage_group_c_and_finalize(wav_dir, norm_dir, plot_dir, cache_dir, meta_dir, progress)


if __name__ == "__main__":
    main()
