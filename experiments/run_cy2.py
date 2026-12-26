#!/usr/bin/env python3
"""Resumable, single-thread-limited CY2 experiment runner.

Supports staged execution with atomic FEM/checkpoint caching and progress logging:
  --stage small    : Small-scale Shell FEM smoke check (f_max=3000 Hz, Ne=24) + BLAS thread check
  --stage c01      : One full-scale Shell FEM solve (C01_flat_plate, f_max=21600 Hz, Ne=48)
  --stage group_c  : Remaining Group C geometries (C02, C03, C04) + mesh convergence (Ne=16..64)
  --stage group_d  : Group A/B reuse/check + Group D patterns + all plots + cy2_report.json
  --stage all      : Full resumable pipeline (skips any already-completed valid steps/caches)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import sys
import time
from dataclasses import replace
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
from scipy.signal import hilbert

from cymbal_lab import CymbalConfig, CymbalSynthesizer, StrikeEvent, __version__, read_wav, save_wav
from cymbal_lab.analysis import (
    compute_basic_metrics,
    plot_audio_overview,
    plot_band_decay_comparison,
    plot_multi_spectrum_comparison,
)
from cymbal_lab.cache import (
    ProgressLogger,
    atomic_write_json,
    is_valid_json_file,
    is_valid_png_file,
    is_valid_wav_file,
    load_or_solve_shell_eigenmodes,
)
from cymbal_lab.cy2_modes import (
    CY2DampingConfig,
    build_full_physical_plate_pool,
    build_shell_modal_bank,
    compute_cy2_damping,
    select_modes_cy2,
)
from cymbal_lab.radiation import AcousticRadiationConfig, apply_radiation_model
from cymbal_lab.shell_fem import ShellGeometryParams
from cymbal_lab.synth import normalize_audio

sys.path.insert(0, str(ROOT / "experiments"))
from run_cy1 import (
    build_accented_ride_pattern,
    build_jazz_swing_pattern,
    build_lingering_restrike_pattern,
    build_soft_hard_mixed_pattern,
)

SHELL_PRESET_SPECS = [
    ("C01_flat_plate", "cy2_shell_flat_plate.json"),
    ("C02_curved_shell", "cy2_shell_curved.json"),
    ("C03_bell_shell", "cy2_shell_bell.json"),
    ("C04_var_thick_shell", "cy2_shell_variable_thickness.json"),
]

DCFG_SHELL = CY2DampingConfig(
    variant="band_distribution",
    base_decay_rate=0.90,
    freq_decay_slope=0.50,
    freq_decay_exponent=0.92,
    ref_freq_hz=1000.0,
    mode_decay_variation=0.06,
    low_freq_mount_boost=1.10,
    max_variation_sigma=0.25,
)

RAD_SHELL = AcousticRadiationConfig(
    model="rayleigh_unbaffled",
    observer_elevation_deg=38.0,
    unbaffled_ka_cutoff=1.8,
    high_freq_rolloff_hz=16500.0,
)


def build_humanized_jazz_swing_pattern(
    bpm: float = 138.0, bars: int = 2, seed: int = 2026
) -> tuple[list[StrikeEvent], float]:
    """Jazz swing ride with small deterministic strike position/angle/velocity micro-variations."""
    base_events, dur = build_jazz_swing_pattern(bpm=bpm, bars=bars)
    rng = np.random.default_rng(seed)
    out: list[StrikeEvent] = []
    for ev in base_events:
        r_new = float(np.clip(ev.radius_norm + rng.uniform(-0.045, 0.045), 0.12, 0.98))
        ang_new = float(ev.angle_rad + rng.uniform(-0.30, 0.30))
        vel_new = float(np.clip(ev.velocity * rng.uniform(0.92, 1.08), 0.15, 0.98))
        t_new = max(0.01, ev.time_s + float(rng.uniform(-0.004, 0.004)))
        out.append(
            StrikeEvent(
                time_s=t_new,
                radius_norm=r_new,
                angle_rad=ang_new,
                velocity=vel_new,
                stick_hardness=float(np.clip(ev.stick_hardness + rng.uniform(-0.04, 0.04), 0.2, 0.95)),
                position_name=ev.position_name,
            )
        )
    return out, dur


def measure_tail_loopiness(
    audio: np.ndarray, sample_rate: int, t_start: float = 1.5, t_end: float = 4.2
) -> dict[str, float]:
    """Measure late-tail envelope modulation depth and periodic autocorrelation."""
    i0 = min(int(t_start * sample_rate), audio.size - 1)
    i1 = min(int(t_end * sample_rate), audio.size)
    tail = audio[i0:i1]
    if tail.size < 2048 or float(np.max(np.abs(tail))) < 1e-10:
        return {"mod_rms_pct": 0.0, "p95_p5_db": 0.0, "max_autocorr_r": 0.0, "max_autocorr_lag_ms": 0.0}

    env_raw = np.abs(hilbert(tail))
    decim = 240
    n_env = (env_raw.size // decim) * decim
    env_ds = env_raw[:n_env].reshape(-1, decim).mean(axis=1)
    fs_env = sample_rate / decim
    t_env = np.arange(env_ds.size, dtype=np.float64) / fs_env

    slope, intercept = np.polyfit(t_env, np.log(np.maximum(env_ds, 1e-12)), 1)
    trend = np.exp(slope * t_env + intercept)
    rel = (env_ds / np.maximum(trend, 1e-12)) - 1.0

    mod_rms = float(np.sqrt(np.mean(rel * rel))) * 100.0
    p95_p5 = float(
        20.0
        * np.log10(
            max(float(np.percentile(env_ds / trend, 95)), 1e-6)
            / max(float(np.percentile(env_ds / trend, 5)), 1e-6)
        )
    )
    z = rel - np.mean(rel)
    ac = np.correlate(z, z, mode="full")[z.size - 1 :]
    ac = ac / max(float(ac[0]), 1e-15)
    lags = np.arange(ac.size, dtype=np.float64) / fs_env
    mask = (lags >= 0.04) & (lags <= 1.2)
    idx = int(np.argmax(ac[mask]))
    return {
        "mod_rms_pct": mod_rms,
        "p95_p5_db": p95_p5,
        "max_autocorr_r": float(ac[mask][idx]),
        "max_autocorr_lag_ms": float(lags[mask][idx] * 1000.0),
    }


def _load_shell_geom(preset_name: str) -> ShellGeometryParams:
    p_data = json.loads((ROOT / "presets" / preset_name).read_text(encoding="utf-8"))
    return ShellGeometryParams(**p_data["shell_geometry"])


def _save_wav_pair(
    wav_dir: Path,
    norm_dir: Path,
    fname: str,
    audio: np.ndarray,
    sr: int,
    save_norm: bool = True,
) -> tuple[Path, Path | None]:
    out_path = wav_dir / fname
    save_wav(out_path, audio, sample_rate=sr, bit_depth=24)
    norm_path = None
    if save_norm:
        norm_path = norm_dir / (Path(fname).stem + "_norm_-1dBFS.wav")
        save_wav(norm_path, normalize_audio(audio, -1.0), sample_rate=sr, bit_depth=24)
    return out_path, norm_path


def run_stage_small(cache_dir: Path, progress: ProgressLogger) -> dict[str, Any]:
    """Stage 1: Small-scale Shell FEM verification (Ne=24, f_max=3000 Hz)."""
    rt_before = inspect_blas_runtime()
    print(f"[Stage 1: small] Runtime check: {json.dumps(rt_before, ensure_ascii=False)}", flush=True)
    geom = replace(_load_shell_geom("cy2_shell_variable_thickness.json"), num_elements=24)
    res, hit, elapsed = load_or_solve_shell_eigenmodes(
        geom, cache_dir / "shell_fem", f_max_hz=3000.0, max_n=24, progress=progress
    )
    rt_after = inspect_blas_runtime()
    summary = {
        "stage": "small",
        "cache_hit": hit,
        "elapsed_s": round(elapsed, 3),
        "unique_modes": int(res.frequencies_hz.size),
        "f0_hz": round(float(res.frequencies_hz[0]), 2),
        "max_residual": float(res.metadata["max_residual"]),
        "runtime_after": rt_after,
    }
    print(
        f"[Stage 1: small] Done in {elapsed:.3f}s (cache_hit={hit}), modes={summary['unique_modes']}, "
        f"f0={summary['f0_hz']}Hz, os_threads={rt_after['os_threads']}, rss={rt_after['rss_mb']}MB",
        flush=True,
    )
    return summary


def run_stage_shell_tag(
    tag: str,
    preset_name: str,
    plate_cfg: CymbalConfig,
    wav_dir: Path,
    norm_dir: Path,
    cache_dir: Path,
    progress: ProgressLogger,
) -> dict[str, Any]:
    """Solve/load one full-scale Shell FEM geometry (f_max=21600 Hz, Ne=48) and render WAVs."""
    sr = plate_cfg.synthesis.sample_rate
    ckpt_path = cache_dir / "checkpoints" / f"{tag}.json"
    geom = _load_shell_geom(preset_name)

    s_res, fem_hit, fem_time = load_or_solve_shell_eigenmodes(
        geom, cache_dir / "shell_fem", f_max_hz=21600.0, max_n=100, progress=progress
    )

    t1 = time.perf_counter()
    full_bank = build_shell_modal_bank(
        s_res,
        geom,
        sample_rate=sr,
        seed=42,
        asymmetry_split_ratio=0.0025,
        dcfg=DCFG_SHELL,
        rad_cfg=RAD_SHELL,
    )
    bank_rad_time = time.perf_counter() - t1

    sel_512 = select_modes_cy2(
        full_bank, 512, strategy="nested_pair_preserving", energy_preserve_correction=True
    )
    syn_s = CymbalSynthesizer(plate_cfg, modes=sel_512)

    bow_wav = wav_dir / f"{tag}_bow.wav"
    bell_wav = wav_dir / f"{tag}_bell.wav"
    edge_wav = wav_dir / f"{tag}_edge.wav"
    need_edge_wav = tag in ("C01_flat_plate", "C04_var_thick_shell")

    # Skip re-rendering WAVs if checkpoint + WAV files are valid
    reused_wavs = False
    if (
        is_valid_json_file(ckpt_path)
        and is_valid_wav_file(bow_wav)
        and is_valid_wav_file(bell_wav)
        and (not need_edge_wav or is_valid_wav_file(edge_wav))
    ):
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        reused_wavs = True
        progress.log(f"shell:{tag}", "reused_completed", fem_cache_hit=fem_hit)
        print(
            f"  [{tag}] Reused valid checkpoint & WAVs (fem_cache_hit={fem_hit}, "
            f"unique={s_res.frequencies_hz.shape[0]}, total={full_bank.num_modes})",
            flush=True,
        )
        return ckpt

    r_bow = syn_s.render_single_strike(zone="bow", velocity=0.62, duration_s=4.5)
    r_bell = syn_s.render_single_strike(zone="bell", velocity=0.62, duration_s=4.5)
    r_edge = syn_s.render_single_strike(zone="edge", velocity=0.62, duration_s=5.0)

    _save_wav_pair(wav_dir, norm_dir, f"{tag}_bow.wav", r_bow.audio, sr, save_norm=True)
    _save_wav_pair(wav_dir, norm_dir, f"{tag}_bell.wav", r_bell.audio, sr, save_norm=True)
    if need_edge_wav:
        _save_wav_pair(wav_dir, norm_dir, f"{tag}_edge.wav", r_edge.audio, sr, save_norm=True)

    rt = inspect_blas_runtime()
    ckpt = {
        "tag": tag,
        "preset_name": preset_name,
        "metadata": s_res.metadata,
        "total_expanded_modes": full_bank.num_modes,
        "fem_cache_hit": fem_hit,
        "fem_solve_time_s": fem_time,
        "bank_and_rad_time_s": bank_rad_time,
        "render_bow_time_s": r_bow.render_time_s,
        "bow_tail_loopiness": measure_tail_loopiness(r_bow.audio, sr),
        "bow_metrics": compute_basic_metrics(r_bow.audio, sr),
        "bell_metrics": compute_basic_metrics(r_bell.audio, sr),
        "edge_metrics": compute_basic_metrics(r_edge.audio, sr),
        "reused_wavs": reused_wavs,
        "os_threads": rt["os_threads"],
        "rss_mb": rt["rss_mb"],
    }
    atomic_write_json(ckpt_path, ckpt)
    progress.log(
        f"shell:{tag}",
        "completed",
        fem_solve_time_s=round(fem_time, 3),
        bank_and_rad_time_s=round(bank_rad_time, 3),
        render_bow_time_s=round(r_bow.render_time_s, 4),
    )
    print(
        f"  [{tag}] mass={s_res.meridian.mass_kg:.3f}kg, unique={s_res.frequencies_hz.shape[0]}, "
        f"total={full_bank.num_modes}, f0={s_res.frequencies_hz[0]:.1f}Hz, "
        f"fem={fem_time:.2f}s (hit={fem_hit}), rad={bank_rad_time:.2f}s, "
        f"Bell_cent={ckpt['bell_metrics']['attack_spectral_centroid_hz']:.0f}Hz, "
        f"Bow_cent={ckpt['bow_metrics']['attack_spectral_centroid_hz']:.0f}Hz, "
        f"threads={rt['os_threads']}, rss={rt['rss_mb']}MB",
        flush=True,
    )
    return ckpt


def run_mesh_convergence(cache_dir: Path, progress: ProgressLogger) -> dict[str, Any]:
    """Run (or load cached) mesh convergence study Ne = 16, 24, 32, 48, 64 on C04."""
    ckpt_path = cache_dir / "checkpoints" / "mesh_convergence_c04.json"
    if is_valid_json_file(ckpt_path):
        print("[Group C] Reused cached mesh convergence checkpoint.", flush=True)
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    base_geom = _load_shell_geom("cy2_shell_variable_thickness.json")
    mesh_conv: dict[str, Any] = {}
    for ne in (16, 24, 32, 48, 64):
        g_ne = replace(base_geom, num_elements=ne)
        res_ne, hit, dt_ne = load_or_solve_shell_eigenmodes(
            g_ne, cache_dir / "shell_fem", f_max_hz=3000.0, max_n=16, progress=progress
        )
        mesh_conv[str(ne)] = {
            "cache_hit": hit,
            "solve_time_s": dt_ne,
            "first_8_freqs_hz": [round(float(x), 3) for x in res_ne.frequencies_hz[:8]],
            "max_residual": float(res_ne.metadata["max_residual"]),
            "negative_eigs": int(res_ne.metadata["negative_eigenvalues_count"]),
        }
        print(
            f"  [Mesh Conv Ne={ne:2d}] time={dt_ne:.2f}s (hit={hit}), f0={mesh_conv[str(ne)]['first_8_freqs_hz'][0]:.2f}Hz, "
            f"max_res={mesh_conv[str(ne)]['max_residual']:.2e}",
            flush=True,
        )
    atomic_write_json(ckpt_path, mesh_conv)
    return mesh_conv


def run_group_ab_and_reuse(
    plate_cfg: CymbalConfig,
    wav_dir: Path,
    norm_dir: Path,
    plot_dir: Path,
    cache_dir: Path,
    progress: ProgressLogger,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Run Group A & B analytics while reusing already-generated valid WAVs (A01-A05, B01-B05)."""
    sr = plate_cfg.synthesis.sample_rate
    reused_files: list[str] = []

    ckpt_ab = cache_dir / "checkpoints" / "group_ab.json"
    rad_plot = plot_dir / "cy2_radiation_models.png"
    sel_plot = plot_dir / "cy2_mode_selection_abcd.png"
    tail_plot = plot_dir / "cy2_bow_tail_ablation.png"

    a_wavs = [
        "A01_cy1_baseline_512.wav",
        "A02_cy1_baseline_2048.wav",
        "A03_nested_d_512.wav",
        "A04_nested_d_2048.wav",
        "A05_stratified_c_512.wav",
    ]
    b_wavs = [
        "B01_cy1_bow_medium.wav",
        "B02_damping_improved_bow_medium.wav",
        "B03_radiation_unbaffled_bow_medium.wav",
        "B04_radiation_baffled_bow_medium.wav",
        "B05_damping_and_radiation_bow_medium.wav",
    ]
    for fn in a_wavs + b_wavs:
        if is_valid_wav_file(wav_dir / fn):
            reused_files.append(f"outputs/wav/cy2/{fn}")

    if (
        is_valid_json_file(ckpt_ab)
        and len(reused_files) == len(a_wavs) + len(b_wavs)
        and is_valid_png_file(sel_plot)
        and is_valid_png_file(tail_plot)
        and is_valid_png_file(rad_plot)
    ):
        data = json.loads(ckpt_ab.read_text(encoding="utf-8"))
        print(f"[Group A/B] Reused complete checkpoint + {len(reused_files)} existing WAVs & 3 plots.", flush=True)
        return data["selection_matrix"], data["tail_ablation"], reused_files

    print(
        f"[Group A/B] Computing selection/tail metrics & missing plots (preserving {len(reused_files)} valid existing WAVs)...",
        flush=True,
    )
    dcfg_cy1_keyed = CY2DampingConfig(variant="cy1_baseline")
    full_plate_pool = build_full_physical_plate_pool(plate_cfg, dcfg=dcfg_cy1_keyed)
    ev_a = StrikeEvent.at_zone("bow", time_s=0.02, velocity=0.68, stick_hardness=0.68)

    strategies = [
        ("A_cy1_uniform", "cy1_uniform", False),
        ("B_contribution_priority", "contribution_priority", True),
        ("C_band_stratified", "band_stratified_contribution", True),
        ("D_nested_pair_preserving", "nested_pair_preserving", True),
    ]
    selection_matrix: dict[str, Any] = {}
    for s_label, s_key, use_ecorr in strategies:
        selection_matrix[s_label] = {}
        for m_req in (32, 128, 512, 2048):
            if s_key == "cy1_uniform":
                c_tmp = copy.deepcopy(plate_cfg)
                c_tmp.synthesis.mode_count = m_req
                syn = CymbalSynthesizer(c_tmp)
            else:
                sel_bank = select_modes_cy2(
                    full_plate_pool, m_req, strategy=s_key, energy_preserve_correction=use_ecorr  # type: ignore[arg-type]
                )
                syn = CymbalSynthesizer(plate_cfg, modes=sel_bank)
            res = syn.render_events([ev_a], duration_s=4.0)
            bm = compute_basic_metrics(res.audio, sr)
            tail_m = measure_tail_loopiness(res.audio, sr)
            df = np.diff(syn.modes.frequencies_hz)
            selection_matrix[s_label][str(m_req)] = {
                "actual_modes": syn.modes.num_modes,
                "weight_correction": syn.modes.metadata.get("weight_correction", "cy1_uniform_1_over_sqrt_M"),
                "peak_dbfs": bm["peak_dbfs"],
                "rms_dbfs": bm["rms_dbfs"],
                "attack_centroid_hz": bm["attack_spectral_centroid_hz"],
                "wash_centroid_hz": bm["wash_spectral_centroid_hz"],
                "beating_neighbors_0p3_15hz": int(np.sum((df >= 0.3) & (df <= 15.0))),
                "tail_mod_rms_pct": tail_m["mod_rms_pct"],
                "render_time_s": res.render_time_s,
            }
            # Only write WAV if not already validly present
            target_fn = None
            if s_key == "cy1_uniform" and m_req == 512:
                target_fn = "A01_cy1_baseline_512.wav"
            elif s_key == "cy1_uniform" and m_req == 2048:
                target_fn = "A02_cy1_baseline_2048.wav"
            elif s_key == "nested_pair_preserving" and m_req == 512:
                target_fn = "A03_nested_d_512.wav"
            elif s_key == "nested_pair_preserving" and m_req == 2048:
                target_fn = "A04_nested_d_2048.wav"
            elif s_key == "band_stratified_contribution" and m_req == 512:
                target_fn = "A05_stratified_c_512.wav"
            if target_fn and not is_valid_wav_file(wav_dir / target_fn):
                _save_wav_pair(wav_dir, norm_dir, target_fn, res.audio, sr, save_norm=True)

    # Group B ablations on CY1 512 modes
    syn_cy1 = CymbalSynthesizer(plate_cfg)
    base_512_bank = syn_cy1.modes
    ev_bow = StrikeEvent.at_zone("bow", time_s=0.02, velocity=0.62, stick_hardness=0.68)
    res_b01 = syn_cy1.render_events([ev_bow], duration_s=4.5)
    if not is_valid_wav_file(wav_dir / "B01_cy1_bow_medium.wav"):
        _save_wav_pair(wav_dir, norm_dir, "B01_cy1_bow_medium.wav", res_b01.audio, sr)

    damping_variants = [
        ("cy1_baseline", CY2DampingConfig(variant="cy1_baseline")),
        ("freq_tuned", CY2DampingConfig(variant="freq_tuned", base_decay_rate=0.90, freq_decay_slope=0.50, freq_decay_exponent=0.92, mode_decay_variation=0.12, low_freq_mount_boost=1.40)),
        ("mode_shape_strain", CY2DampingConfig(variant="mode_shape_strain", base_decay_rate=0.88, freq_decay_slope=0.48, freq_decay_exponent=0.90, mode_decay_variation=0.10, bending_strain_coeff=0.45)),
        ("mount_energy", CY2DampingConfig(variant="mount_energy", base_decay_rate=0.88, freq_decay_slope=0.50, freq_decay_exponent=0.90, mode_decay_variation=0.10, mount_energy_coeff=6.0, low_freq_mount_boost=1.20)),
        ("band_distribution", CY2DampingConfig(variant="band_distribution", base_decay_rate=0.90, freq_decay_slope=0.50, freq_decay_exponent=0.92, mode_decay_variation=0.06, low_freq_mount_boost=1.10, max_variation_sigma=0.25)),
    ]
    tail_ablation: dict[str, Any] = {}
    b_damping_best_bank = None
    for v_name, dcfg in damping_variants:
        if v_name == "cy1_baseline":
            bank_v = base_512_bank
            audio_v = res_b01.audio
        else:
            sigma, t60 = compute_cy2_damping(
                base_512_bank.frequencies_hz,
                base_512_bank.nodal_diameters,
                base_512_bank.nodal_circles,
                base_512_bank.angular_parity,
                base_512_bank.radial_profiles,
                base_512_bank.radial_grid,
                plate_cfg.synthesis.seed,
                dcfg,
            )
            bank_v = replace(base_512_bank, decay_rates=sigma, t60_seconds=t60)
            audio_v = CymbalSynthesizer(plate_cfg, modes=bank_v).render_events([ev_bow], duration_s=4.5).audio
        tm = measure_tail_loopiness(audio_v, sr)
        bm = compute_basic_metrics(audio_v, sr)
        tail_ablation[f"damping:{v_name}"] = {**tm, "rms_dbfs": bm["rms_dbfs"], "wash_centroid_hz": bm["wash_spectral_centroid_hz"]}
        if v_name == "band_distribution":
            b_damping_best_bank = bank_v
            if not is_valid_wav_file(wav_dir / "B02_damping_improved_bow_medium.wav"):
                _save_wav_pair(wav_dir, norm_dir, "B02_damping_improved_bow_medium.wav", audio_v, sr)

    rad_diag_plate: dict[str, Any] = {}
    for r_model in ("rayleigh_baffled", "rayleigh_unbaffled", "rayleigh_directional"):
        rcfg = AcousticRadiationConfig(model=r_model, outer_radius_m=0.254, observer_elevation_deg=38.0)  # type: ignore[arg-type]
        t0 = time.perf_counter()
        bank_r, diag_r = apply_radiation_model(base_512_bank, rcfg)
        rad_time = time.perf_counter() - t0
        audio_r = CymbalSynthesizer(plate_cfg, modes=bank_r).render_events([ev_bow], duration_s=4.5).audio
        rad_diag_plate[r_model] = {"precompute_time_s": rad_time, "diag": diag_r}
        tm = measure_tail_loopiness(audio_r, sr)
        bm = compute_basic_metrics(audio_r, sr)
        tail_ablation[f"radiation:{r_model}"] = {
            **tm,
            "rms_dbfs": bm["rms_dbfs"],
            "attack_centroid_hz": bm["attack_spectral_centroid_hz"],
            "wash_centroid_hz": bm["wash_spectral_centroid_hz"],
            "precompute_time_s": rad_time,
        }
        if r_model == "rayleigh_unbaffled" and not is_valid_wav_file(wav_dir / "B03_radiation_unbaffled_bow_medium.wav"):
            _save_wav_pair(wav_dir, norm_dir, "B03_radiation_unbaffled_bow_medium.wav", audio_r, sr)
        if r_model == "rayleigh_baffled" and not is_valid_wav_file(wav_dir / "B04_radiation_baffled_bow_medium.wav"):
            _save_wav_pair(wav_dir, norm_dir, "B04_radiation_baffled_bow_medium.wav", audio_r, sr)

    assert b_damping_best_bank is not None
    bank_b05, _ = apply_radiation_model(
        b_damping_best_bank, AcousticRadiationConfig(model="rayleigh_unbaffled", outer_radius_m=0.254)
    )
    audio_b05 = CymbalSynthesizer(plate_cfg, modes=bank_b05).render_events([ev_bow], duration_s=4.5).audio
    tail_ablation["combined:damping+rayleigh_unbaffled"] = {
        **measure_tail_loopiness(audio_b05, sr),
        "rms_dbfs": compute_basic_metrics(audio_b05, sr)["rms_dbfs"],
        "wash_centroid_hz": compute_basic_metrics(audio_b05, sr)["wash_spectral_centroid_hz"],
    }
    if not is_valid_wav_file(wav_dir / "B05_damping_and_radiation_bow_medium.wav"):
        _save_wav_pair(wav_dir, norm_dir, "B05_damping_and_radiation_bow_medium.wav", audio_b05, sr)

    # Generate missing plots (keep existing valid plots intact!)
    if not is_valid_png_file(sel_plot):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
        fig.suptitle("CY2 Mode Selection Strategies (A/B/C/D) across 32, 128, 512, 2048 Modes", fontsize=13, fontweight="bold")
        ms = [32, 128, 512, 2048]
        colors = ["#7f7f7f", "#d95f02", "#1b9e77", "#1f77b4"]
        for (s_label, _, _), col in zip(strategies, colors):
            d = selection_matrix[s_label]
            axes[0].plot(ms, [d[str(m)]["rms_dbfs"] for m in ms], "o-", lw=1.8, color=col, label=s_label)
            axes[1].plot(ms, [d[str(m)]["wash_centroid_hz"] for m in ms], "o-", lw=1.8, color=col, label=s_label)
            axes[2].plot(ms, [d[str(m)]["tail_mod_rms_pct"] for m in ms], "o-", lw=1.8, color=col, label=s_label)
        for ax, title, yl in [
            (axes[0], "RMS Level Consistency vs M", "RMS [dBFS]"),
            (axes[1], "Wash Spectral Centroid vs M", "Wash Centroid [Hz]"),
            (axes[2], "Late-Tail Envelope Modulation Depth", "Modulation RMS [%]"),
        ]:
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Mode Count M")
            ax.set_ylabel(yl)
            ax.set_title(title)
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)
        fig.savefig(sel_plot, dpi=140)
        plt.close(fig)

    if not is_valid_png_file(tail_plot):
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
        fig.suptitle("CY2 Bow Medium Late-Tail Ablation (1.5–4.2 s): Damping & Spatial Radiation", fontsize=13, fontweight="bold")
        ab_keys = list(tail_ablation.keys())
        ab_short = [k.replace("damping:", "D:").replace("radiation:", "R:").replace("combined:", "D+R:") for k in ab_keys]
        y_pos = np.arange(len(ab_keys))
        axes[0].barh(y_pos, [tail_ablation[k]["mod_rms_pct"] for k in ab_keys], color="#c0392b", alpha=0.8)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(ab_short, fontsize=8)
        axes[0].set_xlabel("Tail Envelope Mod RMS [%]")
        axes[0].set_title("Envelope Throbbing Depth (Lower = Smoother)")
        axes[0].grid(True, axis="x", alpha=0.3)

        axes[1].barh(y_pos, [tail_ablation[k]["max_autocorr_r"] for k in ab_keys], color="#1f77b4", alpha=0.8)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(ab_short, fontsize=8)
        axes[1].set_xlabel("Peak Periodic Autocorrelation r")
        axes[1].set_title("Loop-Like Periodicity (Lower = Less Loop-Like)")
        axes[1].grid(True, axis="x", alpha=0.3)

        axes[2].barh(y_pos, [tail_ablation[k]["wash_centroid_hz"] for k in ab_keys], color="#2ca02c", alpha=0.8)
        axes[2].set_yticks(y_pos)
        axes[2].set_yticklabels(ab_short, fontsize=8)
        axes[2].set_xlabel("Wash Spectral Centroid [Hz]")
        axes[2].set_title("Wash Brightness Preservation")
        axes[2].grid(True, axis="x", alpha=0.3)
        fig.savefig(tail_plot, dpi=140)
        plt.close(fig)

    if not is_valid_png_file(rad_plot):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
        fig.suptitle("CY2 Spatial Acoustic Radiation Models vs CY1 Empirical Weight (Same 512 Plate Modes)", fontsize=13, fontweight="bold")
        f_b = base_512_bank.frequencies_hz
        d_unb = rad_diag_plate["rayleigh_unbaffled"]["diag"]
        d_baf = rad_diag_plate["rayleigh_baffled"]["diag"]
        d_dir = rad_diag_plate["rayleigh_directional"]["diag"]

        axes[0].loglog(f_b, base_512_bank.radiation_weights, ".", ms=3, alpha=0.7, color="#7f7f7f", label="CY1 Empirical (freq-only)")
        axes[0].loglog(f_b, d_baf["radiation_weights"], ".", ms=3, alpha=0.5, color="#d95f02", label="Rayleigh Baffled (mode-shape)")
        axes[0].loglog(f_b, d_unb["radiation_weights"], ".", ms=3.5, alpha=0.7, color="#1f77b4", label="Rayleigh Unbaffled (dipole-corrected)")
        axes[0].loglog(f_b, d_dir["radiation_weights"], ".", ms=2.5, alpha=0.4, color="#2ca02c", label="Rayleigh Directional (38 deg)")
        axes[0].set_xlim(50.0, 22000.0)
        axes[0].set_ylim(1e-5, 1.0)
        axes[0].set_xlabel("Frequency [Hz]")
        axes[0].set_ylabel("Radiation Weight R_k")
        axes[0].set_title("Per-Mode Radiation Weight (Spatial Short-Circuiting < 1 kHz)")
        axes[0].grid(True, which="both", alpha=0.25)
        axes[0].legend(fontsize=8)

        sc = axes[1].scatter(
            f_b,
            np.maximum(d_unb["sigma_unbaffled"], 1e-8),
            c=base_512_bank.nodal_diameters,
            cmap="plasma",
            s=10,
            alpha=0.8,
        )
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_xlim(50.0, 22000.0)
        axes[1].set_ylim(1e-7, 5.0)
        axes[1].set_xlabel("Frequency [Hz]")
        axes[1].set_ylabel("Unbaffled Radiation Efficiency σ_unbaffled")
        axes[1].set_title("Spatial Short-Circuiting by Nodal Diameter n")
        axes[1].grid(True, which="both", alpha=0.25)
        fig.colorbar(sc, ax=axes[1], label="Nodal Diameter n")
        fig.savefig(rad_plot, dpi=140)
        plt.close(fig)

    atomic_write_json(ckpt_ab, {"selection_matrix": selection_matrix, "tail_ablation": tail_ablation})
    progress.log("group_ab", "completed", reused_wav_count=len(reused_files))
    return selection_matrix, tail_ablation, reused_files


def run_group_d_and_finalize(
    plate_cfg: CymbalConfig,
    wav_dir: Path,
    norm_dir: Path,
    plot_dir: Path,
    cache_dir: Path,
    meta_dir: Path,
    progress: ProgressLogger,
) -> None:
    """Finalize Group A/B, Group C plots, Group D patterns, benchmarks, and cy2_report.json."""
    sr = plate_cfg.synthesis.sample_rate
    selection_matrix, tail_ablation, reused_ab = run_group_ab_and_reuse(
        plate_cfg, wav_dir, norm_dir, plot_dir, cache_dir, progress
    )

    # Ensure all 4 Group C shell models & mesh convergence are loaded from cache
    shell_summary: dict[str, Any] = {}
    shell_sres: dict[str, Any] = {}
    shell_full_banks: dict[str, Any] = {}
    shell_512_banks: dict[str, Any] = {}
    shell_bow_audios: list[tuple[str, np.ndarray]] = []
    shell_bell_audios: list[tuple[str, np.ndarray]] = []

    for tag, preset_name in SHELL_PRESET_SPECS:
        ckpt = run_stage_shell_tag(tag, preset_name, plate_cfg, wav_dir, norm_dir, cache_dir, progress)
        shell_summary[tag] = ckpt
        geom = _load_shell_geom(preset_name)
        s_res, _, _ = load_or_solve_shell_eigenmodes(geom, cache_dir / "shell_fem", f_max_hz=21600.0, max_n=100)
        full_b = build_shell_modal_bank(
            s_res, geom, sample_rate=sr, seed=42, asymmetry_split_ratio=0.0025, dcfg=DCFG_SHELL, rad_cfg=RAD_SHELL
        )
        shell_sres[tag] = s_res
        shell_full_banks[tag] = full_b
        shell_512_banks[tag] = select_modes_cy2(
            full_b, 512, strategy="nested_pair_preserving", energy_preserve_correction=True
        )
        bow_a, _ = read_wav(wav_dir / f"{tag}_bow.wav")
        bell_a, _ = read_wav(wav_dir / f"{tag}_bell.wav")
        shell_bow_audios.append((tag, bow_a))
        shell_bell_audios.append((tag, bell_a))

    mesh_conv = run_mesh_convergence(cache_dir, progress)

    # Benchmark C04 (512 & 2048 modes) under strict single-thread limit
    print("[Group D] Benchmarking C04 (512 & 2048 modes) under single-thread BLAS...", flush=True)
    syn_c04_512 = CymbalSynthesizer(plate_cfg, modes=shell_512_banks["C04_var_thick_shell"])
    r_c04_512 = syn_c04_512.render_single_strike(zone="bow", velocity=0.62, duration_s=4.0, measure_memory=True)

    c04_2048_bank = select_modes_cy2(
        shell_full_banks["C04_var_thick_shell"],
        2048,
        strategy="nested_pair_preserving",
        energy_preserve_correction=True,
    )
    syn_c04_2048 = CymbalSynthesizer(plate_cfg, modes=c04_2048_bank)
    r_c04_2048 = syn_c04_2048.render_single_strike(zone="bow", velocity=0.62, duration_s=4.0, measure_memory=True)
    print(
        f"  C04 512m: render(4s)={r_c04_512.render_time_s:.4f}s (RTF={r_c04_512.render_time_s/4:.4f}) | "
        f"C04 {c04_2048_bank.num_modes}m: render(4s)={r_c04_2048.render_time_s:.4f}s (RTF={r_c04_2048.render_time_s/4:.4f})",
        flush=True,
    )

    # Render Group D musical performance patterns
    print("[Group D] Rendering CY2 musical performance patterns...", flush=True)
    syn_cy1 = CymbalSynthesizer(plate_cfg)
    pattern_specs = [
        ("D01_cy2_shell_jazz_swing_identical.wav", build_jazz_swing_pattern(), "CY2 Variable-Thickness Bell Shell: Jazz Swing Ride (IDENTICAL events to CY1)", False),
        ("D02_cy2_shell_accented_ride_identical.wav", build_accented_ride_pattern(), "CY2 Variable-Thickness Bell Shell: Accented Ride (IDENTICAL events to CY1)", False),
        ("D03_cy2_shell_soft_hard_mixed_identical.wav", build_soft_hard_mixed_pattern(), "CY2 Variable-Thickness Bell Shell: Soft/Hard Mixed (IDENTICAL events to CY1)", False),
        ("D04_cy2_shell_lingering_restrikes_identical.wav", build_lingering_restrike_pattern(), "CY2 Variable-Thickness Bell Shell: Lingering Re-Strikes (IDENTICAL events to CY1)", False),
    ]
    d_meta: dict[str, Any] = {}
    for fname, (events, dur), desc, _ in pattern_specs:
        res_p = syn_c04_512.render_events(events=events, duration_s=dur, reset_before=True)
        _save_wav_pair(wav_dir, norm_dir, fname, res_p.audio, sr, save_norm=True)
        d_meta[fname] = {
            "description": desc,
            "num_strikes": len(events),
            "render_time_s": res_p.render_time_s,
            "humanized": False,
        }

    hum_events, hum_dur = build_humanized_jazz_swing_pattern(bpm=138.0, bars=2, seed=2026)
    res_hum_cy1 = syn_cy1.render_events(hum_events, duration_s=hum_dur, reset_before=True)
    res_hum_cy2 = syn_c04_512.render_events(hum_events, duration_s=hum_dur, reset_before=True)
    _save_wav_pair(wav_dir, norm_dir, "D05_cy1_plate_jazz_swing_humanized.wav", res_hum_cy1.audio, sr, save_norm=True)
    _save_wav_pair(wav_dir, norm_dir, "D06_cy2_shell_jazz_swing_humanized.wav", res_hum_cy2.audio, sr, save_norm=True)
    d_meta["D05_cy1_plate_jazz_swing_humanized.wav"] = {
        "description": "CY1 Flat Plate with seeded micro-humanized Jazz Swing strike variation (seed=2026)",
        "num_strikes": len(hum_events),
        "render_time_s": res_hum_cy1.render_time_s,
        "humanized": True,
    }
    d_meta["D06_cy2_shell_jazz_swing_humanized.wav"] = {
        "description": "CY2 Variable-Thickness Bell Shell with IDENTICAL micro-humanized Jazz Swing variation (seed=2026)",
        "num_strikes": len(hum_events),
        "render_time_s": res_hum_cy2.render_time_s,
        "humanized": True,
    }

    # Generate Group C & D plots
    print("[Group D] Generating CY2 geometry, spectrum, and overview plots...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), constrained_layout=True)
    fig.suptitle("CY2 Axisymmetric Shell FEM: Virtual Profiles, Modal Spectra & Verification", fontsize=13, fontweight="bold")
    g_colors = ["#7f7f7f", "#d95f02", "#1b9e77", "#1f77b4"]
    for (tag, _), col in zip(SHELL_PRESET_SPECS, g_colors):
        mer = shell_sres[tag].meridian
        axes[0, 0].plot(mer.r * 1000.0, mer.z * 1000.0, lw=2.0, color=col, label=f"{tag} ({mer.mass_kg:.2f} kg)")
        axes[0, 1].plot(mer.r * 1000.0, mer.thickness * 1000.0, lw=2.0, color=col, label=tag)
        fb = shell_full_banks[tag].frequencies_hz / 1000.0
        axes[1, 0].hist(
            fb[fb <= 4.0],
            bins=np.linspace(0.0, 4.0, 21),
            histtype="step",
            lw=2.0,
            color=col,
            label=f"{tag} (f0={shell_sres[tag].frequencies_hz[0]:.0f} Hz)",
        )
    axes[0, 0].axvline(64.0, color="k", ls=":", alpha=0.5, label="Bell radius (64 mm)")
    axes[0, 0].set_xlabel("Radius r [mm]")
    axes[0, 0].set_ylabel("Height z(r) [mm]")
    axes[0, 0].set_title("Virtual Cymbal Cross-Section Profiles z(r)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set_xlabel("Radius r [mm]")
    axes[0, 1].set_ylabel("Thickness h(r) [mm]")
    axes[0, 1].set_title("Radial Thickness Distribution h(r)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)
    axes[1, 0].set_xlabel("Frequency [kHz]")
    axes[1, 0].set_ylabel("Mode Count per 200 Hz")
    axes[1, 0].set_title("Low–Mid Mode Density (0–4 kHz): Curvature & Bell Stiffening")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8)

    ref_f = np.array(mesh_conv["64"]["first_8_freqs_hz"])
    nes = [16, 24, 32, 48]
    max_errs = [100.0 * float(np.max(np.abs(np.array(mesh_conv[str(ne)]["first_8_freqs_hz"]) - ref_f) / ref_f)) for ne in nes]
    mean_errs = [100.0 * float(np.mean(np.abs(np.array(mesh_conv[str(ne)]["first_8_freqs_hz"]) - ref_f) / ref_f)) for ne in nes]
    axes[1, 1].semilogy(nes, max_errs, "o-", lw=2, color="#d62728", label="Max rel error (first 8 modes) [%]")
    axes[1, 1].semilogy(nes, mean_errs, "s--", lw=1.8, color="#1f77b4", label="Mean rel error (first 8 modes) [%]")
    axes[1, 1].set_xlabel("Meridional Finite Elements N_e")
    axes[1, 1].set_ylabel("Relative Frequency Error vs N_e=64 [%]")
    axes[1, 1].set_title("FEM Eigenvalue Convergence (Variable-Thickness Bell Shell)")
    axes[1, 1].grid(True, which="both", alpha=0.3)
    axes[1, 1].legend(fontsize=8)
    fig.savefig(plot_dir / "cy2_shell_geometries_and_verification.png", dpi=140)
    plt.close(fig)

    plot_multi_spectrum_comparison(
        shell_bow_audios,
        sr,
        "CY2 Geometry Progression — Bow Medium Spectrum (Flat -> Curved -> Bell -> Variable Thickness)",
        plot_dir / "cy2_spectrum_geometries_bow.png",
    )
    plot_multi_spectrum_comparison(
        shell_bell_audios,
        sr,
        "CY2 Geometry Progression — Bell Medium Spectrum (Flat -> Curved -> Bell -> Variable Thickness)",
        plot_dir / "cy2_spectrum_geometries_bell.png",
    )
    plot_audio_overview(
        shell_bow_audios[-1][1],
        sr,
        "CY2 Variable-Thickness Bell Shell (512 modes, Unbaffled Rayleigh) — Bow Medium",
        plot_dir / "cy2_overview_var_thick_bow.png",
    )
    plot_audio_overview(
        shell_bell_audios[-1][1],
        sr,
        "CY2 Variable-Thickness Bell Shell (512 modes, Unbaffled Rayleigh) — Bell Medium",
        plot_dir / "cy2_overview_var_thick_bell.png",
    )
    d01_audio, _ = read_wav(wav_dir / "D01_cy2_shell_jazz_swing_identical.wav")
    plot_audio_overview(
        d01_audio,
        sr,
        "CY2 Variable-Thickness Bell Shell (512 modes) — Jazz Swing Ride (Identical Events to CY1)",
        plot_dir / "cy2_overview_var_thick_jazz_swing.png",
    )
    c04_long = syn_c04_512.render_single_strike(zone="bow", velocity=0.72, duration_s=10.0)
    band_decay_c04 = plot_band_decay_comparison(
        c04_long.audio,
        sr,
        "CY2 Variable-Thickness Bell Shell (512 modes) — Frequency-Band Decay (10 s)",
        plot_dir / "cy2_band_decay_var_thick_bow.png",
    )

    # Scan all generated CY2 WAVs (verify zero clipping & zero NaN)
    wav_records: list[dict[str, Any]] = []
    for wav_p in sorted(wav_dir.glob("*.wav")):
        aud, w_sr = read_wav(wav_p)
        m = compute_basic_metrics(aud, w_sr)
        norm_p = norm_dir / f"{wav_p.stem}_norm_-1dBFS.wav"
        rec: dict[str, Any] = {
            "file": str(wav_p.relative_to(ROOT)),
            "normalized_copy": str(norm_p.relative_to(ROOT)) if norm_p.exists() else None,
            "reused_from_prior_run": (str(wav_p.relative_to(ROOT)) in reused_ab),
            "metrics": m,
        }
        if wav_p.name in d_meta:
            rec.update(d_meta[wav_p.name])
        wav_records.append(rec)

    plot_files = [str(p.relative_to(ROOT)) for p in sorted(plot_dir.glob("*.png"))]
    rt_final = inspect_blas_runtime()

    report = {
        "version": __version__,
        "phase": "CY2",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "runtime_limits": rt_final,
        "reused_group_ab_wavs": reused_ab,
        "group_a_selection_matrix": selection_matrix,
        "group_b_tail_ablation": tail_ablation,
        "group_c_shell_models": shell_summary,
        "mesh_convergence_c04": mesh_conv,
        "c04_benchmarks": {
            "512_modes": {
                "render_time_s": r_c04_512.render_time_s,
                "realtime_factor": r_c04_512.render_time_s / 4.0,
                "traced_peak_memory_bytes": r_c04_512.peak_memory_bytes,
                **syn_c04_512.estimate_runtime_state_bytes(),
            },
            "2048_modes": {
                "actual_modes": c04_2048_bank.num_modes,
                "render_time_s": r_c04_2048.render_time_s,
                "realtime_factor": r_c04_2048.render_time_s / 4.0,
                "traced_peak_memory_bytes": r_c04_2048.peak_memory_bytes,
                **syn_c04_2048.estimate_runtime_state_bytes(),
            },
        },
        "band_decay_c04_long_bow": band_decay_c04,
        "wav_files": wav_records,
        "plot_files": plot_files,
    }
    rep_path = meta_dir / "cy2_report.json"
    atomic_write_json(rep_path, report)
    progress.log("cy2_all", "completed", wav_count=len(wav_records), plot_count=len(plot_files))

    any_clipped = any(r["metrics"]["clipped"] for r in wav_records)
    any_nonfinite = any(not r["metrics"]["all_finite"] for r in wav_records)
    print(f"\n[CY2] Done! Total {len(wav_records)} CY2 WAVs (+ normalized) & {len(plot_files)} plots.", flush=True)
    print(f"[CY2] Safety check: any_clipped={any_clipped}, any_nonfinite={any_nonfinite}", flush=True)
    print(f"[CY2] Runtime threads={rt_final['os_threads']}, peak_rss={rt_final['peak_rss_mb']}MB", flush=True)
    print(f"[CY2] Report written to: {rep_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-thread, resumable CY2 experiment runner")
    parser.add_argument(
        "--stage",
        choices=("small", "c01", "group_c", "group_d", "all"),
        default="all",
        help="Execution stage for controlled incremental runs",
    )
    args = parser.parse_args()

    wav_dir = ROOT / "outputs" / "wav" / "cy2"
    norm_dir = wav_dir / "normalized"
    plot_dir = ROOT / "outputs" / "plots" / "cy2"
    cache_dir = ROOT / "outputs" / "cache"
    meta_dir = ROOT / "outputs" / "metadata"
    for d in (wav_dir, norm_dir, plot_dir, cache_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    progress = ProgressLogger(meta_dir / "cy2_progress.jsonl")
    plate_cfg = CymbalConfig.load_json(ROOT / "presets" / "jazz_ride_plate.json")

    rt = inspect_blas_runtime()
    progress.log(f"start:{args.stage}", "started", blas_runtime=rt)

    if args.stage == "small":
        run_stage_small(cache_dir, progress)
    elif args.stage == "c01":
        run_stage_shell_tag("C01_flat_plate", "cy2_shell_flat_plate.json", plate_cfg, wav_dir, norm_dir, cache_dir, progress)
    elif args.stage == "group_c":
        for tag, preset_name in SHELL_PRESET_SPECS:
            run_stage_shell_tag(tag, preset_name, plate_cfg, wav_dir, norm_dir, cache_dir, progress)
        run_mesh_convergence(cache_dir, progress)
    elif args.stage == "group_d":
        run_group_d_and_finalize(plate_cfg, wav_dir, norm_dir, plot_dir, cache_dir, meta_dir, progress)
    elif args.stage == "all":
        for tag, preset_name in SHELL_PRESET_SPECS:
            run_stage_shell_tag(tag, preset_name, plate_cfg, wav_dir, norm_dir, cache_dir, progress)
        run_mesh_convergence(cache_dir, progress)
        run_group_d_and_finalize(plate_cfg, wav_dir, norm_dir, plot_dir, cache_dir, meta_dir, progress)


if __name__ == "__main__":
    main()
