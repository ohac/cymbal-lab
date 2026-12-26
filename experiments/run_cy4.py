#!/usr/bin/env python3
"""Resumable, single-thread-limited CY4 experiment runner.

Generates:
- Calibrated 3 CY4 presets (Natural Ride, Dark Jazz Ride, Defined Ride)
- Group A: CY3 Baseline vs CY4 Calibrated (Bow Soft/Med/Hard, Bell Med, Edge Med)
- Group B: Engine tier comparison (Light / Standard / Full on identical Jazz Swing)
- Group C: Timbre preset comparison (Natural / Dark Jazz / Defined on identical Jazz Swing)
- Group D: Musical performance patterns (Accented Ride, Soft/Hard Mixed, Lingering Restrikes, Dark Accented)
- All 48 kHz / PCM24 / Mono fixed-gain WAVs + separate -1 dBFS normalized copies
- CY4 comparison plots & outputs/metadata/cy4_report.json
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

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cymbal_lab.runtime import enforce_single_thread_blas, inspect_blas_runtime

enforce_single_thread_blas(force=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cymbal_lab import StrikeEvent, __version__, read_wav, save_wav
from cymbal_lab.analysis import plot_audio_overview, plot_multi_spectrum_comparison
from cymbal_lab.asymmetry import VirtualHammeringParams, apply_virtual_hammering_perturbation
from cymbal_lab.bidirectional_strike import HertzStickParams, render_combined_nonlinear_bidirectional
from cymbal_lab.cache import ProgressLogger, atomic_write_json, is_valid_wav_file, load_or_solve_shell_eigenmodes
from cymbal_lab.cy2_modes import CY2DampingConfig, build_shell_modal_bank, select_modes_cy2
from cymbal_lab.cy4_calibration import (
    CY4DampingParams,
    CY4FresnelRadiationParams,
    CY4PresetConfig,
    build_cy4_calibrated_system,
    render_cy4_engine,
    save_cy4_preset,
)
from cymbal_lab.nonlinear_modal import NonlinearCouplingConfig, build_or_load_physical_shell_coupling
from cymbal_lab.radiation import AcousticRadiationConfig
from cymbal_lab.reference_analysis import (
    analyze_cymbal_recording_detailed,
    plot_reference_comparison_panel,
)
from cymbal_lab.shell_fem import ShellGeometryParams
from cymbal_lab.synth import normalize_audio

sys.path.insert(0, str(ROOT / "experiments"))
from run_cy1 import (
    build_accented_ride_pattern,
    build_jazz_swing_pattern,
    build_lingering_restrike_pattern,
    build_soft_hard_mixed_pattern,
)

WAV_DIR = ROOT / "outputs" / "wav" / "cy4"
NORM_DIR = WAV_DIR / "normalized"
PLOT_DIR = ROOT / "outputs" / "plots" / "cy4"
META_DIR = ROOT / "outputs" / "metadata"


def build_final_cy4_presets(cal_report: dict[str, Any]) -> dict[str, CY4PresetConfig]:
    """Construct the 3 finalized CY4 presets from calibration results with balanced fixed-gain headroom."""
    d_raw = cal_report["best_damping"]
    r_top = cal_report["radiation_grid_top5"][0]
    h_top = cal_report["hertz_grid_top5"][0]

    best_dcfg = CY4DampingParams(**d_raw)
    best_rcfg = CY4FresnelRadiationParams(
        mic_distance_m=float(r_top["mic_distance_m"]),
        mic_elevation_deg=float(r_top["mic_elevation_deg"]),
        rim_bypass_path_scale=float(r_top["rim_bypass_path_scale"]),
        high_freq_rolloff_hz=12500.0,
        high_freq_order=2.4,
    )
    # Physical wood-on-bronze Hertz stick parameters calibrated from Stage B
    best_sp = HertzStickParams(
        stick_mass_kg=float(h_top["stick_mass_kg"]),
        contact_stiffness_base=float(h_top["contact_stiffness_base"]),
        restitution_coeff=0.60,
        max_impact_velocity_m_s=5.8,
        velocity_exponent=1.18,
        substeps=4,
        max_contact_window_ms=8.0,
        clearance_m=2.5e-4,
    )
    # Physical relaxation_factor <= 1.0 (0.85, strictly within displacement-based physical bound)
    nl_cfg = NonlinearCouplingConfig(
        n_coupled_modes=64,
        strain_rank=24,
        max_strain_harmonic=6,
        n_radial_basis=4,
        relaxation_factor=0.85,
        include_quadratic=True,
        include_cubic=True,
        oversample=2,
        physical_impulse_scale=0.115,
        sav_shift_c0=5.0,
    )

    natural = CY4PresetConfig(
        name="cy4_natural_ride",
        description=(
            "CY4 Natural Ride: calibrated to real open-source acoustic ride recordings "
            "(AVL Sabian AAX 20\" & DRSKit Paiste Formula 602 OHR; validated on AVL Zildjian A 24\" & DRSKit Close). "
            "Pure physical calibration (bell_level_trim_db=0.0, high_shelf_tilt=0.0). Not a clone of any product."
        ),
        radiation=best_rcfg,
        damping=best_dcfg,
        hammering=VirtualHammeringParams(
            num_dimples=34,
            thickness_perturb_std=0.050,
            stiffness_prestress_std=0.080,
            dimple_width_norm=0.075,
            block_size=48,
            max_perturbed_modes=256,
            seed=1337,
        ),
        hertz_stick=best_sp,
        nonlinear=nl_cfg,
        bell_radius_norm=0.20,
        bow_radius_norm=0.62,
        edge_radius_norm=0.94,
        stick_hardness_scale=1.0,
        bell_hardness_scale=1.08,  # Natural firm tip/shoulder contact on thick Bell dome for clear Bell ping
        light_contact_time_ms=0.28,
        reference_impulse_scale=0.115,
        output_gain=7.5,  # Sets fixed-gain Hard Bow peak near -14 dBFS with ample headroom across patterns
        bell_level_trim_db=0.0,
        high_shelf_tilt_db_per_dec=0.0,
    )

    dark = CY4PresetConfig(
        name="cy4_dark_jazz_ride",
        description=(
            "CY4 Dark Jazz Ride: softer wooden attack, restrained Bell, heavier virtual hammering (48 dimples), "
            "and warmer/darker wash. Explicitly separates physical adjustments from musical tone trim."
        ),
        radiation=replace(
            best_rcfg,
            mic_elevation_deg=min(64.0, best_rcfg.mic_elevation_deg + 6.0),
            high_freq_rolloff_hz=9000.0,
            high_freq_order=2.6,
        ),
        damping=replace(
            best_dcfg,
            base_decay_rate=round(best_dcfg.base_decay_rate * 0.90, 4),
            hf_decay_slope=round(best_dcfg.hf_decay_slope * 1.45, 4),
            bell_collar_damping=round(best_dcfg.bell_collar_damping * 1.35, 4),
            mode_decay_variation=0.21,
        ),
        hammering=VirtualHammeringParams(
            num_dimples=48,
            thickness_perturb_std=0.062,
            stiffness_prestress_std=0.095,
            dimple_width_norm=0.080,
            block_size=48,
            max_perturbed_modes=256,
            seed=2049,
        ),
        hertz_stick=replace(
            best_sp,
            stick_mass_kg=round(best_sp.stick_mass_kg * 1.05, 4),
            contact_stiffness_base=round(best_sp.contact_stiffness_base * 0.55, 1),
            restitution_coeff=0.56,
        ),
        nonlinear=replace(nl_cfg, relaxation_factor=0.95),
        bell_radius_norm=0.21,
        bow_radius_norm=0.64,
        edge_radius_norm=0.94,
        stick_hardness_scale=0.80,
        bell_hardness_scale=0.85,
        light_contact_time_ms=0.36,
        reference_impulse_scale=0.115,
        output_gain=8.2,
        bell_level_trim_db=-2.0,  # Explicit musical Bell restraint
        high_shelf_tilt_db_per_dec=-2.5,  # Explicit musical dark wash tilt
    )

    defined = CY4PresetConfig(
        name="cy4_defined_ride",
        description=(
            "CY4 Defined Ride: crisper tip articulation, controlled tighter wash, clear rhythmic stick ping. "
            "Not a clone of any specific commercial cymbal."
        ),
        radiation=replace(
            best_rcfg,
            mic_distance_m=max(0.55, round(best_rcfg.mic_distance_m * 0.78, 2)),
            high_freq_rolloff_hz=15500.0,
            high_freq_order=2.2,
        ),
        damping=replace(
            best_dcfg,
            base_decay_rate=round(best_dcfg.base_decay_rate * 1.28, 4),
            mid_decay_slope=round(best_dcfg.mid_decay_slope * 1.22, 4),
            low_freq_stand_boost=round(best_dcfg.low_freq_stand_boost * 1.35, 4),
            mode_decay_variation=0.15,
        ),
        hammering=VirtualHammeringParams(
            num_dimples=22,
            thickness_perturb_std=0.036,
            stiffness_prestress_std=0.058,
            dimple_width_norm=0.070,
            block_size=48,
            max_perturbed_modes=256,
            seed=777,
        ),
        hertz_stick=replace(
            best_sp,
            stick_mass_kg=round(best_sp.stick_mass_kg * 0.88, 4),
            contact_stiffness_base=round(best_sp.contact_stiffness_base * 1.75, 1),
            restitution_coeff=0.66,
        ),
        nonlinear=replace(nl_cfg, relaxation_factor=0.65),
        bell_radius_norm=0.19,
        bow_radius_norm=0.58,
        edge_radius_norm=0.94,
        stick_hardness_scale=1.18,
        bell_hardness_scale=1.08,
        light_contact_time_ms=0.22,
        reference_impulse_scale=0.115,
        output_gain=7.0,
        bell_level_trim_db=0.0,
        high_shelf_tilt_db_per_dec=1.5,  # Explicit musical presence tilt
    )

    save_cy4_preset(natural, ROOT / "presets" / "cy4_natural_ride.json")
    save_cy4_preset(dark, ROOT / "presets" / "cy4_dark_jazz_ride.json")
    save_cy4_preset(defined, ROOT / "presets" / "cy4_defined_ride.json")
    return {"natural": natural, "dark": dark, "defined": defined}


def _save_fixed_and_norm(audio: np.ndarray, fname: str, sr: int = 48000) -> tuple[Path, Path]:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    p_fix = WAV_DIR / fname
    p_norm = NORM_DIR / f"{Path(fname).stem}_norm_-1dBFS.wav"
    save_wav(p_fix, audio, sr)
    save_wav(p_norm, normalize_audio(audio, target_peak_dbfs=-1.0), sr)
    return p_fix, p_norm


def _render_cy3_baseline_bow_med() -> tuple[np.ndarray, float]:
    """Reproduce exact CY3 Combined model for Bow Medium (v=0.62, 4.0 s) for Group A comparison."""
    shell_json = json.loads((ROOT / "presets" / "cy2_shell_variable_thickness.json").read_text(encoding="utf-8"))
    geom = ShellGeometryParams(**shell_json["shell_geometry"])
    shell_res, _, _ = load_or_solve_shell_eigenmodes(geom, cache_dir=ROOT / "outputs" / "cache" / "shell_fem")
    full_bank = build_shell_modal_bank(
        shell_res, geom, sample_rate=48000, seed=42,
        dcfg=CY2DampingConfig(
            variant="mount_energy", base_decay_rate=0.72, freq_decay_slope=0.48, freq_decay_exponent=0.88,
            mode_decay_variation=0.14, low_freq_mount_boost=0.55, mount_energy_coeff=4.5, max_variation_sigma=0.35,
        ),
        rad_cfg=AcousticRadiationConfig(model="rayleigh_unbaffled", observer_elevation_deg=38.0),
    )
    bank_base = select_modes_cy2(full_bank, 512, "band_stratified_contribution", sample_rate=48000)
    bank_ham, _ = apply_virtual_hammering_perturbation(bank_base, VirtualHammeringParams())
    nl_cfg = NonlinearCouplingConfig(n_coupled_modes=64, strain_rank=20, relaxation_factor=0.70, oversample=2)
    coup, _, _ = build_or_load_physical_shell_coupling(
        shell_res, geom, bank_base, nl_cfg, cache_dir=ROOT / "outputs" / "cache" / "nonlinear"
    )
    sp = HertzStickParams(stick_mass_kg=0.011, contact_stiffness_base=2.8e8, restitution_coeff=0.62, max_impact_velocity_m_s=6.5)
    ev = [StrikeEvent(time_s=0.02, radius_norm=0.62, angle_rad=0.0, velocity=0.62, stick_hardness=0.65, position_name="bow")]
    t0 = time.perf_counter()
    audio, _, _ = render_combined_nonlinear_bidirectional(
        bank_ham, coup, ev, duration_s=4.0, sample_rate=48000, output_gain=3.2,
        shell_mass_kg=shell_res.meridian.mass_kg, stick_params=sp, exact_damped_prewarp=False,
    )
    return audio, time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CY4 experiments (single-thread, resumable).")
    parser.add_argument("--force", action="store_true", help="Re-render existing valid WAVs")
    args = parser.parse_args()

    t_start = time.perf_counter()
    progress = ProgressLogger(META_DIR / "cy4_progress.jsonl")
    cal_report = json.loads((META_DIR / "cy4_calibration_report.json").read_text(encoding="utf-8"))
    ref_report = json.loads((META_DIR / "cy4_reference_analysis.json").read_text(encoding="utf-8"))

    presets = build_final_cy4_presets(cal_report)
    systems = {
        key: build_cy4_calibrated_system(p, ROOT, sample_rate=48000, apply_hammering=True)
        for key, p in presets.items()
    }
    # Additional lightweight system: Linear Shell + Fresnel Acoustic Radiation + Bidir Hertz
    # (NO virtual hammering, NO nonlinear coupling — requested following CY3 C06 listening feedback!)
    systems["natural_no_hammer"] = build_cy4_calibrated_system(
        presets["natural"], ROOT, sample_rate=48000, apply_hammering=False
    )

    # Patterns (exact same event lists as CY1/CY2/CY3!)
    ev_swing, dur_swing = build_jazz_swing_pattern()
    ev_accent, dur_accent = build_accented_ride_pattern()
    ev_mixed, dur_mixed = build_soft_hard_mixed_pattern()
    ev_restrike, dur_restrike = build_lingering_restrike_pattern()

    # Define all 16 CY4 WAV render jobs
    jobs: list[dict[str, Any]] = [
        # Group A: Calibration comparison (4.0 s single hits)
        {"fname": "A01_cy3_baseline_bow_med.wav", "group": "A", "kind": "cy3_baseline", "dur": 4.0,
         "desc": "CY3 Combined Baseline: Bow Medium (v=0.62)"},
        {"fname": "A02_cy4_calibrated_bow_soft.wav", "group": "A", "preset": "natural", "tier": "full", "dur": 4.0,
         "events": [StrikeEvent(0.02, 0.62, 0.0, 0.28, 0.62, "bow")],
         "desc": "CY4 Calibrated Natural Ride (Full): Bow Soft (v=0.28)"},
        {"fname": "A03_cy4_calibrated_bow_med.wav", "group": "A", "preset": "natural", "tier": "full", "dur": 4.0,
         "events": [StrikeEvent(0.02, 0.62, 0.0, 0.62, 0.62, "bow")],
         "desc": "CY4 Calibrated Natural Ride (Full): Bow Medium (v=0.62)"},
        {"fname": "A04_cy4_calibrated_bow_hard.wav", "group": "A", "preset": "natural", "tier": "full", "dur": 4.0,
         "events": [StrikeEvent(0.02, 0.62, 0.0, 0.95, 0.65, "bow")],
         "desc": "CY4 Calibrated Natural Ride (Full): Bow Hard (v=0.95)"},
        {"fname": "A05_cy4_calibrated_bell_med.wav", "group": "A", "preset": "natural", "tier": "full", "dur": 4.0,
         "events": [StrikeEvent(0.02, 0.17, 0.0, 0.62, 0.62, "bell")],
         "desc": "CY4 Calibrated Natural Ride (Full): Bell Medium (v=0.62)"},
        {"fname": "A06_cy4_calibrated_edge_med.wav", "group": "A", "preset": "natural", "tier": "full", "dur": 4.0,
         "events": [StrikeEvent(0.02, 0.94, 0.0, 0.62, 0.62, "edge")],
         "desc": "CY4 Calibrated Natural Ride (Full): Edge Medium (v=0.62)"},
        # Group B: Engine Configuration Comparison (Light / Standard / Full on Jazz Swing)
        {"fname": "B01_cy4_light_jazz_swing.wav", "group": "B", "preset": "natural", "tier": "light", "dur": dur_swing,
         "events": ev_swing, "desc": "CY4 Light Engine (Linear+Fresnel+Hammering+Unidir): Jazz Swing"},
        {"fname": "B02_cy4_standard_jazz_swing.wav", "group": "B", "preset": "natural", "tier": "standard", "dur": dur_swing,
         "events": ev_swing, "desc": "CY4 Standard Engine (Light + Bidir Hertz): Jazz Swing"},
        {"fname": "B03_cy4_full_jazz_swing.wav", "group": "B", "preset": "natural", "tier": "full", "dur": dur_swing,
         "events": ev_swing, "desc": "CY4 Full Engine (Standard + SAV Nonlinear): Jazz Swing"},
        {"fname": "B04_cy4_minimal_hertz_jazz_swing.wav", "group": "B", "preset": "natural", "sys_key": "natural_no_hammer",
         "tier": "standard", "bench_key": "minimal_hertz", "dur": dur_swing,
         "events": ev_swing, "desc": "CY4 Minimal-Hertz (Linear Shell + Fresnel Radiation + Bidir Hertz; NO Hammering, NO NL): Jazz Swing"},
        # Group C: Timbre Preset Comparison (Full Engine on identical Jazz Swing)
        {"fname": "C01_preset_natural_ride_jazz_swing.wav", "group": "C", "preset": "natural", "tier": "full", "dur": dur_swing,
         "events": ev_swing, "desc": "CY4 Preset — Natural Ride (Full): Jazz Swing", "reuse_from": "B03_cy4_full_jazz_swing.wav"},
        {"fname": "C02_preset_dark_jazz_ride_jazz_swing.wav", "group": "C", "preset": "dark", "tier": "full", "dur": dur_swing,
         "events": ev_swing, "desc": "CY4 Preset — Dark Jazz Ride (Full): Jazz Swing"},
        {"fname": "C03_preset_defined_ride_jazz_swing.wav", "group": "C", "preset": "defined", "tier": "full", "dur": dur_swing,
         "events": ev_swing, "desc": "CY4 Preset — Defined Ride (Full): Jazz Swing"},
        # Group D: Musical Performance Patterns (identical events to CY1/CY2/CY3)
        {"fname": "D01_cy4_natural_accented_ride.wav", "group": "D", "preset": "natural", "tier": "full", "dur": dur_accent,
         "events": ev_accent, "desc": "CY4 Natural Ride (Full): Accented Ride (Bell/Bow balance test)"},
        {"fname": "D02_cy4_natural_soft_hard_mixed.wav", "group": "D", "preset": "natural", "tier": "full", "dur": dur_mixed,
         "events": ev_mixed, "desc": "CY4 Natural Ride (Full): Soft/Hard Mixed"},
        {"fname": "D03_cy4_natural_lingering_restrikes.wav", "group": "D", "preset": "natural", "tier": "full", "dur": dur_restrike,
         "events": ev_restrike, "desc": "CY4 Natural Ride (Full): Lingering Re-Strikes"},
        {"fname": "D04_cy4_dark_jazz_accented_ride.wav", "group": "D", "preset": "dark", "tier": "full", "dur": dur_accent,
         "events": ev_accent, "desc": "CY4 Dark Jazz Ride (Full): Accented Ride"},
        {"fname": "D05_cy4_minimal_hertz_lingering_restrikes.wav", "group": "D", "preset": "natural", "sys_key": "natural_no_hammer",
         "tier": "standard", "dur": dur_restrike,
         "events": ev_restrike, "desc": "CY4 Minimal-Hertz (NO Hammering, NO NL): Lingering Re-Strikes (C06 counterpart)"},
    ]

    rendered_audio: dict[str, np.ndarray] = {}
    wav_records: list[dict[str, Any]] = []
    prev_report_path = META_DIR / "cy4_report.json"
    prev_report = json.loads(prev_report_path.read_text(encoding="utf-8")) if prev_report_path.exists() else {}
    engine_benchmarks: dict[str, Any] = dict(prev_report.get("engine_benchmarks_jazz_swing", {}))
    prev_by_file = {r["file"]: r for r in prev_report.get("wav_files", [])}
    detailed_by_name: dict[str, dict[str, Any]] = {}

    for job in jobs:
        fname = job["fname"]
        p_fix = WAV_DIR / fname
        p_norm = NORM_DIR / f"{Path(fname).stem}_norm_-1dBFS.wav"

        reused = False
        render_s: float | None = None
        sav_info: dict[str, Any] | None = None
        stick_info: dict[str, Any] | None = None

        if "reuse_from" in job and job["reuse_from"] in rendered_audio:
            audio = rendered_audio[job["reuse_from"]]
            _save_fixed_and_norm(audio, fname)
            reused = True
            render_s = engine_benchmarks.get("full", {}).get("render_time_s")
        elif not args.force and is_valid_wav_file(p_fix) and is_valid_wav_file(p_norm):
            audio, _ = read_wav(p_fix)
            reused = True
            prev_rec = prev_by_file.get(f"outputs/wav/cy4/{fname}", {})
            render_s = prev_rec.get("render_time_s")
            sav_info = prev_rec.get("sav_info")
            stick_info = prev_rec.get("stick_info")
            print(f"[SKIP cached] {fname}", flush=True)
        else:
            print(f"[RENDER] {fname} ({job['desc']})...", flush=True)
            progress.log(fname, "started")
            if job.get("kind") == "cy3_baseline":
                audio, render_s = _render_cy3_baseline_bow_med()
            else:
                pk = job["preset"]
                sk = job.get("sys_key", pk)
                tier = job["tier"]
                res = render_cy4_engine(systems[sk], presets[pk], job["events"], duration_s=job["dur"], tier=tier)
                audio = res["audio"]
                render_s = float(res["render_time_s"])
                if res["sav_result"] is not None:
                    sav_info = {
                        "peak_v_nl_ratio": round(float(res["sav_result"].peak_v_nl_ratio), 5),
                        "rel_energy_balance_err": float(res["sav_result"].rel_energy_balance_err),
                        "sav_min_arg": round(float(res["sav_result"].sav_min_arg), 5),
                    }
                if res["stick_diagnostics"] is not None:
                    dgs = res["stick_diagnostics"]
                    stick_info = {
                        "num_strikes": len(dgs),
                        "total_bounces": sum(d.num_contact_bounces for d in dgs),
                        "min_force_n": min(d.min_force_n for d in dgs),
                        "mean_impulse_ns": round(float(np.mean([d.total_impulse_ns for d in dgs])), 4),
                        "mean_contact_ms": round(float(np.mean([d.contact_duration_ms for d in dgs])), 3),
                    }
                if job["group"] == "B":
                    rt_now = inspect_blas_runtime()
                    bkey = job.get("bench_key", tier)
                    engine_benchmarks[bkey] = {
                        "duration_s": round(job["dur"], 3),
                        "render_time_s": round(render_s, 4),
                        "rtf": round(render_s / job["dur"], 4),
                        "os_threads": rt_now["os_threads"],
                        "rss_mb": rt_now["rss_mb"],
                    }
            _save_fixed_and_norm(audio, fname)
            progress.log(fname, "completed", render_time_s=round(render_s or 0.0, 3))

        rendered_audio[fname] = audio
        det = analyze_cymbal_recording_detailed(audio, 48000, label=fname, run_esprit=(job["group"] == "A"))
        detailed_by_name[fname] = det

        wav_records.append(
            {
                "file": f"outputs/wav/cy4/{fname}",
                "normalized_copy": f"outputs/wav/cy4/normalized/{Path(fname).stem}_norm_-1dBFS.wav",
                "group": job["group"],
                "description": job["desc"],
                "reused_cache": reused,
                "render_time_s": round(render_s, 4) if render_s is not None else None,
                "basic": det["basic"],
                "attack": det["attack"],
                "flux_wash_tail": det["flux_wash_tail"],
                "macro_bands": det["third_octave"]["macro_bands"],
                "sav_info": sav_info,
                "stick_info": stick_info,
            }
        )

    # =========================================================================
    # Generate CY4 Comparison Plots
    # =========================================================================
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Real Reference vs CY3 vs CY4 Calibrated Bow (1/3-octave energy & T60)
    plot_reference_comparison_panel(
        [
            ("Ref: DRSKit F602 OHR Bow Med", ref_report["references"]["drskit_ohr_bow_med"]["analysis"]),
            ("Ref: AVL Sabian AAX 20\" Bow Med", ref_report["references"]["avl_aax20_bow_med"]["analysis"]),
            ("Ref: AVL Zildjian A 24\" (Hold-Out)", ref_report["references"]["avl_zila24_bow_med"]["analysis"]),
            ("CY3 Baseline Bow Med", detailed_by_name["A01_cy3_baseline_bow_med.wav"]),
            ("CY4 Calibrated Bow Med", detailed_by_name["A03_cy4_calibrated_bow_med.wav"]),
            ("CY4 Calibrated Bow Hard", detailed_by_name["A04_cy4_calibrated_bow_hard.wav"]),
        ],
        title="CY4 Calibration Result: Real Rides vs CY3 vs CY4 Calibrated (1/3-Octave Spectrum & T60)",
        out_path=PLOT_DIR / "cy4_calibrated_vs_references_bow.png",
    )

    # 2. Real Reference vs CY4 Bell & Edge 1/3-octave
    plot_reference_comparison_panel(
        [
            ("Ref: DRSKit OHR Bell Tip", ref_report["references"]["drskit_ohr_bell_tip_med"]["analysis"]),
            ("Ref: AVL AAX 20\" Bell", ref_report["references"]["avl_aax20_bell_med"]["analysis"]),
            ("CY3 Combined Bell Med", ref_report["synth_baselines"]["cy3_bell_med_combined"]["analysis"]),
            ("CY4 Calibrated Bell Med", detailed_by_name["A05_cy4_calibrated_bell_med.wav"]),
            ("CY4 Calibrated Edge Med", detailed_by_name["A06_cy4_calibrated_edge_med.wav"]),
        ],
        title="CY4 Calibration Result: Bell & Edge vs Real References (1/3-Octave Spectrum & T60)",
        out_path=PLOT_DIR / "cy4_calibrated_vs_references_bell_edge.png",
    )

    # 3. Light vs Minimal-Hertz vs Standard vs Full & 3 Timbre Presets spectrum overlay
    plot_multi_spectrum_comparison(
        [
            ("Light (Linear+Fresnel+Hammering)", normalize_audio(rendered_audio["B01_cy4_light_jazz_swing.wav"], -1.0)),
            ("Minimal-Hertz (Linear+Fresnel+Hertz)", normalize_audio(rendered_audio["B04_cy4_minimal_hertz_jazz_swing.wav"], -1.0)),
            ("Standard (+Hammering+Hertz)", normalize_audio(rendered_audio["B02_cy4_standard_jazz_swing.wav"], -1.0)),
            ("Full (+SAV Nonlinear)", normalize_audio(rendered_audio["B03_cy4_full_jazz_swing.wav"], -1.0)),
            ("Preset: Dark Jazz Ride", normalize_audio(rendered_audio["C02_preset_dark_jazz_ride_jazz_swing.wav"], -1.0)),
            ("Preset: Defined Ride", normalize_audio(rendered_audio["C03_preset_defined_ride_jazz_swing.wav"], -1.0)),
        ],
        sample_rate=48000,
        title="CY4 Engine Tiers (Light/Minimal-Hertz/Standard/Full) & Timbre Presets (Jazz Swing, Normalized)",
        out_path=PLOT_DIR / "cy4_tiers_and_presets_spectrum.png",
    )

    # 4. Overview diagnostic plots for CY4 Natural Accented Ride & CY4 Full Jazz Swing
    plot_audio_overview(
        rendered_audio["D01_cy4_natural_accented_ride.wav"],
        48000,
        title="CY4 Calibrated Natural Ride (Full) — Accented Ride (Bell/Bow Balanced)",
        out_path=PLOT_DIR / "cy4_overview_natural_accented_ride.png",
    )
    plot_audio_overview(
        rendered_audio["B03_cy4_full_jazz_swing.wav"],
        48000,
        title="CY4 Calibrated Natural Ride (Full) — Jazz Swing Ride",
        out_path=PLOT_DIR / "cy4_overview_full_jazz_swing.png",
    )

    # Compute CY4 calibrated Bell/Bow/Edge relative levels on Group A
    a_bow = detailed_by_name["A03_cy4_calibrated_bow_med.wav"]["basic"]
    a_bell = detailed_by_name["A05_cy4_calibrated_bell_med.wav"]["basic"]
    a_edge = detailed_by_name["A06_cy4_calibrated_edge_med.wav"]["basic"]
    calibrated_zone_ratios = {
        "bell_minus_bow_peak_db": round(a_bell["peak_dbfs"] - a_bow["peak_dbfs"], 2),
        "bell_minus_bow_rms_db": round(a_bell["rms_dbfs"] - a_bow["rms_dbfs"], 2),
        "edge_minus_bow_peak_db": round(a_edge["peak_dbfs"] - a_bow["peak_dbfs"], 2),
        "edge_minus_bow_rms_db": round(a_edge["rms_dbfs"] - a_bow["rms_dbfs"], 2),
    }

    rt_end = inspect_blas_runtime()
    any_clipped = any(r["basic"]["clipped"] for r in wav_records)
    any_nonfinite = any(not r["basic"]["all_finite"] for r in wav_records)

    final_report = {
        "version": __version__,
        "phase": "CY4",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "runtime_limits": rt_end,
        "any_clipped": any_clipped,
        "any_nonfinite": any_nonfinite,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "calibrated_zone_ratios_full_med": calibrated_zone_ratios,
        "engine_benchmarks_jazz_swing": engine_benchmarks,
        "wav_files": wav_records,
        "plot_files": sorted(str(p.relative_to(ROOT)) for p in PLOT_DIR.glob("*.png")),
    }
    atomic_write_json(META_DIR / "cy4_report.json", final_report)
    print(f"\nCY4 run finished in {final_report['total_elapsed_s']}s | clipped={any_clipped} | nonfinite={any_nonfinite}", flush=True)
    print("Calibrated zone ratios (Full, Med v=0.62):", json.dumps(calibrated_zone_ratios))
    print("Engine benchmarks:", json.dumps(engine_benchmarks, indent=2))


if __name__ == "__main__":
    main()
