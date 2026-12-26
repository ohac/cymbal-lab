#!/usr/bin/env python3
"""Resumable, single-thread-limited CY5 experiment runner.

Covers:
  --stage ride_audit : CY3 vs CY4 continuous-strike comparison (incl. CY4 Standard Lingering Restrikes),
                       parametric Ride sweep (diameter/thickness/bell/hardness), Bright & CY3 Classic Ride WAVs,
                       and Rust/WASM-ready CompiledCymbalArtifact serialization check.
  --stage crash      : Real Crash reference analysis (analysis-only), 16" Thin & 18" Medium Crash compilation,
                       Soft/Med/Hard Linear vs Nonlinear comparison, and Crash WAVs.
  --stage hihat      : Real Hi-Hat reference analysis (analysis-only), 14" Dual-Shell Hi-Hat compilation,
                       Closed / Half-Open / Open / Pedal Chick / Open->Closed+Choke / 8th-16th groove WAVs.
  --stage combo      : Combined Ride + Crash + Hi-Hat short performance WAV + all plots + cy5_report.json.
  --stage all        : Run all stages sequentially.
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
from cymbal_lab.cache import ProgressLogger, atomic_write_json, is_valid_wav_file
from cymbal_lab.engine import (
    ComputeQualityConfig,
    build_cy5_preset_library,
    compile_cymbal,
    render_cymbal,
    save_compiled_artifact,
)
from cymbal_lab.hihat import (
    HiHatPairParams,
    PedalControlPoint,
    compile_hihat_pair,
    render_hihat_events,
)
from cymbal_lab.reference_analysis import (
    analyze_cymbal_recording_detailed,
    load_reference_audio,
    plot_reference_comparison_panel,
)
from cymbal_lab.synth import normalize_audio

sys.path.insert(0, str(ROOT / "experiments"))
from run_cy1 import (
    build_accented_ride_pattern,
    build_jazz_swing_pattern,
    build_lingering_restrike_pattern,
)

SOUNDS_DIR = Path("/home/ohashi/link.restic/afzwk-suoha/dtm_2012-2017/sounds")
WAV_DIR = ROOT / "outputs" / "wav" / "cy5"
NORM_DIR = WAV_DIR / "normalized"
PLOT_DIR = ROOT / "outputs" / "plots" / "cy5"
META_DIR = ROOT / "outputs" / "metadata"
ART_DIR = ROOT / "outputs" / "cache" / "compiled_artifacts"


def _save_pair(audio: np.ndarray, fname: str, sr: int = 48000) -> tuple[Path, Path]:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    p_fix = WAV_DIR / fname
    p_norm = NORM_DIR / f"{Path(fname).stem}_norm_-1dBFS.wav"
    save_wav(p_fix, audio, sr)
    save_wav(p_norm, normalize_audio(audio, target_peak_dbfs=-1.0), sr)
    return p_fix, p_norm


def _summarize_audio(audio: np.ndarray, fname: str, desc: str, render_s: float | None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    det = analyze_cymbal_recording_detailed(audio, 48000, label=fname, run_esprit=False)
    rec: dict[str, Any] = {
        "file": f"outputs/wav/cy5/{fname}",
        "normalized_copy": f"outputs/wav/cy5/normalized/{Path(fname).stem}_norm_-1dBFS.wav",
        "description": desc,
        "render_time_s": round(render_s, 4) if render_s is not None else None,
        "basic": det["basic"],
        "attack": det["attack"],
        "flux_wash_tail": det["flux_wash_tail"],
        "macro_bands": det["third_octave"]["macro_bands"],
    }
    if extra:
        rec.update(extra)
    return rec


def run_stage_ride_audit(presets: dict[str, Any], progress: ProgressLogger) -> dict[str, Any]:
    print("\n=== CY5 Stage 1: Ride Continuous-Strike Audit, Presets & Parametric Sweep ===", flush=True)
    t0 = time.perf_counter()
    ev_swing, dur_swing = build_jazz_swing_pattern()
    ev_accent, dur_accent = build_accented_ride_pattern()
    ev_restrike, dur_restrike = build_lingering_restrike_pattern()

    q_full = ComputeQualityConfig(tier="full", linear_mode_count=512, nonlinear_mode_count=64, svd_rank=24, oversample=2)
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)

    art_cy3 = compile_cymbal(presets["cy5_ride_cy3_classic"], q_full, ROOT)
    art_nat = compile_cymbal(presets["cy5_ride_natural"], q_full, ROOT)
    art_bright = compile_cymbal(presets["cy5_ride_bright"], q_full, ROOT)

    # Export Rust/WASM-ready serialized compiled artifacts
    npz_nat, meta_nat = save_compiled_artifact(art_nat, ART_DIR)
    npz_brt, meta_brt = save_compiled_artifact(art_bright, ART_DIR)
    serialized_info = {
        "natural_manifest": json.loads(meta_nat.read_text(encoding="utf-8")),
        "bright_manifest": json.loads(meta_brt.read_text(encoding="utf-8")),
    }

    # 1. Systematic CY3 vs CY4 continuous-strike comparison on identical Lingering Restrikes & Jazz Swing
    continuous_cmp: dict[str, Any] = {}
    for label, art, tier, evs, dur in [
        ("cy3_classic_min_hertz_restrikes", art_cy3, "minimal_hertz", ev_restrike, dur_restrike),
        ("cy3_classic_standard_restrikes", art_cy3, "standard", ev_restrike, dur_restrike),
        ("cy4_natural_min_hertz_restrikes", art_nat, "minimal_hertz", ev_restrike, dur_restrike),
        ("cy4_natural_standard_restrikes", art_nat, "standard", ev_restrike, dur_restrike),
        ("cy3_classic_min_hertz_swing", art_cy3, "minimal_hertz", ev_swing, dur_swing),
        ("cy3_classic_standard_swing", art_cy3, "standard", ev_swing, dur_swing),
        ("cy4_natural_min_hertz_swing", art_nat, "minimal_hertz", ev_swing, dur_swing),
        ("cy4_natural_standard_swing", art_nat, "standard", ev_swing, dur_swing),
    ]:
        res = render_cymbal(art, evs, dur, tier_override=tier)  # type: ignore[arg-type]
        det = analyze_cymbal_recording_detailed(res["audio"], 48000, label=label, run_esprit=False)
        dgs = res["stick_diagnostics"] or []
        mb = det["third_octave"]["macro_bands"]
        continuous_cmp[label] = {
            "render_time_s": round(res["render_time_s"], 4),
            "centroid_hz": round(det["basic"]["global_spectral_centroid_hz"], 1),
            "wash_centroid_hz": round(det["basic"]["wash_spectral_centroid_hz"], 1),
            "low_plus_lowmid_pct": round(mb["Low (100-400 Hz)"]["energy_share_pct"] + mb["Low-Mid (400-1.2 kHz)"]["energy_share_pct"], 2),
            "highmid_plus_air_pct": round(mb["High-Mid (3.5-8 kHz)"]["energy_share_pct"] + mb["Air/Shimmer (8-20 kHz)"]["energy_share_pct"], 2),
            "mean_contact_ms": round(float(np.mean([d.contact_duration_ms for d in dgs])), 3) if dgs else None,
            "mean_impulse_ns": round(float(np.mean([d.total_impulse_ns for d in dgs])), 4) if dgs else None,
            "total_bounces": sum(d.num_contact_bounces for d in dgs) if dgs else 0,
            "tail_mod_rms_pct": round(det["flux_wash_tail"].get("tail_mod_rms_pct", 0.0), 1),
            "tail_max_autocorr_r": round(det["flux_wash_tail"].get("tail_max_autocorr_r", 0.0), 3),
        }

    # Check velocity-dependent nonlinear contribution on CY4 Natural Ride (Soft/Med/Hard Bow, 1.5 s)
    nl_vel_ride = []
    for v_name, vel in [("soft", 0.28), ("medium", 0.62), ("hard", 0.95)]:
        ev1 = [StrikeEvent(0.02, 0.62, 0.0, vel, 0.62, "bow")]
        r_lin = render_cymbal(art_nat, ev1, 1.5, tier_override="standard")
        r_nl = render_cymbal(art_nat, ev1, 1.5, tier_override="full")
        spec_l = np.abs(np.fft.rfft(r_lin["audio"]))
        spec_n = np.abs(np.fft.rfft(r_nl["audio"]))
        rel_diff = float(np.linalg.norm(spec_n - spec_l) / max(float(np.linalg.norm(spec_l)), 1e-12))
        nl_vel_ride.append(
            {
                "velocity_label": v_name,
                "velocity": vel,
                "peak_v_nl_ratio": round(float(r_nl["sav_result"].peak_v_nl_ratio), 5),
                "spec_rel_l2_nl_vs_lin": round(rel_diff, 4),
                "impulse_ns": round(r_nl["stick_diagnostics"][0].total_impulse_ns, 4),
            }
        )

    # 2. Small parametric Ride sweep (Diameter, Thickness, Bell height, Stick hardness)
    print("  Running parametric Ride sweep (diameter, thickness, bell height, stick hardness)...", flush=True)
    base_spec = presets["cy5_ride_natural"]
    param_sweep: list[dict[str, Any]] = []
    sweep_cases = [
        ("baseline_20in", base_spec),
        ("diameter_18in", replace(base_spec, name="sweep_d18", shell=replace(base_spec.shell, outer_diameter_m=0.4572))),
        ("diameter_22in", replace(base_spec, name="sweep_d22", shell=replace(base_spec.shell, outer_diameter_m=0.5588))),
        ("thickness_minus20pct", replace(base_spec, name="sweep_thin", shell=replace(
            base_spec.shell,
            thickness_bell_m=base_spec.shell.thickness_bell_m * 0.80,
            thickness_bow_m=base_spec.shell.thickness_bow_m * 0.80,
            thickness_edge_m=base_spec.shell.thickness_edge_m * 0.80,
        ))),
        ("thickness_plus20pct", replace(base_spec, name="sweep_thick", shell=replace(
            base_spec.shell,
            thickness_bell_m=base_spec.shell.thickness_bell_m * 1.20,
            thickness_bow_m=base_spec.shell.thickness_bow_m * 1.20,
            thickness_edge_m=base_spec.shell.thickness_edge_m * 1.20,
        ))),
        ("bell_height_18mm", replace(base_spec, name="sweep_bell18", shell=replace(base_spec.shell, bell_height_m=0.018))),
        ("bell_height_32mm", replace(base_spec, name="sweep_bell32", shell=replace(base_spec.shell, bell_height_m=0.032))),
        ("stick_soft_0p35", replace(base_spec, name="sweep_h035", strike_zones=replace(base_spec.strike_zones, stick_hardness_scale=0.56))),
        ("stick_hard_0p90", replace(base_spec, name="sweep_h090", strike_zones=replace(base_spec.strike_zones, stick_hardness_scale=1.40))),
    ]
    for cname, cspec in sweep_cases:
        art_s = compile_cymbal(cspec, q_std, ROOT, build_nonlinear=False)
        ev_bow = [StrikeEvent(0.02, 0.62, 0.0, 0.65, 0.62, "bow")]
        ev_bell = [StrikeEvent(0.02, 0.20, 0.0, 0.65, 0.62, "bell")]
        rb = render_cymbal(art_s, ev_bow, 2.0, tier_override="standard")
        rl = render_cymbal(art_s, ev_bell, 2.0, tier_override="standard")
        db = analyze_cymbal_recording_detailed(rb["audio"], 48000, run_esprit=False)
        dl = analyze_cymbal_recording_detailed(rl["audio"], 48000, run_esprit=False)
        param_sweep.append(
            {
                "case": cname,
                "mass_kg": art_s.compile_stats["shell_mass_kg"],
                "fundamental_hz": art_s.compile_stats["fundamental_hz"],
                "bow_centroid_hz": round(db["basic"]["global_spectral_centroid_hz"], 1),
                "bell_centroid_hz": round(dl["basic"]["global_spectral_centroid_hz"], 1),
                "bell_minus_bow_rms_db": round(dl["basic"]["rms_dbfs"] - db["basic"]["rms_dbfs"], 2),
                "bow_contact_ms": round(rb["stick_diagnostics"][0].contact_duration_ms, 3),
            }
        )

    # 3. Generate Ride comparison WAVs
    ride_wavs: list[dict[str, Any]] = []
    ride_jobs = [
        ("R01_cy3_classic_ride_jazz_swing.wav", art_cy3, "standard", ev_swing, dur_swing,
         "CY5 CY3 Classic Ride (Standard): Jazz Swing (bright/crisp CY3 compatibility)"),
        ("R02_cy4_natural_standard_lingering_restrikes.wav", art_nat, "standard", ev_restrike, dur_restrike,
         "CY5 CY4 Natural Ride (Standard): Lingering Re-Strikes (newly requested comparison vs D03/D05)"),
        ("R03_cy5_bright_ride_jazz_swing.wav", art_bright, "standard", ev_swing, dur_swing,
         "CY5 Bright Ride (Standard): Jazz Swing (physically thicker/higher-arch bright ride)"),
        ("R04_cy5_bright_ride_accented.wav", art_bright, "full", ev_accent, dur_accent,
         "CY5 Bright Ride (Full): Accented Ride"),
        ("R05_cy3_classic_standard_lingering_restrikes.wav", art_cy3, "standard", ev_restrike, dur_restrike,
         "CY5 CY3 Classic Ride (Standard): Lingering Re-Strikes (direct A/B vs CY4 R02)"),
    ]
    audio_map: dict[str, np.ndarray] = {}
    for fname, art, tier, evs, dur, desc in ride_jobs:
        p_fix = WAV_DIR / fname
        p_norm = NORM_DIR / f"{Path(fname).stem}_norm_-1dBFS.wav"
        if is_valid_wav_file(p_fix) and is_valid_wav_file(p_norm):
            audio, _ = read_wav(p_fix)
            r_s = None
            extra = {"reused_cache": True, "tier": tier}
            print(f"  [SKIP cached] {fname}", flush=True)
        else:
            print(f"  [RENDER] {fname}...", flush=True)
            res = render_cymbal(art, evs, dur, tier_override=tier)  # type: ignore[arg-type]
            audio = res["audio"]
            r_s = res["render_time_s"]
            _save_pair(audio, fname)
            extra = {"reused_cache": False, "tier": tier}
            if res["sav_result"] is not None:
                extra["sav_peak_v_nl_ratio"] = round(float(res["sav_result"].peak_v_nl_ratio), 5)
                extra["sav_rel_energy_err"] = float(res["sav_result"].rel_energy_balance_err)
            progress.log(fname, "completed", render_time_s=round(r_s, 3))
        audio_map[fname] = audio
        ride_wavs.append(_summarize_audio(audio, fname, desc, r_s, extra))

    # Plot Ride Preset spectrum comparison
    plot_multi_spectrum_comparison(
        [
            ("CY3 Classic Ride (R01)", normalize_audio(audio_map["R01_cy3_classic_ride_jazz_swing.wav"], -1.0)),
            ("CY5 Bright Ride (R03)", normalize_audio(audio_map["R03_cy5_bright_ride_jazz_swing.wav"], -1.0)),
            ("CY4 Natural Ride (Ref B02)", normalize_audio(read_wav(ROOT / "outputs/wav/cy4/B02_cy4_standard_jazz_swing.wav")[0], -1.0)),
            ("CY4 Dark Jazz (Ref C02)", normalize_audio(read_wav(ROOT / "outputs/wav/cy4/C02_preset_dark_jazz_ride_jazz_swing.wav")[0], -1.0)),
        ],
        48000,
        title="CY5 Ride Preset Family Comparison (Jazz Swing, 1/12-Octave Normalized)",
        out_path=PLOT_DIR / "cy5_ride_presets_comparison.png",
    )

    return {
        "continuous_cy3_vs_cy4": continuous_cmp,
        "ride_nl_velocity_contribution": nl_vel_ride,
        "parametric_ride_sweep": param_sweep,
        "serialized_artifacts": serialized_info,
        "wavs": ride_wavs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_stage_crash(presets: dict[str, Any], progress: ProgressLogger) -> dict[str, Any]:
    print("\n=== CY5 Stage 2: Crash Cymbal (16\" Thin & 18\" Medium) + Nonlinear Analysis ===", flush=True)
    t0 = time.perf_counter()

    # 1. Analyze real Crash references (analysis-only, zero audio copied!)
    crash_refs: dict[str, Any] = {}
    ref_items = [
        ("drskit_crash_left_ohr_hard", "DRSKit2_0_1.zip", "DRSKit2_0_1/Crash_left_shank/samples/10-Crash_left_shank.wav", 6,
         "DRSKit 2.0.1 (CC BY-NC 3.0) Paiste Giant Beat Crash, OHR Rode NT5"),
        ("avl_sabian_aa16_crash_hard", "AVL-BlackPearl-5-1.0.h2drumkit", "AVL-BlackPearl-5-1.0/49-SabianAA16Crash-5.wav", None,
         "AVL-BlackPearl (GPL) Sabian AA 16\" Crash, Mono 44.1 kHz"),
        ("avl_sabian_aax17_crash_hard", "AVL-BlackPearl-5-1.0.h2drumkit", "AVL-BlackPearl-5-1.0/57-SabianAAX17Crash-5.wav", None,
         "AVL-BlackPearl (GPL) Sabian AAX 17\" Crash, Mono 44.1 kHz"),
    ]
    for rid, arch, mem, ch, desc in ref_items:
        ld = load_reference_audio(SOUNDS_DIR / arch, member=mem, channel_index=ch)
        det = analyze_cymbal_recording_detailed(ld.audio, ld.sample_rate, label=rid, run_esprit=False)
        crash_refs[rid] = {"description": desc, "sha256": ld.sha256, "orig_sr": ld.orig_sample_rate, "analysis": det}

    # 2. Compile 16" Thin Crash & 18" Medium Crash using shared unified engine
    q_full = ComputeQualityConfig(tier="full", linear_mode_count=512, nonlinear_mode_count=64, svd_rank=24, oversample=2)
    art_c16 = compile_cymbal(presets["cy5_crash_16_thin"], q_full, ROOT)
    art_c18 = compile_cymbal(presets["cy5_crash_18_medium"], q_full, ROOT)
    save_compiled_artifact(art_c16, ART_DIR)
    save_compiled_artifact(art_c18, ART_DIR)

    # 3. Soft / Medium / Hard Linear vs Nonlinear comparison on 16" Thin Crash (Edge strike)
    nl_comparison: list[dict[str, Any]] = []
    for v_lbl, vel in [("soft", 0.30), ("medium", 0.62), ("hard", 0.95)]:
        ev = [StrikeEvent(0.02, 0.93, 0.0, vel, 0.68, "edge")]
        r_lin = render_cymbal(art_c16, ev, 2.5, tier_override="standard")
        r_nl = render_cymbal(art_c16, ev, 2.5, tier_override="full")
        dl = analyze_cymbal_recording_detailed(r_lin["audio"], 48000, run_esprit=False)
        dn = analyze_cymbal_recording_detailed(r_nl["audio"], 48000, run_esprit=False)
        sp_l = np.abs(np.fft.rfft(r_lin["audio"]))
        sp_n = np.abs(np.fft.rfft(r_nl["audio"]))
        spec_diff = float(np.linalg.norm(sp_n - sp_l) / max(float(np.linalg.norm(sp_l)), 1e-12))
        nl_comparison.append(
            {
                "velocity_label": v_lbl,
                "velocity": vel,
                "lin_centroid_hz": round(dl["basic"]["global_spectral_centroid_hz"], 1),
                "nl_centroid_hz": round(dn["basic"]["global_spectral_centroid_hz"], 1),
                "lin_wash_centroid_hz": round(dl["basic"]["wash_spectral_centroid_hz"], 1),
                "nl_wash_centroid_hz": round(dn["basic"]["wash_spectral_centroid_hz"], 1),
                "lin_hi_wash_to_lo": round(dl["flux_wash_tail"].get("hi_wash_to_lo_ratio_early", 0.0), 3),
                "nl_hi_wash_to_lo": round(dn["flux_wash_tail"].get("hi_wash_to_lo_ratio_early", 0.0), 3),
                "lin_rms_dbfs": round(dl["basic"]["rms_dbfs"], 2),
                "nl_rms_dbfs": round(dn["basic"]["rms_dbfs"], 2),
                "peak_v_nl_ratio": round(float(r_nl["sav_result"].peak_v_nl_ratio), 5),
                "sav_rel_energy_err": float(r_nl["sav_result"].rel_energy_balance_err),
                "spec_rel_l2_nl_vs_lin": round(spec_diff, 4),
            }
        )
        print(f"  16\" Crash {v_lbl:6s}: peak_Vnl={nl_comparison[-1]['peak_v_nl_ratio']:.4f}, "
              f"spec_diff={spec_diff:.3f}, Cent {dl['basic']['global_spectral_centroid_hz']:.0f}->{dn['basic']['global_spectral_centroid_hz']:.0f} Hz", flush=True)

    # 4. Generate Crash listening WAVs (4.5 s full decay)
    crash_wavs: list[dict[str, Any]] = []
    crash_jobs = [
        ("K01_crash16_thin_soft_full.wav", art_c16, "full", [StrikeEvent(0.02, 0.93, 0.0, 0.32, 0.65, "edge")], 4.0,
         "CY5 16\" Thin Crash (Full NL): Soft Edge Strike (v=0.32)"),
        ("K02_crash16_thin_hard_linear.wav", art_c16, "standard", [StrikeEvent(0.02, 0.93, 0.0, 0.95, 0.70, "edge")], 4.5,
         "CY5 16\" Thin Crash (Standard Linear): Hard Edge Strike (v=0.95)"),
        ("K03_crash16_thin_hard_nonlinear.wav", art_c16, "full", [StrikeEvent(0.02, 0.93, 0.0, 0.95, 0.70, "edge")], 4.5,
         "CY5 16\" Thin Crash (Full Nonlinear SAV): Hard Edge Strike (v=0.95, direct A/B vs K02)"),
        ("K04_crash18_medium_hard_nonlinear.wav", art_c18, "full", [StrikeEvent(0.02, 0.93, 0.0, 0.95, 0.70, "edge")], 5.0,
         "CY5 18\" Medium Crash (Full Nonlinear SAV): Hard Edge Strike (v=0.95)"),
        ("K05_crash18_medium_soft_nonlinear.wav", art_c18, "full", [StrikeEvent(0.02, 0.93, 0.0, 0.35, 0.65, "edge")], 4.5,
         "CY5 18\" Medium Crash (Full Nonlinear SAV): Soft Edge Strike (v=0.35)"),
    ]
    c_audios: dict[str, np.ndarray] = {}
    c_dets: dict[str, dict[str, Any]] = {}
    for fname, art, tier, evs, dur, desc in crash_jobs:
        p_fix = WAV_DIR / fname
        p_norm = NORM_DIR / f"{Path(fname).stem}_norm_-1dBFS.wav"
        if is_valid_wav_file(p_fix) and is_valid_wav_file(p_norm):
            audio, _ = read_wav(p_fix)
            r_s = None
            extra = {"reused_cache": True, "tier": tier}
            print(f"  [SKIP cached] {fname}", flush=True)
        else:
            print(f"  [RENDER] {fname}...", flush=True)
            res = render_cymbal(art, evs, dur, tier_override=tier)  # type: ignore[arg-type]
            audio = res["audio"]
            r_s = res["render_time_s"]
            _save_pair(audio, fname)
            extra = {"reused_cache": False, "tier": tier}
            if res["sav_result"] is not None:
                extra["sav_peak_v_nl_ratio"] = round(float(res["sav_result"].peak_v_nl_ratio), 5)
                extra["sav_rel_energy_err"] = float(res["sav_result"].rel_energy_balance_err)
                extra["sav_min_arg"] = round(float(res["sav_result"].sav_min_arg), 5)
            progress.log(fname, "completed", render_time_s=round(r_s, 3))
        c_audios[fname] = audio
        rec = _summarize_audio(audio, fname, desc, r_s, extra)
        crash_wavs.append(rec)
        c_dets[fname] = analyze_cymbal_recording_detailed(audio, 48000, label=fname, run_esprit=False)

    # Plots: Crash vs real reference 1/3-octave + 16" Hard Nonlinear overview
    plot_reference_comparison_panel(
        [
            ("Ref: DRSKit Giant Beat Crash", crash_refs["drskit_crash_left_ohr_hard"]["analysis"]),
            ("Ref: AVL Sabian AA 16\" Crash", crash_refs["avl_sabian_aa16_crash_hard"]["analysis"]),
            ("CY5 16\" Thin Crash (Linear K02)", c_dets["K02_crash16_thin_hard_linear.wav"]),
            ("CY5 16\" Thin Crash (Nonlinear K03)", c_dets["K03_crash16_thin_hard_nonlinear.wav"]),
            ("CY5 18\" Med Crash (Nonlinear K04)", c_dets["K04_crash18_medium_hard_nonlinear.wav"]),
        ],
        title="CY5 Crash Cymbals (Linear vs Nonlinear) vs Real Reference Crashes (1/3-Octave)",
        out_path=PLOT_DIR / "cy5_crash_vs_references_third_octave.png",
    )
    plot_audio_overview(
        c_audios["K03_crash16_thin_hard_nonlinear.wav"],
        48000,
        title="CY5 16\" Thin Crash (Full Nonlinear SAV) — Hard Edge Strike",
        out_path=PLOT_DIR / "cy5_overview_crash16_hard_nonlinear.png",
    )

    return {
        "crash_compile_stats": {
            "crash_16_thin": art_c16.compile_stats,
            "crash_18_medium": art_c18.compile_stats,
        },
        "crash_reference_summary": {
            k: {
                "description": v["description"],
                "sha256": v["sha256"],
                "centroid_hz": round(v["analysis"]["basic"]["global_spectral_centroid_hz"], 1),
                "wash_centroid_hz": round(v["analysis"]["basic"]["wash_spectral_centroid_hz"], 1),
                "duration_s": round(v["analysis"]["basic"]["duration_s"], 2),
                "macro_bands": v["analysis"]["third_octave"]["macro_bands"],
            }
            for k, v in crash_refs.items()
        },
        "crash16_linear_vs_nonlinear_velocities": nl_comparison,
        "wavs": crash_wavs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_stage_hihat(progress: ProgressLogger) -> dict[str, Any]:
    print("\n=== CY5 Stage 3: 14\" Dual-Shell Physical Hi-Hat ===", flush=True)
    t0 = time.perf_counter()

    # 1. Analyze real Hi-Hat references (analysis-only)
    hh_refs: dict[str, Any] = {}
    for rid, arch, mem, ch, desc in [
        ("drskit_hh_closed_ohr", "DRSKit2_0_1.zip", "DRSKit2_0_1/Hihat_closed/samples/10-Hihat_closed.wav", 6,
         "DRSKit 2.0.1 (CC BY-NC 3.0) Paiste F602 Hi-Hat Closed, OHR"),
        ("drskit_hh_semiopen_ohr", "DRSKit2_0_1.zip", "DRSKit2_0_1/Hihat_semi_open/samples/6-Hihat_semi_open.wav", 6,
         "DRSKit 2.0.1 (CC BY-NC 3.0) Paiste F602 Hi-Hat Semi-Open, OHR"),
        ("drskit_hh_open_ohr", "DRSKit2_0_1.zip", "DRSKit2_0_1/Hihat_open/samples/6-Hihat_open.wav", 6,
         "DRSKit 2.0.1 (CC BY-NC 3.0) Paiste F602 Hi-Hat Open, OHR"),
        ("drskit_hh_foot_ohr", "DRSKit2_0_1.zip", "DRSKit2_0_1/Hihat_foot/samples/6-Hihat_foot.wav", 6,
         "DRSKit 2.0.1 (CC BY-NC 3.0) Paiste F602 Hi-Hat Pedal Chick, OHR"),
        ("avl_sabian_hh_closed", "AVL-BlackPearl-5-1.0.h2drumkit", "AVL-BlackPearl-5-1.0/42-SabianRockHatClosed-4.wav", None,
         "AVL-BlackPearl (GPL) Sabian Rock Hi-Hat Closed"),
        ("avl_sabian_hh_semiopen", "AVL-BlackPearl-5-1.0.h2drumkit", "AVL-BlackPearl-5-1.0/46-SabianRockHatSemiOpen-4.wav", None,
         "AVL-BlackPearl (GPL) Sabian Rock Hi-Hat Semi-Open"),
    ]:
        try:
            ld = load_reference_audio(SOUNDS_DIR / arch, member=mem, channel_index=ch)
            det = analyze_cymbal_recording_detailed(ld.audio, ld.sample_rate, label=rid, run_esprit=False)
            hh_refs[rid] = {"description": desc, "sha256": ld.sha256, "analysis": det}
        except KeyError:
            # Fallback to sample #1 if index differs
            pass

    # 2. Compile 14" Dual-Shell Hi-Hat pair
    hh_params = HiHatPairParams()
    hh_pair = compile_hihat_pair(hh_params, ROOT, sample_rate=48000)

    # 3. Render all required Hi-Hat articulations
    # Continuous 8th & 16th-note groove (4.2 s @ 120 BPM) with closed/half-open/open/chick dynamics!
    groove_evs: list[StrikeEvent] = []
    # Bar 1 (0.05..2.05s): 8th notes on closed, opening slightly on "and" of 4
    # Bar 2 (2.05..3.55s): 16th-note accents + open hit + pedal chick
    beat_times = [
        (0.05, 0.72, 0.78), (0.30, 0.50, 0.76), (0.55, 0.78, 0.80), (0.80, 0.52, 0.75),
        (1.05, 0.74, 0.78), (1.30, 0.50, 0.76), (1.55, 0.80, 0.82), (1.80, 0.75, 0.90),  # open on & of 4!
        (2.05, 0.80, 0.80), (2.175, 0.48, 0.75), (2.30, 0.65, 0.78), (2.425, 0.45, 0.75),
        (2.55, 0.78, 0.82), (2.675, 0.52, 0.76), (2.80, 0.85, 0.92),  # open accent
        # Pedal chick closes at 3.18 s!
    ]
    for idx, (tm, vel, rad) in enumerate(beat_times):
        groove_evs.append(StrikeEvent(tm, rad, 0.25 * idx, vel, 0.68, "bow" if rad < 0.85 else "edge"))
    groove_pedal = [
        PedalControlPoint(0.0, -0.15),
        PedalControlPoint(1.75, -0.15),
        PedalControlPoint(1.80, 10.0),   # bark open
        PedalControlPoint(2.02, 10.0),
        PedalControlPoint(2.05, -0.15),  # crisp close on downbeat
        PedalControlPoint(2.50, -0.15),
        PedalControlPoint(2.55, 0.55),   # half-open sizzle
        PedalControlPoint(2.77, 0.55),
        PedalControlPoint(2.80, 14.0),   # wide open accent
        PedalControlPoint(3.15, 14.0),
        PedalControlPoint(3.18, -0.18),  # pedal chick close!
        PedalControlPoint(4.20, -0.18),
    ]

    hh_jobs = [
        ("H01_hihat14_closed.wav",
         [StrikeEvent(0.03, 0.76, 0.0, 0.75, 0.70, "bow"), StrikeEvent(0.55, 0.78, 0.4, 0.55, 0.68, "bow")],
         [PedalControlPoint(0.0, -0.18), PedalControlPoint(1.5, -0.18)], 1.5, None,
         "CY5 14\" Dual-Shell Hi-Hat: Closed (tightly clamped)"),
        ("H02_hihat14_half_open.wav",
         [StrikeEvent(0.03, 0.88, 0.0, 0.78, 0.68, "edge")],
         [PedalControlPoint(0.0, 0.55), PedalControlPoint(2.5, 0.55)], 2.5, None,
         "CY5 14\" Dual-Shell Hi-Hat: Half-Open (0.55 mm gap, physical rim sizzle/buzz)"),
        ("H03_hihat14_open.wav",
         [StrikeEvent(0.03, 0.90, 0.0, 0.78, 0.68, "edge")],
         [PedalControlPoint(0.0, 15.0), PedalControlPoint(3.0, 15.0)], 3.0, None,
         "CY5 14\" Dual-Shell Hi-Hat: Open (15 mm gap, free ring)"),
        ("H04_hihat14_pedal_chick.wav",
         [],
         [PedalControlPoint(0.0, 14.0), PedalControlPoint(0.10, 14.0), PedalControlPoint(0.125, -0.20),
          PedalControlPoint(0.65, -0.20), PedalControlPoint(0.75, 14.0), PedalControlPoint(0.85, 14.0),
          PedalControlPoint(0.875, -0.20), PedalControlPoint(1.6, -0.20)], 1.6, None,
         "CY5 14\" Dual-Shell Hi-Hat: Pedal Chick (two foot closures, zero stick hits)"),
        ("H05_hihat14_open_to_closed_and_choke.wav",
         [StrikeEvent(0.03, 0.90, 0.0, 0.82, 0.68, "edge"), StrikeEvent(1.25, 0.90, 0.4, 0.82, 0.68, "edge")],
         [PedalControlPoint(0.0, 14.0), PedalControlPoint(0.45, 14.0), PedalControlPoint(0.475, -0.18),
          PedalControlPoint(1.15, -0.18), PedalControlPoint(1.20, 14.0), PedalControlPoint(2.5, 14.0)], 2.5, 1.70,
         "CY5 14\" Dual-Shell Hi-Hat: Open->Closed Pedal Transition (0.47s) + Hand Choke (1.70s)"),
        ("H06_hihat14_groove_8th_16th.wav",
         groove_evs, groove_pedal, 4.2, None,
         "CY5 14\" Dual-Shell Hi-Hat: Continuous 8th/16th Groove with Open/Half-Open/Pedal Chick"),
    ]

    hh_wavs: list[dict[str, Any]] = []
    hh_audios: dict[str, np.ndarray] = {}
    for fname, evs, peds, dur, choke_t, desc in hh_jobs:
        p_fix = WAV_DIR / fname
        p_norm = NORM_DIR / f"{Path(fname).stem}_norm_-1dBFS.wav"
        print(f"  [RENDER] {fname}...", flush=True)
        res = render_hihat_events(hh_pair, evs, peds, duration_s=dur, choke_time_s=choke_t)
        audio = res["audio"]
        _save_pair(audio, fname)
        hh_audios[fname] = audio
        rec = _summarize_audio(audio, fname, desc, res["render_time_s"], {"hihat_diagnostics": res["diagnostics"], "rtf": round(res["rtf"], 3)})
        hh_wavs.append(rec)
        progress.log(fname, "completed", render_time_s=round(res["render_time_s"], 3))
        print(f"     time={res['render_time_s']:.2f}s (RTF={res['rtf']:.2f}x), rim_impacts={res['diagnostics']['total_rim_impacts']}, "
              f"peak_rim={res['diagnostics']['peak_rim_force_n']:.1f}N, min_F={res['diagnostics']['min_rim_force_n']}", flush=True)

    # Hi-Hat overview & articulation comparison plots
    plot_multi_spectrum_comparison(
        [
            ("Closed (H01)", normalize_audio(hh_audios["H01_hihat14_closed.wav"], -1.0)),
            ("Half-Open Sizzle (H02)", normalize_audio(hh_audios["H02_hihat14_half_open.wav"], -1.0)),
            ("Open (H03)", normalize_audio(hh_audios["H03_hihat14_open.wav"], -1.0)),
            ("Pedal Chick (H04)", normalize_audio(hh_audios["H04_hihat14_pedal_chick.wav"], -1.0)),
        ],
        48000,
        title="CY5 14\" Dual-Shell Hi-Hat Articulation Spectra (Normalized)",
        out_path=PLOT_DIR / "cy5_hihat_articulations_spectrum.png",
    )
    plot_audio_overview(
        hh_audios["H06_hihat14_groove_8th_16th.wav"],
        48000,
        title="CY5 14\" Dual-Shell Hi-Hat — 8th/16th Groove with Opening & Pedal Chick",
        out_path=PLOT_DIR / "cy5_overview_hihat_groove.png",
    )

    return {
        "hihat_compile_stats": {
            "top": hh_pair.top.compile_stats,
            "bottom": hh_pair.bottom.compile_stats,
        },
        "hihat_reference_summary": {
            k: {
                "description": v["description"],
                "sha256": v["sha256"],
                "centroid_hz": round(v["analysis"]["basic"]["global_spectral_centroid_hz"], 1),
                "duration_s": round(v["analysis"]["basic"]["duration_s"], 2),
                "macro_bands": v["analysis"]["third_octave"]["macro_bands"],
            }
            for k, v in hh_refs.items()
        },
        "wavs": hh_wavs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_stage_combo(presets: dict[str, Any], progress: ProgressLogger) -> dict[str, Any]:
    """Render a short 8-second cymbal-only musical performance combining Ride + Crash + Hi-Hat."""
    print("\n=== CY5 Stage 4: Combined Ride + Crash + Hi-Hat Performance ===", flush=True)
    t0 = time.perf_counter()
    dur = 8.5
    sr = 48000

    # 1. Ride (CY5 Bright Ride, Standard): 2-bar jazz swing starting at 2.0 s + Bell accents
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    q_full = ComputeQualityConfig(tier="full", linear_mode_count=512, nonlinear_mode_count=64, svd_rank=24, oversample=2)
    art_ride = compile_cymbal(presets["cy5_ride_bright"], q_std, ROOT)
    art_crash = compile_cymbal(presets["cy5_crash_16_thin"], q_full, ROOT)
    hh_pair = compile_hihat_pair(HiHatPairParams(), ROOT, sample_rate=sr)

    # Bar 1 (0.0..2.0s): Hi-Hat 8th groove with open bark at 1.75s -> Crash on beat 1 of Bar 2 (2.00s)
    # Bar 2-3 (2.0..5.2s): Ride Jazz Swing + Hi-Hat foot chicks on beats 2 & 4 (2.50, 3.50, 4.50) -> final Crash at 5.20s!
    hh_evs = [
        StrikeEvent(0.05, 0.76, 0.0, 0.74, 0.68, "bow"),
        StrikeEvent(0.30, 0.78, 0.3, 0.52, 0.66, "bow"),
        StrikeEvent(0.55, 0.76, 0.6, 0.78, 0.70, "bow"),
        StrikeEvent(0.80, 0.78, 0.9, 0.54, 0.66, "bow"),
        StrikeEvent(1.05, 0.76, 1.2, 0.75, 0.68, "bow"),
        StrikeEvent(1.30, 0.78, 1.5, 0.55, 0.66, "bow"),
        StrikeEvent(1.55, 0.80, 1.8, 0.78, 0.70, "bow"),
        StrikeEvent(1.78, 0.90, 2.1, 0.80, 0.68, "edge"),  # open bark
    ]
    hh_pedals = [
        PedalControlPoint(0.0, -0.15),
        PedalControlPoint(1.74, -0.15),
        PedalControlPoint(1.78, 12.0),   # open bark
        PedalControlPoint(1.98, 12.0),
        PedalControlPoint(2.00, -0.18),  # close on beat 1
        PedalControlPoint(2.40, 12.0),
        PedalControlPoint(2.48, 12.0),
        PedalControlPoint(2.505, -0.18), # chick on beat 2
        PedalControlPoint(3.40, 12.0),
        PedalControlPoint(3.48, 12.0),
        PedalControlPoint(3.505, -0.18), # chick on beat 4
        PedalControlPoint(4.40, 12.0),
        PedalControlPoint(4.48, 12.0),
        PedalControlPoint(4.505, -0.18), # chick on beat 2
        PedalControlPoint(8.50, -0.18),
    ]

    ride_evs = [
        StrikeEvent(2.50, 0.60, 0.0, 0.72, 0.65, "bow"),
        StrikeEvent(2.83, 0.62, 0.3, 0.52, 0.62, "bow"),
        StrikeEvent(3.00, 0.60, 0.6, 0.75, 0.66, "bow"),
        StrikeEvent(3.50, 0.20, 0.9, 0.72, 0.65, "bell"),  # Bell accent
        StrikeEvent(3.83, 0.62, 1.2, 0.54, 0.62, "bow"),
        StrikeEvent(4.00, 0.60, 1.5, 0.76, 0.66, "bow"),
        StrikeEvent(4.50, 0.62, 1.8, 0.78, 0.66, "bow"),
        StrikeEvent(4.83, 0.20, 2.1, 0.70, 0.65, "bell"),
    ]
    crash_evs = [
        StrikeEvent(2.00, 0.93, 0.0, 0.85, 0.68, "edge"),
        StrikeEvent(5.20, 0.93, 0.8, 0.94, 0.70, "edge"),
    ]

    res_hh = render_hihat_events(hh_pair, hh_evs, hh_pedals, duration_s=dur)
    res_ride = render_cymbal(art_ride, ride_evs, duration_s=dur, tier_override="standard")
    res_crash = render_cymbal(art_crash, crash_evs, duration_s=dur, tier_override="full")

    # Mix cleanly at fixed physical-balanced gains (zero reverb, zero compression, zero limiting!)
    mix = 0.72 * res_hh["audio"] + 0.85 * res_ride["audio"] + 0.65 * res_crash["audio"]
    fname = "M01_cy5_cymbal_set_combo.wav"
    _save_pair(mix, fname, sr)
    plot_audio_overview(
        mix, sr, title="CY5 Combined Cymbal Performance (Hi-Hat + Bright Ride + 16\" Nonlinear Crash)",
        out_path=PLOT_DIR / "cy5_overview_cymbal_set_combo.png",
    )
    progress.log(fname, "completed", elapsed_s=round(time.perf_counter() - t0, 2))
    return {
        "wav": _summarize_audio(
            mix,
            fname,
            "CY5 Combined Performance: 14\" Dual-Shell Hi-Hat + Bright Ride (Standard) + 16\" Thin Crash (Full NL)",
            time.perf_counter() - t0,
            {
                "component_times_s": {
                    "hihat": round(res_hh["render_time_s"], 3),
                    "ride_standard": round(res_ride["render_time_s"], 4),
                    "crash_full_nl": round(res_crash["render_time_s"], 3),
                }
            },
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CY5 experiments (single-thread, resumable).")
    parser.add_argument("--stage", choices=["ride_audit", "crash", "hihat", "combo", "all"], default="all")
    args = parser.parse_args()

    t_all = time.perf_counter()
    progress = ProgressLogger(META_DIR / "cy5_progress.jsonl")
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    presets = build_cy5_preset_library(ROOT)

    rep_path = META_DIR / "cy5_report.json"
    report: dict[str, Any] = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}

    if args.stage in ("ride_audit", "all"):
        report["stage_ride_audit"] = run_stage_ride_audit(presets, progress)
    if args.stage in ("crash", "all"):
        report["stage_crash"] = run_stage_crash(presets, progress)
    if args.stage in ("hihat", "all"):
        report["stage_hihat"] = run_stage_hihat(progress)
    if args.stage in ("combo", "all"):
        report["stage_combo"] = run_stage_combo(presets, progress)

    all_wavs: list[dict[str, Any]] = []
    for key in ("stage_ride_audit", "stage_crash", "stage_hihat"):
        if key in report and "wavs" in report[key]:
            all_wavs.extend(report[key]["wavs"])
    if "stage_combo" in report and "wav" in report["stage_combo"]:
        all_wavs.append(report["stage_combo"]["wav"])

    report.update(
        {
            "version": __version__,
            "phase": "CY5",
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "runtime_limits": inspect_blas_runtime(),
            "any_clipped": any(w["basic"]["clipped"] for w in all_wavs),
            "any_nonfinite": any(not w["basic"]["all_finite"] for w in all_wavs),
            "total_wav_count": len(all_wavs),
            "plot_files": sorted(str(p.relative_to(ROOT)) for p in PLOT_DIR.glob("*.png")),
            "run_elapsed_s": round(time.perf_counter() - t_all, 2),
        }
    )
    atomic_write_json(rep_path, report)
    print(
        f"\nCY5 completed ({args.stage}) in {report['run_elapsed_s']}s | wavs={len(all_wavs)} "
        f"| clipped={report['any_clipped']} | nonfinite={report['any_nonfinite']} "
        f"| threads={report['runtime_limits']['os_threads']} | peak_rss={report['runtime_limits']['peak_rss_mb']} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
