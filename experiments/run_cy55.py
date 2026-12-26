#!/usr/bin/env python3
"""Resumable, single-thread-limited CY5.5 experiment runner.

Covers:
  --stage ride     : Independent Mechanism A-E ablations on CY4 Natural Ride,
                     Weak/Med/Strong stochastic strength sweep, Lightweight+Stochastic vs Full.
  --stage crash    : 16" Thin Crash Wash/Shimmer/Diffusion vs Linear & CY5 Full NL,
                     plus 18" Medium Crash check.
  --stage hihat    : Hi-Hat Pedal Chick root-cause comparison vs real recordings & CY5,
                     improved Pedal Chick / Open->Closed+Choke / Open / Groove.
  --stage external : Generic External Audio Excitation (Impulse, Sine Sweep, Multi-Point Noise + Strike,
                     Percussive Transient into Nonlinear SAV Crash, Sustained Musical Chord).
  --stage combo    : Combined Ride + Crash + Hi-Hat performance (lightweight CY5.5 stack) + plots + report.
  --stage all      : Run all stages sequentially.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import asdict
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
from cymbal_lab.cache import ProgressLogger, atomic_write_json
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
    make_bandlimited_noise_burst,
    make_impulse_excitation,
    make_short_percussive_signal,
    make_sine_sweep_excitation,
    make_sustained_musical_tone,
    render_with_external_excitation,
)
from cymbal_lab.hihat import HiHatPairParams, PedalControlPoint, compile_hihat_pair, render_hihat_events
from cymbal_lab.reference_analysis import analyze_cymbal_recording_detailed, load_reference_audio
from cymbal_lab.stochastic import StochasticConfig, render_cymbal_stochastic
from cymbal_lab.synth import normalize_audio

sys.path.insert(0, str(ROOT / "experiments"))
from run_cy1 import build_jazz_swing_pattern, build_lingering_restrike_pattern

SOUNDS_DIR = Path("/home/ohashi/link.restic/afzwk-suoha/dtm_2012-2017/sounds")
WAV_DIR = ROOT / "outputs" / "wav" / "cy55"
NORM_DIR = WAV_DIR / "normalized"
PLOT_DIR = ROOT / "outputs" / "plots" / "cy55"
META_DIR = ROOT / "outputs" / "metadata"


def _save_pair(audio: np.ndarray, fname: str, sr: int = 48000) -> None:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    save_wav(WAV_DIR / fname, audio, sr)
    save_wav(NORM_DIR / f"{Path(fname).stem}_norm_-1dBFS.wav", normalize_audio(audio, target_peak_dbfs=-1.0), sr)


def _summarize(audio: np.ndarray, fname: str, desc: str, render_s: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    det = analyze_cymbal_recording_detailed(audio, 48000, label=fname, run_esprit=False)
    rec: dict[str, Any] = {
        "file": f"outputs/wav/cy55/{fname}",
        "normalized_copy": f"outputs/wav/cy55/normalized/{Path(fname).stem}_norm_-1dBFS.wav",
        "description": desc,
        "render_time_s": round(render_s, 4),
        "basic": det["basic"],
        "attack": det["attack"],
        "flux_wash_tail": det["flux_wash_tail"],
        "macro_bands": det["third_octave"]["macro_bands"],
    }
    if extra:
        rec.update(extra)
    return rec


def run_stage_ride(presets: dict[str, Any], progress: ProgressLogger) -> dict[str, Any]:
    print("\n=== CY5.5 Stage 1: Ride Stochastic Ablations (A-E), Strength Sweep & Lightweight vs Full ===", flush=True)
    t0 = time.perf_counter()
    ev_swing, dur_swing = build_jazz_swing_pattern()
    ev_restrike, dur_restrike = build_lingering_restrike_pattern()

    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    art_nat = compile_cymbal(presets["cy5_ride_natural"], q_std, ROOT, build_nonlinear=False)

    # 1. Independent Mechanism A-E ablation table on CY4 Natural Ride (Jazz Swing)
    ablation_configs: list[tuple[str, StochasticConfig]] = [
        ("0_baseline_off", StochasticConfig(enabled=False)),
        ("A1_noise_white_fixed", StochasticConfig(enabled=True, excitation_noise=0.45, noise_color="white", noise_drive_mode="fixed_envelope", noise_num_points=1)),
        ("A2_noise_pink_fixed", StochasticConfig(enabled=True, excitation_noise=0.45, noise_color="pink", noise_drive_mode="fixed_envelope", noise_num_points=1)),
        ("A3_noise_3band_energy_3pt", StochasticConfig(enabled=True, excitation_noise=0.45, noise_color="band_limited", noise_drive_mode="energy_coupled", noise_num_points=3)),
        ("B_strike_variation_only", StochasticConfig(enabled=True, strike_variation=0.65)),
        ("C1_modal_drift_independent", StochasticConfig(enabled=True, modal_drift=0.65, drift_shared_fraction=0.0)),
        ("C2_modal_drift_shared", StochasticConfig(enabled=True, modal_drift=0.65, drift_shared_fraction=0.85)),
        ("D_givens_diffusion_only", StochasticConfig(enabled=True, modal_diffusion=0.70)),
        ("E_direct_shimmer_only", StochasticConfig(enabled=True, shimmer=0.60)),
        ("Combo_balanced_medium", StochasticConfig(
            enabled=True, randomness=0.65, excitation_noise=0.40, strike_variation=0.45,
            modal_drift=0.45, modal_diffusion=0.65, shimmer=0.35, noise_color="band_limited",
            noise_drive_mode="energy_coupled", noise_num_points=3,
        )),
    ]

    ablation_rows: list[dict[str, Any]] = []
    for name, scfg in ablation_configs:
        res = render_cymbal_stochastic(art_nat, ev_swing, dur_swing, scfg, tier_override="standard")
        det = analyze_cymbal_recording_detailed(res["audio"], 48000, label=name, run_esprit=False)
        sd = res["stochastic_diagnostics"]
        row = {
            "ablation": name,
            "render_time_s": round(res["render_time_s"], 4),
            "rtf": round(res["rtf"], 4),
            "centroid_hz": round(det["basic"]["global_spectral_centroid_hz"], 1),
            "flux": round(det["flux_wash_tail"].get("mean_timbral_flux", 0.0), 3),
            "tail_mod_rms_pct": round(det["flux_wash_tail"].get("tail_mod_rms_pct", 0.0), 1),
            "tail_max_autocorr_r": round(det["flux_wash_tail"].get("tail_max_autocorr_r", 0.0), 3),
            "added_energy_ratio": sd.get("added_excitation_energy_ratio", 0.0),
            "direct_noise_ratio": sd.get("direct_noise_rms_ratio", 0.0),
            "eff_mode_count": sd.get("mean_effective_mode_count", 0.0),
        }
        ablation_rows.append(row)
        print(f"  {name:28s} | t={row['render_time_s']:.3f}s | Cent={row['centroid_hz']:5.0f} | Flux={row['flux']:.3f} | "
              f"Mod={row['tail_mod_rms_pct']:4.1f}% | TailR={row['tail_max_autocorr_r']:.3f} | EffM={row['eff_mode_count']:5.1f}", flush=True)

    # 2. Seed consistency check (same preset across 3 different seeds)
    seed_check = []
    for sd_i in (11, 22, 33):
        sc = StochasticConfig(
            enabled=True, randomness=0.65, excitation_noise=0.40, strike_variation=0.45,
            modal_drift=0.45, modal_diffusion=0.65, shimmer=0.35,
            instrument_seed=100 + sd_i, performance_seed=200 + sd_i, noise_seed=300 + sd_i,
        )
        r = render_cymbal_stochastic(art_nat, ev_swing, dur_swing, sc, tier_override="standard")
        d = analyze_cymbal_recording_detailed(r["audio"], 48000, run_esprit=False)
        seed_check.append({
            "seed_set": sd_i,
            "centroid_hz": round(d["basic"]["global_spectral_centroid_hz"], 1),
            "rms_dbfs": round(d["basic"]["rms_dbfs"], 2),
            "flux": round(d["flux_wash_tail"].get("mean_timbral_flux", 0.0), 3),
        })

    # 3. Generate Ride comparison WAVs (Weak / Med / Strong + Givens-only + Minimal-Hertz/Light + Restrikes)
    sc_base = StochasticConfig(enabled=False)
    sc_mild = StochasticConfig(
        enabled=True, randomness=0.35, excitation_noise=0.40, strike_variation=0.45,
        modal_drift=0.40, modal_diffusion=0.65, shimmer=0.30,
    )
    sc_med = StochasticConfig(
        enabled=True, randomness=0.65, excitation_noise=0.40, strike_variation=0.45,
        modal_drift=0.45, modal_diffusion=0.65, shimmer=0.35,
    )
    sc_strong = StochasticConfig(
        enabled=True, randomness=1.00, excitation_noise=0.50, strike_variation=0.55,
        modal_drift=0.55, modal_diffusion=0.80, shimmer=0.45,
    )
    sc_givens = StochasticConfig(enabled=True, randomness=1.0, modal_diffusion=0.75)

    ride_jobs = [
        ("R01_ride_cy4_std_baseline_swing.wav", "standard", sc_base, ev_swing, dur_swing,
         "CY5.5 Ride Baseline: CY4 Natural Standard (Stochastic OFF), Jazz Swing"),
        ("R02_ride_cy4_std_stoch_mild_swing.wav", "standard", sc_mild, ev_swing, dur_swing,
         "CY5.5 Ride Weak Stochastic (randomness=0.35): CY4 Natural Standard, Jazz Swing"),
        ("R03_ride_cy4_std_stoch_med_swing.wav", "standard", sc_med, ev_swing, dur_swing,
         "CY5.5 Ride Medium Stochastic (randomness=0.65): CY4 Natural Standard, Jazz Swing"),
        ("R04_ride_cy4_std_stoch_strong_swing.wav", "standard", sc_strong, ev_swing, dur_swing,
         "CY5.5 Ride Strong Stochastic (randomness=1.00): CY4 Natural Standard, Jazz Swing"),
        ("R05_ride_cy4_std_givens_only_swing.wav", "standard", sc_givens, ev_swing, dur_swing,
         "CY5.5 Ride Givens Diffusion ONLY (zero added energy): CY4 Natural Standard, Jazz Swing"),
        ("R06_ride_cy4_min_hertz_stoch_swing.wav", "minimal_hertz", sc_med, ev_swing, dur_swing,
         "CY5.5 Ride Minimal-Hertz + Medium Stochastic: CY4 Natural, Jazz Swing"),
        ("R07_ride_cy4_light_stoch_swing.wav", "light", sc_med, ev_swing, dur_swing,
         "CY5.5 Ride Light + Medium Stochastic: CY4 Natural, Jazz Swing"),
        ("R08_ride_cy4_std_stoch_restrikes.wav", "standard", sc_med, ev_restrike, dur_restrike,
         "CY5.5 Ride Standard + Medium Stochastic: CY4 Natural, Lingering Re-Strikes"),
    ]

    wavs = []
    audios = {}
    for fname, tier, scfg, evs, dur, desc in ride_jobs:
        print(f"  [RENDER] {fname}...", flush=True)
        res = render_cymbal_stochastic(art_nat, evs, dur, scfg, tier_override=tier)  # type: ignore[arg-type]
        _save_pair(res["audio"], fname)
        audios[fname] = res["audio"]
        wavs.append(_summarize(res["audio"], fname, desc, res["render_time_s"], {
            "tier": tier, "rtf": res["rtf"], "stochastic_diagnostics": res["stochastic_diagnostics"],
        }))
        progress.log(fname, "completed", render_time_s=round(res["render_time_s"], 3))

    # Plot Ride stochastic comparison
    plot_multi_spectrum_comparison(
        [
            ("Baseline OFF (R01)", normalize_audio(audios["R01_ride_cy4_std_baseline_swing.wav"], -1.0)),
            ("Givens Only (R05)", normalize_audio(audios["R05_ride_cy4_std_givens_only_swing.wav"], -1.0)),
            ("Stoch Medium (R03)", normalize_audio(audios["R03_ride_cy4_std_stoch_med_swing.wav"], -1.0)),
            ("Stoch Strong (R04)", normalize_audio(audios["R04_ride_cy4_std_stoch_strong_swing.wav"], -1.0)),
            ("Light + Stoch (R07)", normalize_audio(audios["R07_ride_cy4_light_stoch_swing.wav"], -1.0)),
        ],
        48000,
        title="CY5.5 Ride Stochastic Enhancements vs Baseline (CY4 Natural, Jazz Swing)",
        out_path=PLOT_DIR / "cy55_ride_stochastic_comparison.png",
    )
    return {
        "ablation_table": ablation_rows,
        "seed_consistency": seed_check,
        "wavs": wavs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_stage_crash(presets: dict[str, Any], progress: ProgressLogger) -> dict[str, Any]:
    print("\n=== CY5.5 Stage 2: 16\" Thin & 18\" Medium Crash Wash/Shimmer/Diffusion ===", flush=True)
    t0 = time.perf_counter()
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    art_c16 = compile_cymbal(presets["cy5_crash_16_thin"], q_std, ROOT, build_nonlinear=False)
    art_c18 = compile_cymbal(presets["cy5_crash_18_medium"], q_std, ROOT, build_nonlinear=False)

    # Crash-tuned stochastic config: high-band wash excitation + Givens diffusion + HF shimmer
    sc_crash16 = StochasticConfig(
        enabled=True,
        randomness=0.85,
        excitation_noise=0.55,
        wash=0.70,
        shimmer=0.60,
        modal_diffusion=0.80,
        modal_drift=0.45,
        strike_variation=0.35,
        noise_color="band_limited",
        noise_drive_mode="energy_coupled",
        noise_band_gains=(0.08, 0.30, 1.0),
        noise_num_points=4,
        shimmer_band_hz=(4500.0, 16500.0),
    )
    sc_crash18 = StochasticConfig(
        enabled=True,
        randomness=0.50,
        excitation_noise=0.35,
        wash=0.40,
        shimmer=0.35,
        modal_diffusion=0.55,
        modal_drift=0.35,
        strike_variation=0.25,
        noise_color="band_limited",
        noise_drive_mode="energy_coupled",
        noise_band_gains=(0.10, 0.35, 1.0),
        noise_num_points=3,
    )

    jobs = [
        ("K01_crash16_linear_baseline_hard.wav", art_c16, StochasticConfig(enabled=False),
         [StrikeEvent(0.02, 0.93, 0.0, 0.95, 0.70, "edge")], 4.5,
         "CY5.5 16\" Thin Crash Linear Baseline (Stochastic OFF), Hard Edge"),
        ("K02_crash16_linear_stoch_hard.wav", art_c16, sc_crash16,
         [StrikeEvent(0.02, 0.93, 0.0, 0.95, 0.70, "edge")], 4.5,
         "CY5.5 16\" Thin Crash Linear + Stochastic Wash/Shimmer/Diffusion, Hard Edge (vs CY5 K03 Full NL)"),
        ("K03_crash16_linear_stoch_soft.wav", art_c16, sc_crash16,
         [StrikeEvent(0.02, 0.93, 0.0, 0.32, 0.65, "edge")], 4.0,
         "CY5.5 16\" Thin Crash Linear + Stochastic, Soft Edge (velocity-responsive wash)"),
        ("K04_crash18_med_stoch_hard.wav", art_c18, sc_crash18,
         [StrikeEvent(0.02, 0.93, 0.0, 0.95, 0.70, "edge")], 5.0,
         "CY5.5 18\" Medium Crash Linear + Mild Stochastic, Hard Edge (vs CY5 K04 Full NL)"),
    ]
    wavs = []
    c_auds = {}
    for fname, art, scfg, evs, dur, desc in jobs:
        print(f"  [RENDER] {fname}...", flush=True)
        res = render_cymbal_stochastic(art, evs, dur, scfg, tier_override="standard")
        _save_pair(res["audio"], fname)
        c_auds[fname] = res["audio"]
        wavs.append(_summarize(res["audio"], fname, desc, res["render_time_s"], {
            "rtf": res["rtf"], "stochastic_diagnostics": res["stochastic_diagnostics"],
        }))
        progress.log(fname, "completed", render_time_s=round(res["render_time_s"], 3))

    # Compare against preserved CY5 K03 Full Nonlinear Crash!
    cy5_k03, _ = read_wav(ROOT / "outputs/wav/cy5/K03_crash16_thin_hard_nonlinear.wav")
    plot_multi_spectrum_comparison(
        [
            ("16\" Crash Linear OFF (K01)", normalize_audio(c_auds["K01_crash16_linear_baseline_hard.wav"], -1.0)),
            ("16\" Crash CY5 Full NL (CY5 K03)", normalize_audio(cy5_k03, -1.0)),
            ("16\" Crash Linear+Stoch Hard (K02)", normalize_audio(c_auds["K02_crash16_linear_stoch_hard.wav"], -1.0)),
            ("16\" Crash Linear+Stoch Soft (K03)", normalize_audio(c_auds["K03_crash16_linear_stoch_soft.wav"], -1.0)),
            ("18\" Crash Linear+Stoch Hard (K04)", normalize_audio(c_auds["K04_crash18_med_stoch_hard.wav"], -1.0)),
        ],
        48000,
        title="CY5.5 Crash: Linear + Stochastic Wash/Shimmer vs CY5 Full Nonlinear",
        out_path=PLOT_DIR / "cy55_crash_stochastic_vs_full_nl.png",
    )
    plot_audio_overview(
        c_auds["K02_crash16_linear_stoch_hard.wav"],
        48000,
        title="CY5.5 16\" Thin Crash (Linear + Stochastic Wash/Shimmer/Diffusion) — Hard Edge",
        out_path=PLOT_DIR / "cy55_overview_crash16_stoch_hard.png",
    )
    return {"wavs": wavs, "elapsed_s": round(time.perf_counter() - t0, 2)}


def run_stage_hihat(progress: ProgressLogger) -> dict[str, Any]:
    print("\n=== CY5.5 Stage 3: Hi-Hat Pedal Chick Diagnosis & Improvement ===", flush=True)
    t0 = time.perf_counter()
    hh_pair = compile_hihat_pair(HiHatPairParams(), ROOT, sample_rate=48000)

    # Real Pedal Chick reference metrics (analysis-only)
    ref_chick = {}
    for rid, arch, mem, ch in [
        ("drskit_foot_ohr", "DRSKit2_0_1.zip", "DRSKit2_0_1/Hihat_foot/samples/6-Hihat_foot.wav", 6),
        ("avl_sabian_pedal", "AVL-BlackPearl-5-1.0.h2drumkit", "AVL-BlackPearl-5-1.0/44-SabianRockHatPedal-4.wav", None),
    ]:
        ld = load_reference_audio(SOUNDS_DIR / arch, member=mem, channel_index=ch)
        d = analyze_cymbal_recording_detailed(ld.audio, ld.sample_rate, label=rid, run_esprit=False)
        ref_chick[rid] = {
            "centroid_hz": round(d["basic"]["global_spectral_centroid_hz"], 1),
            "attack_10_90_ms": round(d["attack"]["attack_10_90_ms"], 2),
            "macro_bands": d["third_octave"]["macro_bands"],
        }

    # Same groove events as CY5 H06
    beat_times = [
        (0.05, 0.72, 0.78), (0.30, 0.50, 0.76), (0.55, 0.78, 0.80), (0.80, 0.52, 0.75),
        (1.05, 0.74, 0.78), (1.30, 0.50, 0.76), (1.55, 0.80, 0.82), (1.80, 0.75, 0.90),
        (2.05, 0.80, 0.80), (2.175, 0.48, 0.75), (2.30, 0.65, 0.78), (2.425, 0.45, 0.75),
        (2.55, 0.78, 0.82), (2.675, 0.52, 0.76), (2.80, 0.85, 0.92),
    ]
    groove_evs = [StrikeEvent(tm, rad, 0.25 * i, vel, 0.68, "bow" if rad < 0.85 else "edge") for i, (tm, vel, rad) in enumerate(beat_times)]
    groove_pedal = [
        PedalControlPoint(0.0, -0.15), PedalControlPoint(1.75, -0.15), PedalControlPoint(1.80, 10.0),
        PedalControlPoint(2.02, 10.0), PedalControlPoint(2.05, -0.15), PedalControlPoint(2.50, -0.15),
        PedalControlPoint(2.55, 0.55), PedalControlPoint(2.77, 0.55), PedalControlPoint(2.80, 14.0),
        PedalControlPoint(3.15, 14.0), PedalControlPoint(3.18, -0.18), PedalControlPoint(4.20, -0.18),
    ]

    chick_pedals = [
        PedalControlPoint(0.0, 14.0), PedalControlPoint(0.10, 14.0), PedalControlPoint(0.125, -0.20),
        PedalControlPoint(0.65, -0.20), PedalControlPoint(0.75, 14.0), PedalControlPoint(0.85, 14.0),
        PedalControlPoint(0.875, -0.20), PedalControlPoint(1.6, -0.20),
    ]
    open_close_evs = [
        StrikeEvent(0.03, 0.90, 0.0, 0.82, 0.68, "edge"),
        StrikeEvent(1.25, 0.90, 0.4, 0.82, 0.68, "edge"),
    ]
    open_close_peds = [
        PedalControlPoint(0.0, 14.0), PedalControlPoint(0.45, 14.0), PedalControlPoint(0.475, -0.18),
        PedalControlPoint(1.15, -0.18), PedalControlPoint(1.20, 14.0), PedalControlPoint(2.5, 14.0),
    ]

    jobs = [
        ("H01_hihat14_pedal_chick_cy5_old.wav", [], chick_pedals, 1.6, None, 0.0, 0.0,
         "CY5.5 Hi-Hat Pedal Chick BEFORE (CY5 legacy single-spike, character=0.0)"),
        ("H02_hihat14_pedal_chick_cy55_new.wav", [], chick_pedals, 1.6, None, 0.90, 0.0,
         "CY5.5 Hi-Hat Pedal Chick IMPROVED (progressive 20ms 'tsss-CHK' exciter, character=0.90)"),
        ("H03_hihat14_open_to_closed_choke_cy55.wav", open_close_evs, open_close_peds, 2.5, 1.70, 0.90, 0.35,
         "CY5.5 Hi-Hat Open->Closed + Hand Choke IMPROVED (character=0.90, open_shimmer=0.35)"),
        ("H04_hihat14_open_shimmer_cy55.wav", [StrikeEvent(0.03, 0.90, 0.0, 0.78, 0.68, "edge")],
         [PedalControlPoint(0.0, 15.0), PedalControlPoint(3.0, 15.0)], 3.0, None, 0.0, 0.45,
         "CY5.5 Hi-Hat Open with Subtle Diffusion & Shimmer (open_shimmer=0.45)"),
        ("H05_hihat14_groove_cy55.wav", groove_evs, groove_pedal, 4.2, None, 0.90, 0.30,
         "CY5.5 Hi-Hat 8th/16th Groove with Improved Pedal Chick (Closed/Half-Open preserved)"),
    ]
    wavs = []
    h_auds = {}
    for fname, evs, peds, dur, chk, ch_char, o_shim, desc in jobs:
        print(f"  [RENDER] {fname}...", flush=True)
        res = render_hihat_events(
            hh_pair, evs, peds, duration_s=dur, choke_time_s=chk,
            pedal_chick_character=ch_char, open_shimmer=o_shim,
        )
        _save_pair(res["audio"], fname)
        h_auds[fname] = res["audio"]
        rec = _summarize(res["audio"], fname, desc, res["render_time_s"], {
            "rtf": round(res["rtf"], 3), "hihat_diagnostics": res["diagnostics"],
        })
        wavs.append(rec)
        print(f"     Cent={rec['basic']['global_spectral_centroid_hz']:.0f}Hz | Atk10-90={rec['attack']['attack_10_90_ms']:.2f}ms | "
              f"Lo={rec['macro_bands']['Low (100-400 Hz)']['energy_share_pct']:.1f}% Air={rec['macro_bands']['Air/Shimmer (8-20 kHz)']['energy_share_pct']:.1f}%", flush=True)
        progress.log(fname, "completed", render_time_s=round(res["render_time_s"], 3))

    # Plot Pedal Chick before vs after vs real recording
    drskit_foot = load_reference_audio(SOUNDS_DIR / "DRSKit2_0_1.zip", member="DRSKit2_0_1/Hihat_foot/samples/6-Hihat_foot.wav", channel_index=6, target_sr=48000)
    plot_multi_spectrum_comparison(
        [
            ("Real: DRSKit Paiste F602 Foot (OHR)", normalize_audio(drskit_foot.audio, -1.0)),
            ("CY5 Old Pedal Chick (H01)", normalize_audio(h_auds["H01_hihat14_pedal_chick_cy5_old.wav"], -1.0)),
            ("CY5.5 Improved Pedal Chick (H02)", normalize_audio(h_auds["H02_hihat14_pedal_chick_cy55_new.wav"], -1.0)),
        ],
        48000,
        title="CY5.5 Hi-Hat Pedal Chick: Before vs Improved vs Real Recording",
        out_path=PLOT_DIR / "cy55_hihat_pedal_chick_comparison.png",
    )
    plot_audio_overview(
        h_auds["H02_hihat14_pedal_chick_cy55_new.wav"],
        48000,
        title="CY5.5 Improved 14\" Hi-Hat Pedal Chick ('tsss-CHK')",
        out_path=PLOT_DIR / "cy55_overview_pedal_chick_new.png",
    )
    return {"reference_pedal_chick": ref_chick, "wavs": wavs, "elapsed_s": round(time.perf_counter() - t0, 2)}


def run_stage_external(presets: dict[str, Any], progress: ProgressLogger) -> dict[str, Any]:
    print("\n=== CY5.5 Stage 4: External Audio Excitation (Generic Modal Resonator Demos) ===", flush=True)
    t0 = time.perf_counter()
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    q_full = ComputeQualityConfig(tier="full", linear_mode_count=512, nonlinear_mode_count=64, svd_rank=24, oversample=2)
    art_ride = compile_cymbal(presets["cy5_ride_bright"], q_std, ROOT, build_nonlinear=False)
    art_crash_nl = compile_cymbal(presets["cy5_crash_16_thin"], q_full, ROOT, build_nonlinear=True)

    sr = 48000
    jobs = [
        ("E01_ext_impulse_ride.wav", art_ride, "standard",
         [ExternalExcitationChannel(make_impulse_excitation(sr), sr, radius_norm=0.62, angle_rad=0.0, gain=4.5)],
         None, 3.5, "CY5.5 External Excitation: Impulse -> Bright Ride Resonator"),
        ("E02_ext_sine_sweep_ride.wav", art_ride, "standard",
         [ExternalExcitationChannel(make_sine_sweep_excitation(sr, 2.0, 120.0, 10000.0), sr, radius_norm=0.72, angle_rad=0.4, gain=0.85)],
         None, 4.0, "CY5.5 External Excitation: Log Sine Sweep (120Hz-10kHz) -> Bright Ride Resonator"),
        ("E03_ext_noise_multipoint_and_strike_ride.wav", art_ride, "standard",
         [
             ExternalExcitationChannel(make_bandlimited_noise_burst(sr, 0.7, 1400.0, 9500.0, seed=5501), sr, radius_norm=0.65, angle_rad=0.2, gain=0.55, start_time_s=0.05),
             ExternalExcitationChannel(make_bandlimited_noise_burst(sr, 0.7, 3000.0, 12000.0, seed=5599), sr, radius_norm=0.88, angle_rad=2.4, gain=0.45, start_time_s=0.20),
         ],
         [StrikeEvent(0.95, 0.20, 0.0, 0.75, 0.65, "bell"), StrikeEvent(1.45, 0.60, 0.5, 0.72, 0.65, "bow")],
         3.8, "CY5.5 External Excitation: 2-Point Band-Limited Noise + Built-in Bell/Bow Strikes (shared state)"),
        ("E04_ext_percussive_crash_nonlinear.wav", art_crash_nl, "full",
         [ExternalExcitationChannel(make_short_percussive_signal(sr), sr, radius_norm=0.92, angle_rad=0.0, gain=1.6, start_time_s=0.03)],
         None, 4.0, "CY5.5 External Excitation: Short Percussive Transient -> 16\" Crash Nonlinear SAV Resonator"),
        ("E05_ext_sustained_chord_resonator.wav", art_ride, "standard",
         [ExternalExcitationChannel(make_sustained_musical_tone(sr, 2.2), sr, radius_norm=0.75, angle_rad=0.8, gain=18.0, start_time_s=0.05)],
         None, 4.2, "CY5.5 External Excitation: Sustained Harmonic Chord -> Ride Metallic Resonator Effect + Free Decay"),
    ]

    wavs = []
    e_auds = {}
    for fname, art, tier, chs, strikes, dur, desc in jobs:
        print(f"  [RENDER] {fname}...", flush=True)
        res = render_with_external_excitation(art, chs, strike_events=strikes, duration_s=dur, tier_override=tier, dry_mix=0.0)  # type: ignore[arg-type]
        _save_pair(res["audio"], fname)
        e_auds[fname] = res["audio"]
        extra: dict[str, Any] = {"tier": tier, "rtf": res["rtf"], "dry_mix": 0.0, "is_unidirectional_external": True}
        if res["sav_result"] is not None:
            extra["sav_peak_v_nl_ratio"] = round(float(res["sav_result"].peak_v_nl_ratio), 5)
            extra["sav_rel_energy_err"] = float(res["sav_result"].rel_energy_balance_err)
        wavs.append(_summarize(res["audio"], fname, desc, res["render_time_s"], extra))
        progress.log(fname, "completed", render_time_s=round(res["render_time_s"], 3))

    plot_audio_overview(
        e_auds["E02_ext_sine_sweep_ride.wav"],
        48000,
        title="CY5.5 External Excitation Demo: Sine Sweep (120 Hz -> 10 kHz) Driving Bright Ride",
        out_path=PLOT_DIR / "cy55_overview_ext_sine_sweep.png",
    )
    return {"wavs": wavs, "elapsed_s": round(time.perf_counter() - t0, 2)}


def run_stage_combo(presets: dict[str, Any], progress: ProgressLogger) -> dict[str, Any]:
    """Lightweight CY5.5 Combined Performance (Hi-Hat w/ Improved Chick + Bright Ride Stoch + 16\" Crash Stoch)."""
    print("\n=== CY5.5 Stage 5: Combined Performance (All-Lightweight Stochastic + Improved Chick) ===", flush=True)
    t0 = time.perf_counter()
    dur = 8.5
    sr = 48000
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    art_ride = compile_cymbal(presets["cy5_ride_bright"], q_std, ROOT, build_nonlinear=False)
    art_crash = compile_cymbal(presets["cy5_crash_16_thin"], q_std, ROOT, build_nonlinear=False)
    hh_pair = compile_hihat_pair(HiHatPairParams(), ROOT, sample_rate=sr)

    hh_evs = [
        StrikeEvent(0.05, 0.76, 0.0, 0.74, 0.68, "bow"), StrikeEvent(0.30, 0.78, 0.3, 0.52, 0.66, "bow"),
        StrikeEvent(0.55, 0.76, 0.6, 0.78, 0.70, "bow"), StrikeEvent(0.80, 0.78, 0.9, 0.54, 0.66, "bow"),
        StrikeEvent(1.05, 0.76, 1.2, 0.75, 0.68, "bow"), StrikeEvent(1.30, 0.78, 1.5, 0.55, 0.66, "bow"),
        StrikeEvent(1.55, 0.80, 1.8, 0.78, 0.70, "bow"), StrikeEvent(1.78, 0.90, 2.1, 0.80, 0.68, "edge"),
    ]
    hh_pedals = [
        PedalControlPoint(0.0, -0.15), PedalControlPoint(1.74, -0.15), PedalControlPoint(1.78, 12.0),
        PedalControlPoint(1.98, 12.0), PedalControlPoint(2.00, -0.18), PedalControlPoint(2.40, 12.0),
        PedalControlPoint(2.48, 12.0), PedalControlPoint(2.505, -0.18), PedalControlPoint(3.40, 12.0),
        PedalControlPoint(3.48, 12.0), PedalControlPoint(3.505, -0.18), PedalControlPoint(4.40, 12.0),
        PedalControlPoint(4.48, 12.0), PedalControlPoint(4.505, -0.18), PedalControlPoint(8.50, -0.18),
    ]
    ride_evs = [
        StrikeEvent(2.50, 0.60, 0.0, 0.72, 0.65, "bow"), StrikeEvent(2.83, 0.62, 0.3, 0.52, 0.62, "bow"),
        StrikeEvent(3.00, 0.60, 0.6, 0.75, 0.66, "bow"), StrikeEvent(3.50, 0.20, 0.9, 0.72, 0.65, "bell"),
        StrikeEvent(3.83, 0.62, 1.2, 0.54, 0.62, "bow"), StrikeEvent(4.00, 0.60, 1.5, 0.76, 0.66, "bow"),
        StrikeEvent(4.50, 0.62, 1.8, 0.78, 0.66, "bow"), StrikeEvent(4.83, 0.20, 2.1, 0.70, 0.65, "bell"),
    ]
    crash_evs = [
        StrikeEvent(2.00, 0.93, 0.0, 0.85, 0.68, "edge"),
        StrikeEvent(5.20, 0.93, 0.8, 0.94, 0.70, "edge"),
    ]

    sc_ride = StochasticConfig(
        enabled=True, randomness=0.45, excitation_noise=0.30, strike_variation=0.40,
        modal_drift=0.35, modal_diffusion=0.55, shimmer=0.25,
    )
    sc_crash = StochasticConfig(
        enabled=True, randomness=0.85, excitation_noise=0.55, wash=0.70,
        shimmer=0.60, modal_diffusion=0.80, modal_drift=0.45, strike_variation=0.35,
    )

    res_hh = render_hihat_events(hh_pair, hh_evs, hh_pedals, duration_s=dur, pedal_chick_character=0.90, open_shimmer=0.30)
    res_ride = render_cymbal_stochastic(art_ride, ride_evs, duration_s=dur, stochastic=sc_ride, tier_override="standard")
    res_crash = render_cymbal_stochastic(art_crash, crash_evs, duration_s=dur, stochastic=sc_crash, tier_override="standard")

    mix = 0.72 * res_hh["audio"] + 0.85 * res_ride["audio"] + 0.65 * res_crash["audio"]
    fname = "M01_cy55_combo_stoch_chick.wav"
    _save_pair(mix, fname, sr)
    plot_audio_overview(
        mix, sr, title="CY5.5 Combined Performance (Hi-Hat w/ Improved Chick + Bright Ride Stoch + 16\" Crash Stoch)",
        out_path=PLOT_DIR / "cy55_overview_combo.png",
    )
    progress.log(fname, "completed", elapsed_s=round(time.perf_counter() - t0, 2))
    return {
        "wav": _summarize(
            mix, fname,
            "CY5.5 Combined Performance: Improved Hi-Hat Chick + Bright Ride Stoch + 16\" Crash Stoch (ZERO Full SAV!)",
            time.perf_counter() - t0,
            {
                "component_times_s": {
                    "hihat_cy55": round(res_hh["render_time_s"], 3),
                    "ride_std_stoch": round(res_ride["render_time_s"], 3),
                    "crash16_std_stoch": round(res_crash["render_time_s"], 3),
                }
            },
        )
    }


def run_stage_exciters(presets: dict[str, Any], progress: ProgressLogger) -> dict[str, Any]:
    """CY5.5 Stage 6: Unified Exciter System — Stick / Mallet / Brush on Ride, Crash & Hi-Hat."""
    print("\n=== CY5.5 Stage 6: Brush & Mallet Exciters (Ride, Crash Swell, Hi-Hat Brush) ===", flush=True)
    t0 = time.perf_counter()
    sr = 48000
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    art_ride = compile_cymbal(presets["cy5_ride_bright"], q_std, ROOT, build_nonlinear=False)
    art_crash18 = compile_cymbal(presets["cy5_crash_18_medium"], q_std, ROOT, build_nonlinear=False)
    hh_pair = compile_hihat_pair(HiHatPairParams(), ROOT, sample_rate=sr)

    # Identical 4-hit comparison phrase (Bow soft -> Bow med -> Bell -> Edge) for Stick vs Mallet!
    comp_hits = [
        StrikeEvent(0.05, 0.62, 0.0, 0.55, 0.65, "bow"),
        StrikeEvent(1.05, 0.62, 0.3, 0.80, 0.65, "bow"),
        StrikeEvent(2.05, 0.20, 0.6, 0.72, 0.65, "bell"),
        StrikeEvent(3.05, 0.90, 0.9, 0.82, 0.65, "edge"),
    ]
    wavs: list[dict[str, Any]] = []
    x_auds: dict[str, np.ndarray] = {}

    # X01: Stick reference (same 4 hits)
    fname = "X01_ride_exciter_stick_ref.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_x01 = render_cymbal(art_ride, comp_hits, duration_s=5.0, tier_override="standard")
    _save_pair(r_x01["audio"], fname)
    x_auds[fname] = r_x01["audio"]
    wavs.append(_summarize(r_x01["audio"], fname, "CY5.5 Exciter Compare: Bright Ride + Stick (Bow/Bell/Edge reference)", r_x01["render_time_s"], {"exciter_kind": "stick"}))
    progress.log(fname, "completed", render_time_s=round(r_x01["render_time_s"], 3))

    # X02: Soft Felt Mallet (Bidirectional Hertz + 5-pt contact area averaging)
    fname = "X02_ride_mallet_soft_felt_hertz.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_x02 = render_mallet_cymbal(art_ride, comp_hits, duration_s=5.0, mallet=get_mallet_preset("soft_felt", "hertz"))
    _save_pair(r_x02["audio"], fname)
    x_auds[fname] = r_x02["audio"]
    wavs.append(_summarize(r_x02["audio"], fname, "CY5.5 Exciter Compare: Bright Ride + Soft Felt Mallet (Hertz + 5-pt area)", r_x02["render_time_s"], {"exciter_kind": "mallet", "mallet_diag": r_x02["diagnostics"]}))
    progress.log(fname, "completed", render_time_s=round(r_x02["render_time_s"], 3))

    # X03: Hard Rubber Mallet (Bidirectional Hertz + compact contact area)
    fname = "X03_ride_mallet_hard_rubber_hertz.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_x03 = render_mallet_cymbal(art_ride, comp_hits, duration_s=5.0, mallet=get_mallet_preset("hard_rubber", "hertz"))
    _save_pair(r_x03["audio"], fname)
    x_auds[fname] = r_x03["audio"]
    wavs.append(_summarize(r_x03["audio"], fname, "CY5.5 Exciter Compare: Bright Ride + Hard Rubber Mallet (Hertz)", r_x03["render_time_s"], {"exciter_kind": "mallet", "mallet_diag": r_x03["diagnostics"]}))
    progress.log(fname, "completed", render_time_s=round(r_x03["render_time_s"], 3))

    # X04: Soft Felt Mallet (Lightweight Smooth Pulse mode — Hertz vs Pulse comparison)
    fname = "X04_ride_mallet_soft_pulse_light.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_x04 = render_mallet_cymbal(art_ride, comp_hits, duration_s=5.0, mallet=get_mallet_preset("soft_felt", "smooth_pulse"))
    _save_pair(r_x04["audio"], fname)
    x_auds[fname] = r_x04["audio"]
    wavs.append(_summarize(r_x04["audio"], fname, "CY5.5 Exciter Compare: Bright Ride + Soft Felt Mallet (Lightweight Smooth Pulse)", r_x04["render_time_s"], {"exciter_kind": "mallet", "mallet_diag": r_x04["diagnostics"]}))
    progress.log(fname, "completed", render_time_s=round(r_x04["render_time_s"], 3))

    # X05: Ride Brush Jazz Swing (Tap + subtle short Sweep/Slap accents on identical swing tempo!)
    swing_base, _ = build_jazz_swing_pattern(bpm=142.0, bars=2)
    brush_swing_gestures: list[BrushGesture] = []
    for idx, ev in enumerate(swing_base):
        is_accent = ev.velocity >= 0.72
        kind = "slap" if (idx % 6 == 3) else "tap"
        brush_swing_gestures.append(
            BrushGesture(
                kind=kind, start_s=ev.time_s, duration_s=0.022 if kind == "tap" else 0.032,
                r_start=float(np.clip(ev.radius_norm + 0.06, 0.55, 0.90)), theta_start=ev.angle_rad,
                velocity=ev.velocity, pressure=0.68 if is_accent else 0.50,
            )
        )
        # Add subtle connecting short brush sweep on beat 2 & 4
        if idx % 3 == 1:
            brush_swing_gestures.append(
                BrushGesture(
                    kind="sweep", start_s=ev.time_s + 0.03, duration_s=0.22,
                    r_start=0.62, theta_start=ev.angle_rad, r_end=0.80, theta_end=ev.angle_rad + 0.75,
                    velocity=0.52, pressure=0.42, sweep_speed=0.55, fade_s=0.03,
                )
            )
    bp_ride_swing = BrushParams(brush_density=0.75, wire_stiffness=0.56, pressure=0.62, sweep_speed=0.58, contact_spread_norm=0.10, direct_scrape_mix=0.20, seed=5531)
    fname = "X05_ride_brush_jazz_swing.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_x05 = render_brush_cymbal(art_ride, brush_swing_gestures, duration_s=6.0, brush=bp_ride_swing)
    _save_pair(r_x05["audio"], fname)
    x_auds[fname] = r_x05["audio"]
    wavs.append(_summarize(r_x05["audio"], fname, "CY5.5 Exciter Compare: Bright Ride + Wire Brush Jazz Swing (Tap + Slap + Short Sweeps)", r_x05["render_time_s"], {"exciter_kind": "brush", "brush_diag": r_x05["diagnostics"]}))
    progress.log(fname, "completed", render_time_s=round(r_x05["render_time_s"], 3))

    # X06: Ride Brush Continuous Sweep, Scrape & Swirl (click-free moving trajectory + free decay)
    brush_sweep_gestures = [
        BrushGesture("sweep", start_s=0.08, duration_s=0.75, r_start=0.52, theta_start=0.0, r_end=0.88, theta_end=1.4, velocity=0.78, pressure=0.68, sweep_speed=0.68, fade_s=0.045),
        BrushGesture("scrape", start_s=1.05, duration_s=0.55, r_start=0.90, theta_start=1.5, r_end=0.45, theta_end=2.2, velocity=0.82, pressure=0.72, sweep_speed=0.75, fade_s=0.035),
        BrushGesture("swirl", start_s=1.80, duration_s=1.85, r_start=0.56, theta_start=0.2, r_end=0.84, theta_end=4.5, velocity=0.72, pressure=0.62, sweep_speed=0.60, fade_s=0.065),
    ]
    bp_sweep = BrushParams(brush_density=0.80, wire_stiffness=0.52, pressure=0.68, sweep_speed=0.65, contact_spread_norm=0.12, direct_scrape_mix=0.24, seed=5532)
    fname = "X06_ride_brush_sweep_swirl.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_x06 = render_brush_cymbal(art_ride, brush_sweep_gestures, duration_s=5.2, brush=bp_sweep)
    _save_pair(r_x06["audio"], fname)
    x_auds[fname] = r_x06["audio"]
    wavs.append(_summarize(r_x06["audio"], fname, "CY5.5 Exciter Compare: Bright Ride + Wire Brush Sweep, Scrape & Swirl (click-free)", r_x06["render_time_s"], {"exciter_kind": "brush", "brush_diag": r_x06["diagnostics"]}))
    progress.log(fname, "completed", render_time_s=round(r_x06["render_time_s"], 3))

    # X07: 18" Medium Crash Mallet Roll / Expressive Cymbal Swell
    swell_evs = generate_mallet_roll_events(
        start_s=0.05, roll_duration_s=2.8, peak_time_frac=0.66, hits_per_sec=17.0,
        min_velocity=0.14, peak_velocity=0.88, end_velocity=0.12, radius_norm=0.86, mallet_hardness=0.10, seed=5540,
    )
    sc_swell = StochasticConfig(enabled=True, randomness=0.55, modal_diffusion=0.75, modal_drift=0.35, shimmer=0.35, excitation_noise=0.0, strike_variation=0.0)
    fname = "X07_crash18_mallet_swell.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_x07 = render_mallet_cymbal(art_crash18, swell_evs, duration_s=5.8, mallet=get_mallet_preset("soft_felt", "hertz"), stochastic=sc_swell)
    _save_pair(r_x07["audio"], fname)
    x_auds[fname] = r_x07["audio"]
    wavs.append(_summarize(r_x07["audio"], fname, "CY5.5 Exciter Demo: 18\" Medium Crash Soft Felt Mallet Roll / Cymbal Swell", r_x07["render_time_s"], {"exciter_kind": "mallet", "mallet_diag": r_x07["diagnostics"]}))
    progress.log(fname, "completed", render_time_s=round(r_x07["render_time_s"], 3))

    # X08: 14" Hi-Hat Continuous Brush Groove (Closed Tap/Sweep -> Half-Open Sizzle -> Closed Tap)
    hh_brush_gestures: list[BrushGesture] = []
    for k in range(12):
        tk = 0.05 + k * 0.25
        accent = (k % 2 == 0)
        hh_brush_gestures.append(
            BrushGesture("tap", start_s=tk, duration_s=0.020, r_start=0.76, theta_start=0.25 * k, velocity=0.78 if accent else 0.52, pressure=0.65 if accent else 0.48)
        )
        if k in (1, 3, 5, 7, 9):
            hh_brush_gestures.append(
                BrushGesture("sweep", start_s=tk + 0.04, duration_s=0.19, r_start=0.66, theta_start=0.25 * k, r_end=0.88, theta_end=0.25 * k + 0.9, velocity=0.68, pressure=0.58, sweep_speed=0.65, fade_s=0.025)
            )
    # Final half-open swirl accent
    hh_brush_gestures.append(
        BrushGesture("swirl", start_s=3.05, duration_s=0.75, r_start=0.64, theta_start=0.0, r_end=0.90, theta_end=3.2, velocity=0.74, pressure=0.62, sweep_speed=0.68, fade_s=0.04)
    )
    hh_brush_pedals = [
        PedalControlPoint(0.0, -0.15), PedalControlPoint(1.50, -0.15),
        PedalControlPoint(1.56, 0.50), PedalControlPoint(2.50, 0.50),
        PedalControlPoint(2.56, -0.15), PedalControlPoint(3.00, -0.15),
        PedalControlPoint(3.06, 0.65), PedalControlPoint(3.85, 0.65),
        PedalControlPoint(3.92, -0.15), PedalControlPoint(4.50, -0.15),
    ]
    bp_hh = BrushParams(brush_density=0.80, wire_stiffness=0.60, pressure=0.65, sweep_speed=0.65, contact_spread_norm=0.09, direct_scrape_mix=0.24, seed=5535)
    fname = "X08_hihat14_brush_groove.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_x08 = render_brush_hihat(hh_pair, hh_brush_gestures, hh_brush_pedals, duration_s=4.5, brush=bp_hh)
    _save_pair(r_x08["audio"], fname)
    x_auds[fname] = r_x08["audio"]
    wavs.append(_summarize(r_x08["audio"], fname, "CY5.5 Exciter Demo: 14\" Hi-Hat Continuous Wire Brush Groove (Closed / Half-Open Sizzle)", r_x08["render_time_s"], {"exciter_kind": "brush", "brush_diag": r_x08["diagnostics"]}))
    progress.log(fname, "completed", render_time_s=round(r_x08["render_time_s"], 3))

    # Plots: Ride Exciter comparison + Mallet Swell & Brush Sweep overviews
    plot_multi_spectrum_comparison(
        [
            ("Stick Reference (X01)", normalize_audio(x_auds["X01_ride_exciter_stick_ref.wav"], -1.0)),
            ("Hard Rubber Mallet Hertz (X03)", normalize_audio(x_auds["X03_ride_mallet_hard_rubber_hertz.wav"], -1.0)),
            ("Soft Felt Mallet Hertz (X02)", normalize_audio(x_auds["X02_ride_mallet_soft_felt_hertz.wav"], -1.0)),
            ("Soft Felt Smooth Pulse (X04)", normalize_audio(x_auds["X04_ride_mallet_soft_pulse_light.wav"], -1.0)),
            ("Brush Jazz Swing (X05)", normalize_audio(x_auds["X05_ride_brush_jazz_swing.wav"], -1.0)),
            ("Brush Sweep/Swirl (X06)", normalize_audio(x_auds["X06_ride_brush_sweep_swirl.wav"], -1.0)),
        ],
        sr,
        title="CY5.5 Unified Exciter Comparison on Bright Ride (Stick vs Mallet vs Brush)",
        out_path=PLOT_DIR / "cy55_exciters_ride_comparison.png",
    )
    plot_audio_overview(
        x_auds["X07_crash18_mallet_swell.wav"], sr,
        title="CY5.5 18\" Medium Crash — Soft Felt Mallet Roll / Cymbal Swell",
        out_path=PLOT_DIR / "cy55_overview_crash18_mallet_swell.png",
    )
    plot_audio_overview(
        x_auds["X06_ride_brush_sweep_swirl.wav"], sr,
        title="CY5.5 Bright Ride — Wire Brush Sweep, Scrape & Swirl (Click-Free Moving Excitation)",
        out_path=PLOT_DIR / "cy55_overview_ride_brush_sweep.png",
    )
    return {"wavs": wavs, "elapsed_s": round(time.perf_counter() - t0, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CY5.5 experiments (single-thread, resumable).")
    parser.add_argument("--stage", choices=["ride", "crash", "hihat", "external", "combo", "exciters", "all"], default="all")
    args = parser.parse_args()

    t_all = time.perf_counter()
    progress = ProgressLogger(META_DIR / "cy55_progress.jsonl")
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    presets = build_cy5_preset_library(ROOT)

    rep_path = META_DIR / "cy55_report.json"
    report: dict[str, Any] = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}

    if args.stage in ("ride", "all"):
        report["stage_ride"] = run_stage_ride(presets, progress)
    if args.stage in ("crash", "all"):
        report["stage_crash"] = run_stage_crash(presets, progress)
    if args.stage in ("hihat", "all"):
        report["stage_hihat"] = run_stage_hihat(progress)
    if args.stage in ("external", "all"):
        report["stage_external"] = run_stage_external(presets, progress)
    if args.stage in ("combo", "all"):
        report["stage_combo"] = run_stage_combo(presets, progress)
    if args.stage in ("exciters", "all"):
        report["stage_exciters"] = run_stage_exciters(presets, progress)

    all_wavs: list[dict[str, Any]] = []
    for k in ("stage_ride", "stage_crash", "stage_hihat", "stage_external", "stage_exciters"):
        if k in report and "wavs" in report[k]:
            all_wavs.extend(report[k]["wavs"])
    if "stage_combo" in report and "wav" in report["stage_combo"]:
        all_wavs.append(report["stage_combo"]["wav"])

    report.update(
        {
            "version": __version__,
            "phase": "CY5.5",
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
        f"\nCY5.5 completed ({args.stage}) in {report['run_elapsed_s']}s | wavs={len(all_wavs)} "
        f"| clipped={report['any_clipped']} | nonfinite={report['any_nonfinite']} "
        f"| threads={report['runtime_limits']['os_threads']} | peak_rss={report['runtime_limits']['peak_rss_mb']} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
