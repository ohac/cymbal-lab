#!/usr/bin/env python3
"""CY5.5 Final Supplement runner (single-thread, nice -n 15, deterministic).

Generates 8 representative listening WAVs (+ normalized -1 dBFS copies) in outputs/wav/cy55_supp/:
  S01: Independent OU Modal Drift ONLY — CY4 Natural Ride, Jazz Swing (vs R01, R03, R05)
  S02: Independent OU Modal Drift ONLY — CY4 Natural Ride, Lingering Restrikes (vs R08)
  S03: Rivet Sizzle Ride (Weak, 3 rivets) — Bright Ride, Stick Jazz Swing
  S04: Rivet Sizzle Ride (Medium, 4 rivets) — Bright Ride, Stick Jazz Swing + sustain tail
  S05: Chain Sizzle Ride (14-bead draped chain) — Bright Ride, Stick Jazz Swing
  S06: Sizzle Ride (Rivet) played with Wire Brush (Jazz Swing + Sweep)
  S07: Sizzle Ride (Rivet) played with Soft Felt Mallet (Warm hits + gentle swell)
  S08: Brush Ride Jazz Swing adjusted candidate (warmer mid-body, denser cluster, balanced scrape vs X05)

Also runs Noise Sizzle vs Stochastic Sizzle vs Hybrid Sizzle comparison metrics!
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cymbal_lab.runtime import enforce_single_thread_blas, inspect_blas_runtime

enforce_single_thread_blas(force=True)

import matplotlib
matplotlib.use("Agg")
import numpy as np

from cymbal_lab import StrikeEvent, __version__, read_wav, save_wav
from cymbal_lab.analysis import plot_audio_overview, plot_multi_spectrum_comparison
from cymbal_lab.cache import ProgressLogger, atomic_write_json
from cymbal_lab.engine import ComputeQualityConfig, build_cy5_preset_library, compile_cymbal
from cymbal_lab.exciters import (
    BrushGesture,
    BrushParams,
    generate_mallet_roll_events,
    get_mallet_preset,
    render_brush_cymbal,
    render_mallet_cymbal,
)
from cymbal_lab.reference_analysis import analyze_cymbal_recording_detailed
from cymbal_lab.sizzle import SizzleConfig, get_sizzle_preset
from cymbal_lab.stochastic import StochasticConfig, render_cymbal_stochastic
from cymbal_lab.synth import normalize_audio

sys.path.insert(0, str(ROOT / "experiments"))
from run_cy1 import build_jazz_swing_pattern, build_lingering_restrike_pattern

WAV_DIR = ROOT / "outputs" / "wav" / "cy55_supp"
NORM_DIR = WAV_DIR / "normalized"
PLOT_DIR = ROOT / "outputs" / "plots" / "cy55_supp"
META_DIR = ROOT / "outputs" / "metadata"


def _save_pair(audio: np.ndarray, fname: str, sr: int = 48000) -> None:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    save_wav(WAV_DIR / fname, audio, sr)
    save_wav(NORM_DIR / f"{Path(fname).stem}_norm_-1dBFS.wav", normalize_audio(audio, -1.0), sr)


def _summarize(audio: np.ndarray, fname: str, desc: str, render_s: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    det = analyze_cymbal_recording_detailed(audio, 48000, label=fname, run_esprit=False)
    rec: dict[str, Any] = {
        "file": f"outputs/wav/cy55_supp/{fname}",
        "normalized_copy": f"outputs/wav/cy55_supp/normalized/{Path(fname).stem}_norm_-1dBFS.wav",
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


def main() -> None:
    t_all = time.perf_counter()
    sr = 48000
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    progress = ProgressLogger(META_DIR / "cy55_supp_progress.jsonl")

    presets = build_cy5_preset_library(ROOT)
    q_std = ComputeQualityConfig(tier="standard", linear_mode_count=512, nonlinear_mode_count=0, oversample=2)
    art_nat = compile_cymbal(presets["cy5_ride_natural"], q_std, ROOT, build_nonlinear=False)
    art_bright = compile_cymbal(presets["cy5_ride_bright"], q_std, ROOT, build_nonlinear=False)

    swing_evs, swing_dur = build_jazz_swing_pattern()  # exact same pattern as R01, R03, R05!
    restrike_evs, restrike_dur = build_lingering_restrike_pattern()  # exact same pattern as R08!

    wavs: list[dict[str, Any]] = []
    auds: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 1. Independent OU Modal Drift ONLY (S01 Jazz Swing, S02 Restrikes)
    # ------------------------------------------------------------------
    print("\n=== CY5.5 Supplement Part 1: Standalone Independent OU Modal Drift (S01, S02) ===", flush=True)
    sc_drift_only = StochasticConfig(
        enabled=True,
        randomness=1.0,
        modal_drift=0.65,           # exact C1 ablation setting (Mod: 21.4% -> 7.1%, TailR: 0.762 -> 0.442!)
        drift_shared_fraction=0.0,  # strictly independent per mode (C1)
        excitation_noise=0.0,
        strike_variation=0.0,
        modal_diffusion=0.0,
        shimmer=0.0,
        wash=0.0,
        instrument_seed=101,
        performance_seed=202,
        noise_seed=303,
    )

    for fname, evs, dur, desc in [
        ("S01_ride_cy4_std_drift_only_swing.wav", swing_evs, swing_dur,
         "CY5.5 Supp: Independent OU Modal Drift ONLY (C1, shared=0.0) — CY4 Natural Ride, Jazz Swing (vs R01/R03/R05)"),
        ("S02_ride_cy4_std_drift_only_restrikes.wav", restrike_evs, restrike_dur,
         "CY5.5 Supp: Independent OU Modal Drift ONLY (C1, shared=0.0) — CY4 Natural Ride, Lingering Restrikes (vs R08)"),
    ]:
        print(f"  [RENDER] {fname}...", flush=True)
        r = render_cymbal_stochastic(art_nat, evs, dur, sc_drift_only, tier_override="standard")
        _save_pair(r["audio"], fname)
        auds[fname] = r["audio"]
        rec = _summarize(r["audio"], fname, desc, r["render_time_s"], {
            "rtf": r["rtf"], "stochastic_diagnostics": r["stochastic_diagnostics"],
        })
        wavs.append(rec)
        print(f"     t={r['render_time_s']:.2f}s | Cent={rec['basic']['global_spectral_centroid_hz']:.0f}Hz | "
              f"Mod={rec['flux_wash_tail']['tail_mod_rms_pct']:.1f}% | TailR={rec['flux_wash_tail']['tail_max_autocorr_r']:.3f}", flush=True)
        progress.log(fname, "completed", render_time_s=r["render_time_s"])

    # ------------------------------------------------------------------
    # 2. Sizzle Cymbal Mode Comparison (Noise vs Stochastic vs Hybrid) & WAVs (S03-S07)
    # ------------------------------------------------------------------
    print("\n=== CY5.5 Supplement Part 2: Sizzle Cymbal (Rivet / Chain / Brush / Mallet, S03-S07) ===", flush=True)
    # Quick quantitative mode comparison on a single medium bow strike (3.5 s)
    single_bow = [StrikeEvent(0.03, 0.62, 0.0, 0.78, 0.65, "bow")]
    sizzle_mode_compare: list[dict[str, Any]] = []
    for m_name, sz_cfg in [
        ("off", SizzleConfig(enabled=False)),
        ("noise_only_rivet", SizzleConfig(enabled=True, sizzle_amount=0.70, sizzle_type="rivet", sizzle_mode="noise", contact_count=4, seed=5580)),
        ("stochastic_only_rivet", SizzleConfig(enabled=True, sizzle_amount=0.70, sizzle_type="rivet", sizzle_mode="stochastic", contact_count=4, seed=5580)),
        ("hybrid_rivet", get_sizzle_preset("rivet_medium", seed=5580)),
        ("hybrid_chain", get_sizzle_preset("chain", seed=5581)),
    ]:
        r_cmp = render_cymbal_stochastic(art_bright, single_bow, 3.5, StochasticConfig(enabled=False), tier_override="standard", sizzle=sz_cfg)
        det = analyze_cymbal_recording_detailed(r_cmp["audio"], sr, label=m_name, run_esprit=False)
        szd = r_cmp.get("sizzle_diagnostics", {"enabled": False, "total_collisions": 0, "sizzle_direct_rms_ratio": 0.0})
        row = {
            "mode": m_name,
            "render_time_s": r_cmp["render_time_s"],
            "centroid_hz": round(det["basic"]["global_spectral_centroid_hz"], 1),
            "flux": round(det["flux_wash_tail"]["mean_timbral_flux"], 3),
            "air_energy_pct": det["third_octave"]["macro_bands"]["Air/Shimmer (8-20 kHz)"]["energy_share_pct"],
            "air_t60_s": det["third_octave"]["macro_bands"]["Air/Shimmer (8-20 kHz)"]["median_t60_s"],
            "total_collisions": szd.get("total_collisions", 0),
            "sizzle_direct_rms_ratio": szd.get("sizzle_direct_rms_ratio", 0.0),
        }
        sizzle_mode_compare.append(row)
        print(f"  [CMP] {m_name:22s} | t={row['render_time_s']:.2f}s | Cent={row['centroid_hz']:6.0f}Hz | "
              f"Flux={row['flux']:.3f} | Coll={row['total_collisions']:4d} | SzRatio={row['sizzle_direct_rms_ratio']:.3f}", flush=True)

    # Subtle musical stochastic layer on Bright Ride for natural Stick Sizzle Jazz Swing
    sc_ride_mild = StochasticConfig(
        enabled=True, randomness=0.35, modal_drift=0.45, drift_shared_fraction=0.0,
        modal_diffusion=0.45, strike_variation=0.35, excitation_noise=0.0, shimmer=0.0,
    )

    for fname, sz_cfg, desc in [
        ("S03_ride_sizzle_rivet_mild.wav", get_sizzle_preset("rivet_mild", seed=5580),
         "CY5.5 Supp: Rivet Sizzle Ride (Weak, 3 rivets) — Bright Ride, Stick Jazz Swing"),
        ("S04_ride_sizzle_rivet_med.wav", get_sizzle_preset("rivet_medium", seed=5582),
         "CY5.5 Supp: Rivet Sizzle Ride (Medium, 4 rivets) — Bright Ride, Stick Jazz Swing + sustain tail"),
        ("S05_ride_sizzle_chain.wav", get_sizzle_preset("chain", seed=5584),
         "CY5.5 Supp: Chain Sizzle Ride (14-bead draped chain) — Bright Ride, Stick Jazz Swing"),
    ]:
        print(f"  [RENDER] {fname}...", flush=True)
        r = render_cymbal_stochastic(art_bright, swing_evs, swing_dur, sc_ride_mild, tier_override="standard", sizzle=sz_cfg)
        _save_pair(r["audio"], fname)
        auds[fname] = r["audio"]
        rec = _summarize(r["audio"], fname, desc, r["render_time_s"], {
            "rtf": r["rtf"], "sizzle_diagnostics": r.get("sizzle_diagnostics"),
        })
        wavs.append(rec)
        print(f"     t={r['render_time_s']:.2f}s | Cent={rec['basic']['global_spectral_centroid_hz']:.0f}Hz | "
              f"Coll={r['sizzle_diagnostics']['total_collisions']} | SzRatio={r['sizzle_diagnostics']['sizzle_direct_rms_ratio']:.3f}", flush=True)
        progress.log(fname, "completed", render_time_s=r["render_time_s"])

    # S06: Sizzle Ride (Rivet Medium) played with Wire Brush (Jazz Swing + Sweeps)
    brush_sizzle_gestures: list[BrushGesture] = []
    for idx, ev in enumerate(swing_evs):
        kind = "slap" if (idx % 6 == 3) else "tap"
        brush_sizzle_gestures.append(
            BrushGesture(
                kind=kind, start_s=ev.time_s, duration_s=0.025 if kind == "tap" else 0.035,
                r_start=float(np.clip(ev.radius_norm + 0.04, 0.54, 0.88)), theta_start=ev.angle_rad,
                velocity=ev.velocity, pressure=0.68 if ev.velocity >= 0.72 else 0.54,
            )
        )
        if idx % 3 == 1:
            brush_sizzle_gestures.append(
                BrushGesture(
                    kind="sweep", start_s=ev.time_s + 0.03, duration_s=0.25,
                    r_start=0.58, theta_start=ev.angle_rad, r_end=0.82, theta_end=ev.angle_rad + 0.80,
                    velocity=0.58, pressure=0.48, sweep_speed=0.58, fade_s=0.03,
                )
            )
    bp_v2 = BrushParams(
        brush_density=0.88,
        wire_stiffness=0.40,   # slightly warmer body than X05's 0.56!
        pressure=0.66,
        sweep_speed=0.58,
        contact_spread_norm=0.13,
        direct_scrape_mix=0.30,
        seed=5590,
    )
    fname = "S06_ride_sizzle_brush.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_s06 = render_brush_cymbal(
        art_bright, brush_sizzle_gestures, duration_s=swing_dur, brush=bp_v2,
        sizzle=get_sizzle_preset("rivet_medium", seed=5586), modal_drift=0.30,
    )
    _save_pair(r_s06["audio"], fname)
    auds[fname] = r_s06["audio"]
    wavs.append(_summarize(r_s06["audio"], fname,
        "CY5.5 Supp: Sizzle Ride (4 rivets) played with Wire Brush (Jazz Swing + Sweeps)",
        r_s06["render_time_s"], {"rtf": r_s06["rtf"], "brush_diag": r_s06["diagnostics"], "sizzle_diagnostics": r_s06.get("sizzle_diagnostics")}))
    progress.log(fname, "completed", render_time_s=r_s06["render_time_s"])

    # S07: Sizzle Ride (Rivet Medium) played with Soft Felt Mallet (warm hits + gentle roll bloom)
    mallet_sizzle_evs = [
        StrikeEvent(0.05, 0.66, 0.0, 0.65, 0.12, "bow"),
        StrikeEvent(1.25, 0.84, 0.6, 0.82, 0.12, "edge"),
    ] + generate_mallet_roll_events(
        start_s=2.40, roll_duration_s=1.8, peak_time_frac=0.65, hits_per_sec=15.0,
        min_velocity=0.18, peak_velocity=0.80, end_velocity=0.14, radius_norm=0.82, mallet_hardness=0.12, seed=5592,
    )
    fname = "S07_ride_sizzle_mallet.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_s07 = render_mallet_cymbal(
        art_bright, mallet_sizzle_evs, duration_s=6.5, mallet=get_mallet_preset("soft_felt", "hertz"),
        stochastic=StochasticConfig(enabled=True, randomness=0.35, modal_drift=0.35, modal_diffusion=0.45),
        sizzle=get_sizzle_preset("rivet_mild", seed=5588),
    )
    _save_pair(r_s07["audio"], fname)
    auds[fname] = r_s07["audio"]
    wavs.append(_summarize(r_s07["audio"], fname,
        "CY5.5 Supp: Sizzle Ride (4 rivets) played with Soft Felt Mallet (single hits + warm roll swell)",
        r_s07["render_time_s"], {"rtf": r_s07["rtf"], "mallet_diag": r_s07["diagnostics"], "sizzle_diagnostics": r_s07.get("sizzle_diagnostics")}))
    progress.log(fname, "completed", render_time_s=r_s07["render_time_s"])

    # ------------------------------------------------------------------
    # 3. Brush Ride Jazz Swing Adjusted Candidate (S08 vs X05)
    # ------------------------------------------------------------------
    print("\n=== CY5.5 Supplement Part 3: Brush Ride Jazz Swing Adjusted Candidate (S08 vs X05) ===", flush=True)
    fname = "S08_ride_brush_jazz_swing_v2.wav"
    print(f"  [RENDER] {fname}...", flush=True)
    r_s08 = render_brush_cymbal(
        art_bright, brush_sizzle_gestures, duration_s=swing_dur, brush=bp_v2, modal_drift=0.35,
    )
    _save_pair(r_s08["audio"], fname)
    auds[fname] = r_s08["audio"]
    rec_s08 = _summarize(r_s08["audio"], fname,
        "CY5.5 Supp: Brush Ride Jazz Swing Adjusted Candidate (warmer stiffness=0.40, density=0.88, spread=0.13, scrape=0.30, drift=0.35 vs X05)",
        r_s08["render_time_s"], {"rtf": r_s08["rtf"], "brush_diag": r_s08["diagnostics"]})
    wavs.append(rec_s08)
    print(f"     t={r_s08['render_time_s']:.2f}s | Cent={rec_s08['basic']['global_spectral_centroid_hz']:.0f}Hz | "
          f"Mod={rec_s08['flux_wash_tail']['tail_mod_rms_pct']:.1f}% | TailR={rec_s08['flux_wash_tail']['tail_max_autocorr_r']:.3f} | "
          f"ScrapeRatio={r_s08['diagnostics']['direct_scrape_rms_ratio']:.3f}", flush=True)
    progress.log(fname, "completed", render_time_s=r_s08["render_time_s"])

    # Plots
    x05_old, _ = read_wav(ROOT / "outputs/wav/cy55/X05_ride_brush_jazz_swing.wav")
    plot_multi_spectrum_comparison(
        [
            ("Rivet Mild Sizzle (S03)", normalize_audio(auds["S03_ride_sizzle_rivet_mild.wav"], -1.0)),
            ("Rivet Medium Sizzle (S04)", normalize_audio(auds["S04_ride_sizzle_rivet_med.wav"], -1.0)),
            ("Chain Sizzle (S05)", normalize_audio(auds["S05_ride_sizzle_chain.wav"], -1.0)),
            ("Brush Ride X05 (Before)", normalize_audio(x05_old, -1.0)),
            ("Brush Ride S08 (Adjusted)", normalize_audio(auds["S08_ride_brush_jazz_swing_v2.wav"], -1.0)),
        ],
        sr,
        title="CY5.5 Supplement: Rivet/Chain Sizzle Ride & Brush Ride Adjustment",
        out_path=PLOT_DIR / "cy55_supp_sizzle_and_brush.png",
    )
    plot_audio_overview(
        auds["S04_ride_sizzle_rivet_med.wav"], sr,
        title="CY5.5 Supplement: Rivet Sizzle Ride Medium (4 Rivets, Stick Jazz Swing)",
        out_path=PLOT_DIR / "cy55_supp_overview_rivet_sizzle.png",
    )
    plot_audio_overview(
        auds["S05_ride_sizzle_chain.wav"], sr,
        title="CY5.5 Supplement: Chain Sizzle Ride (14-Bead Chain, Stick Jazz Swing)",
        out_path=PLOT_DIR / "cy55_supp_overview_chain_sizzle.png",
    )

    report = {
        "version": __version__,
        "phase": "CY5.5-supplement",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "runtime_limits": inspect_blas_runtime(),
        "sizzle_mode_comparison": sizzle_mode_compare,
        "wavs": wavs,
        "any_clipped": any(w["basic"]["clipped"] for w in wavs),
        "any_nonfinite": any(not w["basic"]["all_finite"] for w in wavs),
        "total_wav_count": len(wavs),
        "plot_files": sorted(str(p.relative_to(ROOT)) for p in PLOT_DIR.glob("*.png")),
        "run_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    atomic_write_json(META_DIR / "cy55_supplement_report.json", report)
    print(
        f"\nCY5.5 Supplement completed in {report['run_elapsed_s']}s | wavs={len(wavs)} "
        f"| clipped={report['any_clipped']} | nonfinite={report['any_nonfinite']} "
        f"| threads={report['runtime_limits']['os_threads']} | peak_rss={report['runtime_limits']['peak_rss_mb']} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
