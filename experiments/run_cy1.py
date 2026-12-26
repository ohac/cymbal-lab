#!/usr/bin/env python3
"""Reproducible CY1 experiment runner.

Generates:
- 48 kHz 24-bit PCM mono WAVs at fixed output gain (preserving true velocity dynamics)
- Separate peak-normalized timbre-comparison WAVs under outputs/wav/normalized/
- Experimental isolated prototypes under outputs/wav/experimental/
- Comprehensive acoustic analysis & modal distribution plots under outputs/plots/
- Structured experiment metadata & benchmark JSON under outputs/metadata/cy1_report.json
"""

from __future__ import annotations

import copy
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

# Enforce single-thread BLAS/OMP BEFORE importing numpy/scipy
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

# Ensure src/ is importable when executed directly
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cymbal_lab import (
    CymbalConfig,
    CymbalSynthesizer,
    StrikeEvent,
    __version__,
    save_wav,
)
from cymbal_lab.analysis import (
    compute_basic_metrics,
    plot_audio_overview,
    plot_band_decay_comparison,
    plot_mode_count_benchmark,
    plot_mode_distributions,
    plot_multi_spectrum_comparison,
)
from cymbal_lab.nonlinear_proto import (
    EmpiricalNonlinearParams,
    render_empirical_nonlinear_experiment,
)
from cymbal_lab.synth import normalize_audio


def build_steady_ride_pattern(bpm: float = 132.0, bars: int = 2) -> tuple[list[StrikeEvent], float]:
    """Quarter-note steady ride pattern on Bow."""
    beat = 60.0 / bpm
    events: list[StrikeEvent] = []
    n_beats = bars * 4
    for i in range(n_beats):
        # Subtle natural hand angle variation across hits
        angle = 0.04 * ((i % 3) - 1)
        events.append(
            StrikeEvent.at_zone("bow", time_s=0.05 + i * beat, velocity=0.65, angle_rad=angle)
        )
    return events, 0.05 + n_beats * beat + 3.0


def build_jazz_swing_pattern(bpm: float = 138.0, bars: int = 2) -> tuple[list[StrikeEvent], float]:
    """Classic jazz swing ride pattern (spang-a-lang: 1, 2, 2-and-triplet, 3, 4, 4-and-triplet)."""
    beat = 60.0 / bpm
    swing_skip = (2.0 / 3.0) * beat  # triplet swing ratio
    events: list[StrikeEvent] = []
    for bar in range(bars):
        t_bar = 0.05 + bar * 4.0 * beat
        pattern = [
            (0.0 * beat, "bow", 0.68, 0.00),
            (1.0 * beat, "bow", 0.74, 0.05),
            (1.0 * beat + swing_skip, "bow", 0.42, -0.04),
            (2.0 * beat, "bow", 0.64, 0.02),
            (3.0 * beat, "bow", 0.76, 0.06),
            (3.0 * beat + swing_skip, "bow", 0.45, -0.03),
        ]
        for dt, zone, vel, ang in pattern:
            events.append(
                StrikeEvent.at_zone(zone, time_s=t_bar + dt, velocity=vel, angle_rad=ang)
            )
    return events, 0.05 + bars * 4.0 * beat + 3.5


def build_accented_ride_pattern(bpm: float = 136.0, bars: int = 2) -> tuple[list[StrikeEvent], float]:
    """Swing ride pattern with strong Bell accents and an Edge crash accent."""
    beat = 60.0 / bpm
    swing_skip = (2.0 / 3.0) * beat
    events: list[StrikeEvent] = []
    for bar in range(bars):
        t_bar = 0.05 + bar * 4.0 * beat
        pattern = [
            (0.0 * beat, "bell" if bar == 1 else "bow", 0.88 if bar == 1 else 0.66, 0.0),
            (1.0 * beat, "bow", 0.70, 0.04),
            (1.0 * beat + swing_skip, "bow", 0.42, -0.04),
            (2.0 * beat, "bell", 0.85, 0.02),
            (3.0 * beat, "bow", 0.72, 0.05),
            (3.0 * beat + swing_skip, "edge" if bar == 1 else "bow", 0.90 if bar == 1 else 0.46, 0.10),
        ]
        for dt, zone, vel, ang in pattern:
            events.append(
                StrikeEvent.at_zone(zone, time_s=t_bar + dt, velocity=vel, angle_rad=ang)
            )
    return events, 0.05 + bars * 4.0 * beat + 3.8


def build_soft_hard_mixed_pattern(bpm: float = 128.0) -> tuple[list[StrikeEvent], float]:
    """Explicit dynamic contrast: ghost/soft taps alternating with strong hits."""
    beat = 60.0 / bpm
    specs = [
        (0.0, "bow", 0.22),
        (0.5, "bow", 0.26),
        (1.0, "bow", 0.92),
        (2.0, "bow", 0.24),
        (2.5, "bow", 0.30),
        (3.0, "edge", 0.90),
        (4.5, "bell", 0.30),
        (5.0, "bell", 0.88),
    ]
    events = [
        StrikeEvent.at_zone(z, time_s=0.05 + b * beat, velocity=v)
        for b, z, v in specs
    ]
    return events, 0.05 + 6.0 * beat + 3.5


def build_lingering_restrike_pattern() -> tuple[list[StrikeEvent], float]:
    """Continuous re-strikes into an already-vibrating cymbal (build-up + rapid rolls)."""
    times_vels = [
        (0.05, "edge", 0.75),
        (0.55, "bow", 0.50),
        (0.85, "bow", 0.58),
        (1.08, "bow", 0.65),
        (1.24, "bow", 0.70),
        (1.36, "bow", 0.74),
        (1.46, "bow", 0.78),
        (1.54, "edge", 0.85),
        (2.30, "bell", 0.72),
    ]
    events = [
        StrikeEvent.at_zone(z, time_s=t, velocity=v, angle_rad=0.08 * idx)
        for idx, (t, z, v) in enumerate(times_vels)
    ]
    return events, 6.0


def main() -> None:
    wav_dir = ROOT / "outputs" / "wav"
    norm_dir = wav_dir / "normalized"
    exp_dir = wav_dir / "experimental"
    plot_dir = ROOT / "outputs" / "plots"
    meta_dir = ROOT / "outputs" / "metadata"
    for d in (wav_dir, norm_dir, exp_dir, plot_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    plate_cfg = CymbalConfig.load_json(ROOT / "presets" / "jazz_ride_plate.json")
    emp_cfg = CymbalConfig.load_json(ROOT / "presets" / "jazz_ride_empirical.json")

    # Instantiate primary Model B (Kirchhoff plate, 512 modes) & Model A (Empirical, 512 modes)
    synth_plate = CymbalSynthesizer(plate_cfg)
    synth_emp = CymbalSynthesizer(emp_cfg)

    wav_records: list[dict[str, Any]] = []
    plot_records: list[str] = []

    def record_wav(
        rel_name: str,
        audio: np.ndarray,
        sr: int,
        category: str,
        description: str,
        meta_extra: dict[str, Any] | None = None,
        also_save_normalized: bool = False,
    ) -> dict[str, Any]:
        out_path = wav_dir / rel_name
        save_wav(out_path, audio, sample_rate=sr, bit_depth=24)
        metrics = compute_basic_metrics(audio, sr)
        entry = {
            "file": str(out_path.relative_to(ROOT)),
            "category": category,
            "description": description,
            "normalized_copy": None,
            "metrics": metrics,
        }
        if meta_extra:
            entry.update(meta_extra)

        if also_save_normalized:
            norm_audio = normalize_audio(audio, target_peak_dbfs=-1.0)
            norm_path = norm_dir / (Path(rel_name).stem + "_norm_-1dBFS.wav")
            save_wav(norm_path, norm_audio, sample_rate=sr, bit_depth=24)
            entry["normalized_copy"] = str(norm_path.relative_to(ROOT))

        wav_records.append(entry)
        return entry

    # -----------------------------------------------------------------------
    # 1. Single strikes (Model B: Kirchhoff-Love Plate, 512 modes, fixed gain)
    # -----------------------------------------------------------------------
    print("[CY1] 1/6 Rendering single strikes (Model B: Kirchhoff Plate)...")
    single_specs = [
        ("single_bow_soft.wav", "bow", 0.28, 4.0, "Bow weak strike (v=0.28), fixed gain"),
        ("single_bow_medium.wav", "bow", 0.62, 4.5, "Bow medium strike (v=0.62), fixed gain"),
        ("single_bow_hard.wav", "bow", 0.95, 5.0, "Bow hard strike (v=0.95), fixed gain"),
        ("single_bell_medium.wav", "bell", 0.62, 4.5, "Bell medium strike (v=0.62), fixed gain"),
        ("single_edge_medium.wav", "edge", 0.62, 5.0, "Edge medium strike (v=0.62), fixed gain"),
        ("single_bow_long_decay.wav", "bow", 0.72, 10.0, "Bow long natural decay (10.0 s), fixed gain"),
    ]
    single_audios: dict[str, np.ndarray] = {}
    for fname, zone, vel, dur, desc in single_specs:
        res = synth_plate.render_single_strike(zone=zone, velocity=vel, duration_s=dur)
        single_audios[fname] = res.audio
        record_wav(
            fname,
            res.audio,
            res.sample_rate,
            category="single_strike_model_b",
            description=desc,
            meta_extra={
                "model_type": "kirchhoff_plate",
                "mode_count": synth_plate.modes.num_modes,
                "zone": zone,
                "velocity": vel,
                "render_time_s": res.render_time_s,
            },
            also_save_normalized=(fname in ("single_bow_soft.wav", "single_bow_medium.wav", "single_bow_hard.wav", "single_bell_medium.wav", "single_edge_medium.wav")),
        )

    # Model A (Empirical) comparison single strikes (Bow, Bell, Edge medium)
    print("[CY1] 2/6 Rendering Model A (Empirical) comparison & separated noise test...")
    emp_audios: dict[str, np.ndarray] = {}
    for zone in ("bow", "bell", "edge"):
        res_a = synth_emp.render_single_strike(zone=zone, velocity=0.62, duration_s=4.5)
        fname = f"compare_model_a_empirical_{zone}_medium.wav"
        emp_audios[zone] = res_a.audio
        record_wav(
            fname,
            res_a.audio,
            res_a.sample_rate,
            category="model_a_comparison",
            description=f"Model A (Empirical Inharmonic) {zone} medium strike (v=0.62), fixed gain",
            meta_extra={
                "model_type": "empirical_inharmonic",
                "mode_count": synth_emp.modes.num_modes,
                "zone": zone,
                "velocity": 0.62,
                "render_time_s": res_a.render_time_s,
            },
            also_save_normalized=True,
        )

    # Separated auxiliary stick-click noise comparison (Modal only vs Noise only vs Combined)
    res_noise = synth_plate.render_single_strike(
        zone="bow", velocity=0.62, duration_s=4.5, noise_mix_override=0.05
    )
    record_wav(
        "experimental/compare_stick_noise_only.wav",
        res_noise.noise_audio,
        res_noise.sample_rate,
        category="noise_separation",
        description="Isolated auxiliary stick-click transient noise ONLY (no modal component)",
        meta_extra={"noise_mix": 0.05},
    )
    record_wav(
        "experimental/compare_bow_medium_with_stick_noise.wav",
        res_noise.audio,
        res_noise.sample_rate,
        category="noise_separation",
        description="Model B Bow medium + separated stick-click transient noise (noise_mix=0.05)",
        meta_extra={"noise_mix": 0.05},
    )

    # -----------------------------------------------------------------------
    # 2. Mode count comparisons (32, 128, 512, 2048 modes) + benchmark
    # -----------------------------------------------------------------------
    print("[CY1] 3/6 Benchmarking & rendering mode count comparison (32, 128, 512, 2048)...")
    mode_counts = [32, 128, 512, 2048]
    benchmarks: list[dict[str, Any]] = []
    mode_audios: list[tuple[str, np.ndarray]] = []
    bench_duration_s = 4.0

    # Solve physical plate eigenvalues once? Each CymbalSynthesizer runs fresh to measure true startup too.
    for m_req in mode_counts:
        cfg_m = copy.deepcopy(plate_cfg)
        cfg_m.synthesis.mode_count = m_req
        syn_m = CymbalSynthesizer(cfg_m)
        res_m = syn_m.render_single_strike(
            zone="bow", velocity=0.68, duration_s=bench_duration_s, measure_memory=True
        )
        mem_est = syn_m.estimate_runtime_state_bytes()
        actual_m = syn_m.modes.num_modes
        fname = f"modes_{m_req:04d}_bow_medium.wav"
        record_wav(
            fname,
            res_m.audio,
            res_m.sample_rate,
            category="mode_count_comparison",
            description=(
                f"Model B Bow strike with requested={m_req}, actual={actual_m} modes "
                f"(strategy={cfg_m.synthesis.mode_selection}), fixed gain"
            ),
            meta_extra={
                "requested_mode_count": m_req,
                "actual_mode_count": actual_m,
                "mode_gen_time_s": syn_m.mode_gen_time_s,
                "render_time_s": res_m.render_time_s,
            },
            also_save_normalized=True,
        )
        mode_audios.append((f"{actual_m} modes", res_m.audio))
        benchmarks.append(
            {
                "requested_mode_count": m_req,
                "actual_mode_count": actual_m,
                "total_physical_modes_available": syn_m.modes.metadata.get(
                    "total_physical_modes_below_fmax"
                ),
                "duration_s": bench_duration_s,
                "mode_gen_time_s": syn_m.mode_gen_time_s,
                "render_time_s": res_m.render_time_s,
                "realtime_factor": res_m.render_time_s / bench_duration_s,
                "traced_peak_memory_bytes": res_m.peak_memory_bytes,
                **mem_est,
            }
        )

    # -----------------------------------------------------------------------
    # 3. Musical performance patterns (continuous stateful resonator!)
    # -----------------------------------------------------------------------
    print("[CY1] 4/6 Rendering musical jazz ride patterns (stateful continuous synthesis)...")
    pattern_specs = [
        ("pattern_steady_ride.wav", build_steady_ride_pattern(), "Steady quarter-note ride on Bow (132 BPM)"),
        ("pattern_jazz_swing_ride.wav", build_jazz_swing_pattern(), "Jazz swing ride pattern (spang-a-lang, 138 BPM)"),
        ("pattern_accented_ride.wav", build_accented_ride_pattern(), "Accented swing ride with Bell & Edge accents (136 BPM)"),
        ("pattern_soft_hard_mixed.wav", build_soft_hard_mixed_pattern(), "Mixed soft ghost taps and strong hits (128 BPM)"),
        ("pattern_lingering_restrikes.wav", build_lingering_restrike_pattern(), "Continuous re-strikes into lingering wash (stateful resonator)"),
    ]
    pattern_audios: dict[str, np.ndarray] = {}
    for fname, (events, dur), desc in pattern_specs:
        res_p = synth_plate.render_events(events=events, duration_s=dur, reset_before=True)
        pattern_audios[fname] = res_p.audio
        record_wav(
            fname,
            res_p.audio,
            res_p.sample_rate,
            category="performance_pattern",
            description=desc,
            meta_extra={
                "model_type": "kirchhoff_plate",
                "mode_count": synth_plate.modes.num_modes,
                "num_strikes": len(events),
                "render_time_s": res_p.render_time_s,
            },
        )

    # Also render jazz swing ride with Model A (Empirical) for direct musical comparison
    swing_events, swing_dur = build_jazz_swing_pattern()
    res_swing_emp = synth_emp.render_events(swing_events, duration_s=swing_dur, reset_before=True)
    record_wav(
        "compare_model_a_empirical_jazz_swing.wav",
        res_swing_emp.audio,
        res_swing_emp.sample_rate,
        category="model_a_comparison",
        description="Model A (Empirical Inharmonic) jazz swing ride pattern (138 BPM)",
        meta_extra={
            "model_type": "empirical_inharmonic",
            "mode_count": synth_emp.modes.num_modes,
            "num_strikes": len(swing_events),
            "render_time_s": res_swing_emp.render_time_s,
        },
    )

    # -----------------------------------------------------------------------
    # 4. Experimental empirical nonlinear approximation (Section 8, strictly isolated)
    # -----------------------------------------------------------------------
    print("[CY1] 5/6 Running isolated empirical nonlinear prototype experiment...")
    nl_events = [StrikeEvent.at_zone("bow", time_s=0.02, velocity=0.95)]
    nl_audio, nl_time = render_empirical_nonlinear_experiment(
        plate_cfg,
        nl_events,
        duration_s=5.0,
        nl_params=EmpiricalNonlinearParams(),
        modes=synth_plate.modes,
    )
    record_wav(
        "experimental/exp_empirical_nonlinear_bow_hard.wav",
        nl_audio,
        plate_cfg.synthesis.sample_rate,
        category="experimental_nonlinear_proto",
        description=(
            "ISOLATED EXPERIMENT: Empirical (non-PDE) amplitude pitch hardening + "
            "low-to-high wash transfer on Bow hard strike (v=0.95)"
        ),
        meta_extra={"render_time_s": nl_time, "is_empirical_approximation": True},
    )

    # -----------------------------------------------------------------------
    # 5. Analysis & Visualization Plots (Section 7)
    # -----------------------------------------------------------------------
    print("[CY1] 6/6 Generating analysis and visualization plots...")
    sr = plate_cfg.synthesis.sample_rate

    def track_plot(path: Path) -> Path:
        plot_records.append(str(path.relative_to(ROOT)))
        return path

    # Overview plots (waveform, attack zoom, FFT, full spectrogram, 0-4 kHz spectrogram, RMS + Centroid)
    plot_audio_overview(
        single_audios["single_bow_medium.wav"],
        sr,
        "Model B (Kirchhoff Plate, 512 modes) — Bow Medium Strike (v=0.62)",
        track_plot(plot_dir / "overview_bow_medium_plate.png"),
    )
    plot_audio_overview(
        single_audios["single_bell_medium.wav"],
        sr,
        "Model B (Kirchhoff Plate, 512 modes) — Bell Medium Strike (v=0.62)",
        track_plot(plot_dir / "overview_bell_medium_plate.png"),
    )
    plot_audio_overview(
        single_audios["single_edge_medium.wav"],
        sr,
        "Model B (Kirchhoff Plate, 512 modes) — Edge Medium Strike (v=0.62)",
        track_plot(plot_dir / "overview_edge_medium_plate.png"),
    )
    plot_audio_overview(
        emp_audios["bow"],
        sr,
        "Model A (Empirical Inharmonic, 512 modes) — Bow Medium Strike (v=0.62)",
        track_plot(plot_dir / "overview_bow_medium_empirical.png"),
    )
    plot_audio_overview(
        pattern_audios["pattern_jazz_swing_ride.wav"],
        sr,
        "Model B (Kirchhoff Plate, 512 modes) — Jazz Swing Ride Pattern (138 BPM)",
        track_plot(plot_dir / "overview_pattern_jazz_swing.png"),
    )
    plot_audio_overview(
        pattern_audios["pattern_lingering_restrikes.wav"],
        sr,
        "Model B (Kirchhoff Plate, 512 modes) — Continuous Re-Strikes into Lingering Wash",
        track_plot(plot_dir / "overview_pattern_lingering_restrikes.png"),
    )

    # Frequency-band decay curves (on long 10 s decay!)
    band_decay_summary = plot_band_decay_comparison(
        single_audios["single_bow_long_decay.wav"],
        sr,
        "Model B (Kirchhoff Plate, 512 modes) — Frequency-Band Decay (10 s Natural Decay)",
        track_plot(plot_dir / "band_decay_bow_long.png"),
    )

    # Mode distributions (frequency density, T60, radiation weights, Bell/Bow/Edge spatial excitation)
    plot_mode_distributions(
        synth_emp.modes,
        synth_plate.modes,
        track_plot(plot_dir / "modal_distributions_a_vs_b.png"),
    )

    # Multi-spectrum comparisons
    plot_multi_spectrum_comparison(
        [
            ("Bell (r=0.18)", single_audios["single_bell_medium.wav"]),
            ("Bow (r=0.62)", single_audios["single_bow_medium.wav"]),
            ("Edge (r=0.96)", single_audios["single_edge_medium.wav"]),
        ],
        sr,
        "Model B Strike Position Spectrum Comparison (Bell vs Bow vs Edge, v=0.62)",
        track_plot(plot_dir / "spectrum_comparison_zones.png"),
    )
    plot_multi_spectrum_comparison(
        [
            ("Soft (v=0.28)", single_audios["single_bow_soft.wav"]),
            ("Medium (v=0.62)", single_audios["single_bow_medium.wav"]),
            ("Hard (v=0.95)", single_audios["single_bow_hard.wav"]),
        ],
        sr,
        "Model B Strike Velocity Spectrum Comparison (Soft vs Medium vs Hard, fixed gain)",
        track_plot(plot_dir / "spectrum_comparison_velocities.png"),
    )
    plot_multi_spectrum_comparison(
        mode_audios,
        sr,
        "Model B Mode Count Spectrum Comparison (32 vs 128 vs 512 vs 2048 Modes)",
        track_plot(plot_dir / "spectrum_comparison_mode_counts.png"),
    )
    plot_multi_spectrum_comparison(
        [
            ("Linear Baseline (Bow Hard v=0.95)", single_audios["single_bow_hard.wav"]),
            ("Empirical Nonlinear Proto (Bow Hard v=0.95)", nl_audio),
        ],
        sr,
        "Linear Baseline vs Experimental Empirical Nonlinear Prototype (Bow Hard v=0.95)",
        track_plot(plot_dir / "spectrum_comparison_linear_vs_nl_proto.png"),
    )

    # Performance & memory benchmark plot
    plot_mode_count_benchmark(
        benchmarks,
        track_plot(plot_dir / "benchmark_mode_count_scaling.png"),
    )

    # -----------------------------------------------------------------------
    # 6. Write reproducible metadata report JSON
    # -----------------------------------------------------------------------
    report = {
        "version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "command": "python3 experiments/run_cy1.py",
        "presets": {
            "model_b_plate": plate_cfg.to_dict(),
            "model_a_empirical": emp_cfg.to_dict(),
        },
        "modal_bank_metadata": {
            "model_b_plate": synth_plate.modes.metadata,
            "model_a_empirical": synth_emp.modes.metadata,
        },
        "benchmarks": benchmarks,
        "band_decay_long_bow": band_decay_summary,
        "wav_files": wav_records,
        "plot_files": plot_records,
    }
    report_path = meta_dir / "cy1_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Final safety summary check
    any_clipped = any(r["metrics"]["clipped"] for r in wav_records)
    any_nonfinite = any(not r["metrics"]["all_finite"] for r in wav_records)
    print(f"\n[CY1] Done! Generated {len(wav_records)} WAVs and {len(plot_records)} plots.")
    print(f"[CY1] Report written to: {report_path}")
    print(f"[CY1] Safety check: any_clipped={any_clipped}, any_nonfinite={any_nonfinite}")
    for b in benchmarks:
        print(
            f"  M={b['actual_mode_count']:4d} (req {b['requested_mode_count']:4d}): "
            f"mode_gen={b['mode_gen_time_s']:.3f}s, render(4s)={b['render_time_s']:.3f}s "
            f"(RTF={b['realtime_factor']:.4f}), py_mem={b['total_python_bytes']/1e6:.2f}MB, "
            f"est_rust_f32={b['rust_wasm_core_f32_bytes']/1024:.1f}KB"
        )


if __name__ == "__main__":
    main()
