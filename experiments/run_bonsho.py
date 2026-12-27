#!/usr/bin/env python3
"""Render & analyze Japanese Temple Bell (Bonshō / 除夜の鐘) research WAVs."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from cymbal_lab.bonsho import (
    BonshoSpec,
    BonshoStrike,
    bonsho_presets,
    build_bonsho_modes,
    render_bonsho,
)
from cymbal_lab.runtime import enforce_single_thread_blas
from cymbal_lab.synth import save_wav

ROOT = Path(__file__).resolve().parent.parent
OUT_WAV = ROOT / "outputs/wav/bonsho"
OUT_META = ROOT / "outputs/metadata"
SR = 48_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def analyze_bonsho(x: np.ndarray, sr: int, f0_est: float) -> dict:
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    # Measure low-band envelope beating around the fundamental
    win = int(round(0.05 * sr))
    n_frames = len(x) // win
    env = np.array([math.sqrt(float(np.mean(x[i * win : (i + 1) * win] ** 2))) for i in range(n_frames)])
    env_tail = env[int(0.5 / 0.05) : min(n_frames, int(12.0 / 0.05))]
    if len(env_tail) > 10:
        # Remove exponential decay trend in log-amplitude before measuring beat depth
        t_env = np.arange(len(env_tail), dtype=np.float64) * 0.05
        valid = env_tail > 1e-6
        if np.sum(valid) > 8:
            coeffs = np.polyfit(t_env[valid], np.log(env_tail[valid]), 1)
            t60_est = -math.log(1000.0) / coeffs[0] if coeffs[0] < -1e-6 else 999.0
            detrend = np.exp(np.log(np.maximum(env_tail, 1e-9)) - (coeffs[0] * t_env + coeffs[1]))
            beat_depth_db = 20.0 * math.log10(max(float(np.percentile(detrend, 95)), 1e-6) / max(float(np.percentile(detrend, 5)), 1e-6))
        else:
            t60_est, beat_depth_db = 0.0, 0.0
    else:
        t60_est, beat_depth_db = 0.0, 0.0

    # Dominant spectral peak in 30..300 Hz
    seg = x[: min(len(x), 8 * sr)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    mask = (freqs >= 30.0) & (freqs <= 300.0)
    dom_hz = float(freqs[mask][int(np.argmax(spec[mask]))])

    return {
        "duration_s": round(len(x) / sr, 3),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 2),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
        "f0_model_hz": round(f0_est, 2),
        "dominant_low_peak_hz": round(dom_hz, 2),
        "est_overall_t60_s": round(t60_est, 2),
        "tail_beat_depth_db": round(beat_depth_db, 2),
    }


def main() -> None:
    enforce_single_thread_blas()
    OUT_WAV.mkdir(parents=True, exist_ok=True)
    OUT_META.mkdir(parents=True, exist_ok=True)

    presets = bonsho_presets()
    large = presets["large_temple"]
    deep = presets["deep_giant"]
    med = presets["medium_clear"]
    chomeiji = presets["chomeiji_calibrated"]
    joya_cal = presets["joya_large_calibrated"]
    syouhouji = presets["syouhouji_calibrated"]
    joya_syo = presets["joya_syouhouji_deep"]

    cases = [
        ("B01_joya_large_dry.wav", large, [BonshoStrike(0.15, 0.88)], 22.0),
        ("B02_joya_large_belfry.wav", replace(large, belfry_mix=0.30), [BonshoStrike(0.15, 0.88)], 24.0),
        ("B03_joya_deep_giant_belfry.wav", deep, [BonshoStrike(0.15, 0.90)], 26.0),
        ("B04_joya_medium_clear_belfry.wav", med, [BonshoStrike(0.15, 0.84)], 18.0),
        ("B05_joya_large_no_unari.wav", replace(large, unari_enabled=False, belfry_mix=0.0), [BonshoStrike(0.15, 0.88)], 18.0),
        ("B06_joya_large_no_shumoku.wav", replace(large, enable_shumoku_transient=False, belfry_mix=0.0), [BonshoStrike(0.15, 0.88)], 18.0),
        (
            "B07_joya_3hits_sequence.wav",
            replace(large, belfry_mix=0.30),
            [
                BonshoStrike(0.20, 0.82, angle_rad=0.42),
                BonshoStrike(8.20, 0.88, angle_rad=0.45),
                BonshoStrike(16.20, 0.94, angle_rad=0.40),
            ],
            34.0,
        ),
        ("B08_chomeiji_calibrated_dry.wav", chomeiji, [BonshoStrike(0.15, 0.86)], 26.0),
        ("B09_chomeiji_calibrated_belfry.wav", replace(chomeiji, belfry_mix=0.22), [BonshoStrike(0.15, 0.86)], 28.0),
        ("B10_joya_large_calibrated_belfry.wav", joya_cal, [BonshoStrike(0.15, 0.88)], 28.0),
        (
            "B11_joya_large_calibrated_3hits.wav",
            joya_cal,
            [
                BonshoStrike(0.20, 0.82, angle_rad=0.42),
                BonshoStrike(8.20, 0.88, angle_rad=0.45),
                BonshoStrike(16.20, 0.94, angle_rad=0.40),
            ],
            36.0,
        ),
        ("B12_syouhouji_calibrated_dry.wav", syouhouji, [BonshoStrike(0.15, 0.88)], 32.0),
        ("B13_syouhouji_calibrated_belfry.wav", replace(syouhouji, belfry_mix=0.20), [BonshoStrike(0.15, 0.88)], 34.0),
        ("B14_joya_syouhouji_deep_belfry.wav", joya_syo, [BonshoStrike(0.15, 0.90)], 32.0),
    ]

    summary = {"sample_rate": SR, "cases": {}}
    print("=== Rendering Bonshō (除夜の鐘) Research WAVs ===")
    for fname, spec, strikes, dur in cases:
        audio, _parts, bank = render_bonsho(spec, strikes, dur, sample_rate=SR)
        out_path = OUT_WAV / fname
        save_wav(out_path, audio, SR)
        stats = analyze_bonsho(audio, SR, bank.fundamental_hz)
        stats["mode_count"] = int(bank.freqs_hz.shape[0])
        stats["sha256"] = sha256_file(out_path)
        stats["belfry_mix"] = spec.belfry_mix
        stats["unari_enabled"] = spec.unari_enabled
        stats["enable_shumoku_transient"] = spec.enable_shumoku_transient
        summary["cases"][fname] = stats
        print(
            f"  {fname:<34} modes={stats['mode_count']:>3}  f0={stats['f0_model_hz']:>5.1f}Hz  "
            f"dom={stats['dominant_low_peak_hz']:>5.1f}Hz  beat={stats['tail_beat_depth_db']:>4.1f}dB  "
            f"T60≈{stats['est_overall_t60_s']:>5.1f}s  peak={stats['peak_dbfs']:>6.2f}dBFS"
        )

    meta_path = OUT_META / "bonsho_results.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
