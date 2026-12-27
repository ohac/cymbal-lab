#!/usr/bin/env python3
"""Render & analyze metallic bell & percussion WAVs (Boxing Bell, Cowbell, Agogô, Triangle, Singing Bowl)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cymbal_lab.metallic_bells import metallic_bell_presets, render_metallic_bell
from cymbal_lab.runtime import enforce_single_thread_blas
from cymbal_lab.synth import save_wav

ROOT = Path(__file__).resolve().parent.parent
OUT_WAV = ROOT / "outputs/wav/metallic_bells"
OUT_META = ROOT / "outputs/metadata"
SR = 48_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def analyze(x: np.ndarray, sr: int) -> dict:
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x) + 1e-18))
    seg = x[: min(len(x), int(1.0 * sr))]
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fr = np.fft.rfftfreq(len(seg), 1.0 / sr)
    cent = float(np.sum(fr * sp) / (np.sum(sp) + 1e-18))
    return {
        "duration_s": round(len(x) / sr, 2),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 2),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
        "centroid_hz": round(cent, 0),
    }


def main() -> None:
    enforce_single_thread_blas()
    OUT_WAV.mkdir(parents=True, exist_ok=True)
    OUT_META.mkdir(parents=True, exist_ok=True)

    p = metallic_bell_presets()
    cases = [
        ("BX01_boxing_bell_single.wav", p["boxing_bell"], [(0.05, 0.92)], 5.0),
        ("BX02_boxing_bell_round_start.wav", p["boxing_bell"], [(0.05, 0.92), (0.34, 0.88), (0.62, 0.95)], 6.5),
        ("CW01_cowbell_pattern.wav", p["cowbell"], [(0.05, 0.90), (0.42, 0.65), (0.78, 0.88), (1.15, 0.72), (1.52, 0.92)], 2.8),
        ("TR01_triangle_single_and_hits.wav", p["triangle"], [(0.05, 0.85), (2.20, 0.65), (2.55, 0.80)], 7.0),
        ("SB01_singing_bowl_struck.wav", p["singing_bowl"], [(0.10, 0.88)], 18.0),
    ]

    summary = {"sample_rate": SR, "cases": {}}
    print("=== Rendering Metallic Bells & Percussion WAVs ===")
    for fname, spec, events, dur in cases:
        audio, _ = render_metallic_bell(spec, events, dur, sample_rate=SR)
        out_path = OUT_WAV / fname
        save_wav(out_path, audio, SR)
        st = analyze(audio, SR)
        st["mode_count"] = len(spec.partials) * 2
        st["sha256"] = sha256_file(out_path)
        summary["cases"][fname] = st
        print(f"  {fname:<34} modes={st['mode_count']:>2}  cent={st['centroid_hz']:>5.0f}Hz  peak={st['peak_dbfs']:>6.2f}dBFS")

    # Agogô alternating low/high double-bell pattern
    dur_ag = 4.2
    mix_ag = np.zeros(int(round(dur_ag * SR)), dtype=np.float64)
    a_lo, _ = render_metallic_bell(p["agogo_low"], [(0.05, 0.88), (0.85, 0.84), (1.65, 0.90), (2.45, 0.86)], dur_ag, sample_rate=SR)
    a_hi, _ = render_metallic_bell(p["agogo_high"], [(0.45, 0.85), (1.05, 0.78), (1.25, 0.86), (2.05, 0.88), (2.85, 0.90)], dur_ag, sample_rate=SR)
    mix_ag = 0.65 * a_lo + 0.65 * a_hi
    pk = float(np.max(np.abs(mix_ag)))
    if pk > 0.94:
        mix_ag *= 0.94 / pk
    ag_path = OUT_WAV / "AG01_agogo_pattern.wav"
    save_wav(ag_path, mix_ag, SR)
    st_ag = analyze(mix_ag, SR)
    st_ag["sha256"] = sha256_file(ag_path)
    summary["cases"]["AG01_agogo_pattern.wav"] = st_ag
    print(f"  {'AG01_agogo_pattern.wav':<34} dur={st_ag['duration_s']}s  cent={st_ag['centroid_hz']:>5.0f}Hz  peak={st_ag['peak_dbfs']:>6.2f}dBFS")

    meta_path = OUT_META / "metallic_bells_results.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
