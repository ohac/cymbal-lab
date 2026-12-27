#!/usr/bin/env python3
"""Render & analyze Steelpan (スティールパン) physical modal synthesis WAVs."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cymbal_lab.runtime import enforce_single_thread_blas
from cymbal_lab.steelpan import (
    render_steelpan_note,
    render_steelpan_sequence,
    steelpan_presets,
)
from cymbal_lab.synth import save_wav

ROOT = Path(__file__).resolve().parent.parent
OUT_WAV = ROOT / "outputs/wav/steelpan"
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
    return {
        "duration_s": round(len(x) / sr, 2),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 2),
        "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2),
    }


def main() -> None:
    enforce_single_thread_blas()
    OUT_WAV.mkdir(parents=True, exist_ok=True)
    OUT_META.mkdir(parents=True, exist_ok=True)

    p = steelpan_presets()
    tenor = p["tenor_lead"]
    rich = p["tenor_rich_complex"]
    wild = p["tenor_wild_drum"]
    ultra = p["tenor_ultra_complex"]
    max_oil = p["tenor_full_oil_drum"]
    second = p["double_second"]

    # ST01: C major ascending arpeggio / scale
    scale = [
        (0.08, 60, 0.80), (0.46, 62, 0.82), (0.84, 64, 0.84), (1.22, 65, 0.80),
        (1.60, 67, 0.86), (1.98, 69, 0.84), (2.36, 71, 0.85), (2.74, 72, 0.92),
    ]
    # ST02: Sunny calypso-like melody phrase
    calypso = [
        (0.08, 67, 0.88), (0.33, 64, 0.78), (0.58, 60, 0.82), (0.95, 64, 0.84),
        (1.20, 67, 0.90), (1.58, 69, 0.86), (1.83, 67, 0.80), (2.08, 64, 0.82),
        (2.45, 62, 0.86), (2.83, 65, 0.82), (3.08, 69, 0.88), (3.45, 72, 0.94),
        (3.83, 71, 0.84), (4.08, 67, 0.80), (4.45, 60, 0.84), (4.46, 64, 0.78), (4.47, 67, 0.82), (4.48, 72, 0.90),
    ]
    # ST03: Warm Double Second chord arpeggio (lower register)
    dsec = [
        (0.08, 53, 0.82), (0.45, 57, 0.80), (0.82, 60, 0.84), (1.20, 64, 0.82),
        (1.85, 55, 0.84), (2.22, 59, 0.80), (2.59, 62, 0.86), (2.97, 65, 0.84),
        (3.62, 48, 0.88), (3.64, 55, 0.78), (3.66, 60, 0.80), (3.68, 64, 0.84),
    ]
    # ST04: Single C5 (MIDI 72) soft / medium / hard velocity bloom
    dynamics = [
        (0.08, 72, 0.35),
        (1.90, 72, 0.68),
        (3.70, 72, 0.98),
    ]

    cases = [
        ("ST01_steelpan_tenor_scale.wav", tenor, scale, 6.0),
        ("ST02_steelpan_calypso_phrase.wav", tenor, calypso, 7.5),
        ("ST03_steelpan_double_second_warm.wav", second, dsec, 6.8),
        ("ST04_steelpan_single_c5_soft_hard.wav", tenor, dynamics, 6.2),
        ("ST05_steelpan_complex_mid_calypso.wav", rich, calypso, 7.5),
        ("ST06_steelpan_complex_high_calypso.wav", wild, calypso, 7.5),
        ("ST07_steelpan_ultra_complex_calypso.wav", ultra, calypso, 7.5),
        ("ST08_steelpan_max_oildrum_calypso.wav", max_oil, calypso, 7.5),
    ]

    summary = {"sample_rate": SR, "cases": {}}
    print("=== Rendering Steelpan (スティールパン) Research WAVs ===")
    for fname, spec, notes, dur in cases:
        audio = render_steelpan_sequence(spec, notes, dur, sample_rate=SR)
        out_path = OUT_WAV / fname
        save_wav(out_path, audio, SR)
        st = analyze(audio, SR)
        st["sha256"] = sha256_file(out_path)
        summary["cases"][fname] = st
        print(f"  {fname:<38} dur={st['duration_s']}s  peak={st['peak_dbfs']:>6.2f}dBFS  rms={st['rms_dbfs']:>6.2f}dBFS")

    meta_path = OUT_META / "steelpan_results.json"
    meta_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()
