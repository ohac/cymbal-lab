#!/usr/bin/env python3
"""Analyze any real cymbal recording WAV (or archive member) and optionally compare to a synth WAV.

Extended in CY4 with 1/3-octave T20/T30/T60, attack time, Spectral Flux, narrowband peak/beating
analysis, and ESPRIT damped-sinusoid tail estimation.

Usage:
    python3 experiments/analyze_wav.py path/to/recording.wav [--synth outputs/wav/cy3/A06_cy3_nl_bow_hard.wav] [--out outputs/plots/reference]
    python3 experiments/analyze_wav.py path/to/DRSKit2_0_1.zip --member DRSKit2_0_1/Ride_tip/samples/15-Ride_tip.wav --channel 7
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cymbal_lab.analysis import (
    plot_audio_overview,
    plot_band_decay_comparison,
    plot_multi_spectrum_comparison,
)
from cymbal_lab.reference_analysis import (
    analyze_cymbal_recording_detailed,
    load_reference_audio,
    plot_reference_comparison_panel,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a real cymbal recording WAV (or archive entry) and optionally compare to a synthesized WAV."
    )
    parser.add_argument("wav", type=Path, help="Path to WAV, ZIP, or .h2drumkit archive")
    parser.add_argument("--member", type=str, default=None, help="Archive member path if reading ZIP/h2drumkit")
    parser.add_argument("--channel", type=int, default=None, help="0-based channel index for multi-channel WAV")
    parser.add_argument("--target-sr", type=int, default=None, help="Optional resample target Hz (e.g. 48000)")
    parser.add_argument("--no-esprit", action="store_true", help="Skip ESPRIT tail mode estimation")
    parser.add_argument(
        "--synth",
        type=Path,
        default=None,
        help="Optional path to synthesized WAV for spectral and 1/3-octave T60 comparison",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "plots" / "reference",
        help="Output directory for generated plots and JSON analysis",
    )
    args = parser.parse_args()

    loaded = load_reference_audio(
        args.wav,
        member=args.member,
        channel_index=args.channel,
        target_sr=args.target_sr,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.member).stem if args.member else args.wav.stem
    if args.channel is not None:
        stem = f"{stem}_ch{args.channel + 1}"

    plot_audio_overview(
        loaded.audio,
        loaded.sample_rate,
        title=f"Reference Analysis: {loaded.source_desc} ({loaded.channel_used})",
        out_path=args.out / f"{stem}_overview.png",
    )
    plot_band_decay_comparison(
        loaded.audio,
        loaded.sample_rate,
        title=f"Band Decay: {loaded.source_desc} ({loaded.channel_used})",
        out_path=args.out / f"{stem}_band_decay.png",
    )
    detailed = analyze_cymbal_recording_detailed(
        loaded.audio,
        loaded.sample_rate,
        label=loaded.source_desc,
        run_esprit=not args.no_esprit,
    )
    report: dict = {
        "provenance": {
            "source": loaded.source_desc,
            "sha256": loaded.sha256,
            "orig_sample_rate": loaded.orig_sample_rate,
            "analysis_sample_rate": loaded.sample_rate,
            "orig_channels": loaded.orig_channels,
            "orig_dtype": loaded.orig_dtype,
            "channel_used": loaded.channel_used,
        },
        "analysis": detailed,
    }

    if args.synth is not None:
        syn = load_reference_audio(args.synth, target_sr=loaded.sample_rate)
        syn_detailed = analyze_cymbal_recording_detailed(
            syn.audio, syn.sample_rate, label=args.synth.name, run_esprit=not args.no_esprit
        )
        plot_multi_spectrum_comparison(
            [(f"Reference: {stem}", loaded.audio), (f"Synth: {args.synth.name}", syn.audio)],
            loaded.sample_rate,
            title=f"Reference vs Synth 1/12-Octave Spectrum: {stem} vs {args.synth.stem}",
            out_path=args.out / f"{stem}_vs_{args.synth.stem}_spectrum.png",
        )
        plot_reference_comparison_panel(
            [(f"Ref: {stem}", detailed), (f"Synth: {args.synth.stem}", syn_detailed)],
            title=f"1/3-Octave Energy & T60 Comparison: {stem} vs {args.synth.stem}",
            out_path=args.out / f"{stem}_vs_{args.synth.stem}_third_oct.png",
        )
        report["compared_synth"] = {"file": str(args.synth), "analysis": syn_detailed}

    out_json = args.out / f"{stem}_analysis.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["provenance"], indent=2, ensure_ascii=False))
    print(f"Saved full analysis to {out_json}")


if __name__ == "__main__":
    main()
