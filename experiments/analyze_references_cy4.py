#!/usr/bin/env python3
"""CY4 Stage 1: Analyze real acoustic ride cymbal reference recordings (analysis-only)
and compare quantitatively against CY2/CY3 synthesized baselines.

Reads directly from the user's local archive directory without copying or redistributing
any reference audio into cymbal-lab.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cymbal_lab.analysis import plot_audio_overview
from cymbal_lab.cache import atomic_write_json
from cymbal_lab.reference_analysis import (
    analyze_cymbal_recording_detailed,
    load_reference_audio,
    plot_reference_comparison_panel,
)
from cymbal_lab.runtime import inspect_blas_runtime

SOUNDS_DIR = Path("/home/ohashi/link.restic/afzwk-suoha/dtm_2012-2017/sounds")
OUT_META = ROOT / "outputs" / "metadata" / "cy4_reference_analysis.json"
OUT_PLOTS = ROOT / "outputs" / "plots" / "cy4"


REFERENCE_CATALOG: list[dict[str, Any]] = [
    # 1. DrumGizmo DRSKit 2.0.1 — Paiste Formula 602 (Same-session multi-mic, CC BY-NC 3.0)
    #    Ch 7 (0-idx 6) = Overhead Right (Rode NT5), Ch 8 (0-idx 7) = Ride Close Mic (Beyerdynamic MCE 86 II)
    {
        "id": "drskit_ohr_bow_soft",
        "kit": "DRSKit 2.0.1 (OHR Rode NT5)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_tip/samples/3-Ride_tip.wav",
        "channel": 6,
        "zone": "bow",
        "velocity_tier": "soft",
        "same_gain_group": "drskit_ohr",
    },
    {
        "id": "drskit_ohr_bow_med",
        "kit": "DRSKit 2.0.1 (OHR Rode NT5)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_tip/samples/8-Ride_tip.wav",
        "channel": 6,
        "zone": "bow",
        "velocity_tier": "medium",
        "same_gain_group": "drskit_ohr",
    },
    {
        "id": "drskit_ohr_bow_hard",
        "kit": "DRSKit 2.0.1 (OHR Rode NT5)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_tip/samples/15-Ride_tip.wav",
        "channel": 6,
        "zone": "bow",
        "velocity_tier": "hard",
        "same_gain_group": "drskit_ohr",
    },
    {
        "id": "drskit_ohr_bell_tip_med",
        "kit": "DRSKit 2.0.1 (OHR Rode NT5)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_tip_bell/samples/6-Ride_tip_bell.wav",
        "channel": 6,
        "zone": "bell",
        "velocity_tier": "medium",
        "same_gain_group": "drskit_ohr",
    },
    {
        "id": "drskit_ohr_bell_shank_med",
        "kit": "DRSKit 2.0.1 (OHR Rode NT5)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_shank_bell/samples/6-Ride_shank_bell.wav",
        "channel": 6,
        "zone": "bell_shank",
        "velocity_tier": "medium",
        "same_gain_group": "drskit_ohr",
    },
    {
        "id": "drskit_ohr_edge_med",
        "kit": "DRSKit 2.0.1 (OHR Rode NT5)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_shank/samples/6-Ride_shank.wav",
        "channel": 6,
        "zone": "edge",
        "velocity_tier": "medium",
        "same_gain_group": "drskit_ohr",
    },
    # DRSKit Close Mic (Ch 8, 0-idx 7) for dry comparison
    {
        "id": "drskit_close_bow_med",
        "kit": "DRSKit 2.0.1 (Close MCE 86 II)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_tip/samples/8-Ride_tip.wav",
        "channel": 7,
        "zone": "bow",
        "velocity_tier": "medium",
        "same_gain_group": "drskit_close",
    },
    {
        "id": "drskit_close_bow_hard",
        "kit": "DRSKit 2.0.1 (Close MCE 86 II)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_tip/samples/15-Ride_tip.wav",
        "channel": 7,
        "zone": "bow",
        "velocity_tier": "hard",
        "same_gain_group": "drskit_close",
    },
    {
        "id": "drskit_close_bell_tip_med",
        "kit": "DRSKit 2.0.1 (Close MCE 86 II)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_tip_bell/samples/6-Ride_tip_bell.wav",
        "channel": 7,
        "zone": "bell",
        "velocity_tier": "medium",
        "same_gain_group": "drskit_close",
    },
    {
        "id": "drskit_close_edge_med",
        "kit": "DRSKit 2.0.1 (Close MCE 86 II)",
        "archive": "DRSKit2_0_1.zip",
        "member": "DRSKit2_0_1/Ride_shank/samples/6-Ride_shank.wav",
        "channel": 7,
        "zone": "edge",
        "velocity_tier": "medium",
        "same_gain_group": "drskit_close",
    },
    # 2. AVL-BlackPearl-5-1.0 — Sabian AAX 20" Ride (GPL, Glen MacArthur)
    {
        "id": "avl_aax20_bow_soft",
        "kit": "AVL BlackPearl (Sabian AAX 20\")",
        "archive": "AVL-BlackPearl-5-1.0.h2drumkit",
        "member": "AVL-BlackPearl-5-1.0/51-SabianAAX20Ride-1.wav",
        "channel": None,
        "zone": "bow",
        "velocity_tier": "soft",
        "same_gain_group": "avl_aax20",
    },
    {
        "id": "avl_aax20_bow_med",
        "kit": "AVL BlackPearl (Sabian AAX 20\")",
        "archive": "AVL-BlackPearl-5-1.0.h2drumkit",
        "member": "AVL-BlackPearl-5-1.0/51-SabianAAX20Ride-3.wav",
        "channel": None,
        "zone": "bow",
        "velocity_tier": "medium",
        "same_gain_group": "avl_aax20",
    },
    {
        "id": "avl_aax20_bow_hard",
        "kit": "AVL BlackPearl (Sabian AAX 20\")",
        "archive": "AVL-BlackPearl-5-1.0.h2drumkit",
        "member": "AVL-BlackPearl-5-1.0/51-SabianAAX20Ride-5.wav",
        "channel": None,
        "zone": "bow",
        "velocity_tier": "hard",
        "same_gain_group": "avl_aax20",
    },
    {
        "id": "avl_aax20_bell_med",
        "kit": "AVL BlackPearl (Sabian AAX 20\")",
        "archive": "AVL-BlackPearl-5-1.0.h2drumkit",
        "member": "AVL-BlackPearl-5-1.0/53-SabianAAX20RideBell-3.wav",
        "channel": None,
        "zone": "bell",
        "velocity_tier": "medium",
        "same_gain_group": "avl_aax20",
    },
    {
        "id": "avl_aax20_edge_med",
        "kit": "AVL BlackPearl (Sabian AAX 20\")",
        "archive": "AVL-BlackPearl-5-1.0.h2drumkit",
        "member": "AVL-BlackPearl-5-1.0/59-SabianAAX20RideShank-3.wav",
        "channel": None,
        "zone": "edge",
        "velocity_tier": "medium",
        "same_gain_group": "avl_aax20",
    },
    # 3. AVL-RedZep-5-1.0 — Zildjian A 24" Ride (GPL, Glen MacArthur)
    {
        "id": "avl_zila24_bow_soft",
        "kit": "AVL RedZep (Zildjian A 24\")",
        "archive": "AVL-RedZep-5-1.0.h2drumkit",
        "member": "AVL-RedZep-5-1.0/51-ZildjianA24Ride-1.wav",
        "channel": None,
        "zone": "bow",
        "velocity_tier": "soft",
        "same_gain_group": "avl_zila24",
    },
    {
        "id": "avl_zila24_bow_med",
        "kit": "AVL RedZep (Zildjian A 24\")",
        "archive": "AVL-RedZep-5-1.0.h2drumkit",
        "member": "AVL-RedZep-5-1.0/51-ZildjianA24Ride-3.wav",
        "channel": None,
        "zone": "bow",
        "velocity_tier": "medium",
        "same_gain_group": "avl_zila24",
    },
    {
        "id": "avl_zila24_bow_hard",
        "kit": "AVL RedZep (Zildjian A 24\")",
        "archive": "AVL-RedZep-5-1.0.h2drumkit",
        "member": "AVL-RedZep-5-1.0/51-ZildjianA24Ride-5.wav",
        "channel": None,
        "zone": "bow",
        "velocity_tier": "hard",
        "same_gain_group": "avl_zila24",
    },
    {
        "id": "avl_zila24_bell_med",
        "kit": "AVL RedZep (Zildjian A 24\")",
        "archive": "AVL-RedZep-5-1.0.h2drumkit",
        "member": "AVL-RedZep-5-1.0/53-ZildjianA24RideBell-3.wav",
        "channel": None,
        "zone": "bell",
        "velocity_tier": "medium",
        "same_gain_group": "avl_zila24",
    },
    {
        "id": "avl_zila24_edge_med",
        "kit": "AVL RedZep (Zildjian A 24\")",
        "archive": "AVL-RedZep-5-1.0.h2drumkit",
        "member": "AVL-RedZep-5-1.0/59-ZildjianA24RideShank-3.wav",
        "channel": None,
        "zone": "edge",
        "velocity_tier": "medium",
        "same_gain_group": "avl_zila24",
    },
]


SYNTH_BASELINES: list[tuple[str, str]] = [
    ("cy3_bow_hard_nl", "outputs/wav/cy3/A06_cy3_nl_bow_hard.wav"),
    ("cy3_bow_hard_combined", "outputs/wav/cy3/B05_combined_cy3_bow_hard.wav"),
    ("cy3_bell_med_combined", "outputs/wav/cy3/B06_combined_cy3_bell_medium.wav"),
    ("cy2_c04_bow_med", "outputs/wav/cy2/C04_var_thick_shell_bow.wav"),
    ("cy2_c04_bell_med", "outputs/wav/cy2/C04_var_thick_shell_bell.wav"),
    ("cy2_c04_edge_med", "outputs/wav/cy2/C04_var_thick_shell_edge.wav"),
]


def main() -> None:
    t0 = time.perf_counter()
    rt = inspect_blas_runtime()
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "runtime": rt,
        "sources_metadata": {
            "DRSKit2_0_1": {
                "url": "http://www.drumgizmo.org",
                "authors": "Lars Muldjord, Bent Bisballe Nyeng (DrumGizmo Team) & Jes Eiler (DRSDrums)",
                "license": "CC BY-NC 3.0 Unported (verified in DRSKit2_0_1/README.TXT)",
                "instrument": "Paiste Formula 602 (thin crash used as Ride, jazz-to-rock kit)",
                "recording_setup": "13-ch simultaneous capture, 44.1 kHz / 32-bit float; Ch 7 = OHR Rode NT5, Ch 8 = Close Mic Beyerdynamic MCE 86 II",
                "redistribution_note": "Analysis-only from local user archive; zero audio copied into cymbal-lab.",
            },
            "AVL-BlackPearl-5-1.0": {
                "url": "https://www.bandshed.net/avldrumkits/",
                "authors": "Glen MacArthur (AVLinux / AVL Drumkits)",
                "license": "GPL (verified in AVL-BlackPearl-5-1.0/drumkit.xml)",
                "instrument": "Sabian AAX 20\" Ride (5 velocity layers Bow/Bell/Shank)",
                "recording_setup": "44.1 kHz / 16-bit / Mono",
                "redistribution_note": "Analysis-only from local user archive; zero audio copied into cymbal-lab.",
            },
            "AVL-RedZep-5-1.0": {
                "url": "https://www.bandshed.net/avldrumkits/",
                "authors": "Glen MacArthur (AVLinux / AVL Drumkits)",
                "license": "GPL (verified in AVL-RedZep-5-1.0/drumkit.xml)",
                "instrument": "Zildjian A 24\" Ride (5 velocity layers Bow/Bell/Shank)",
                "recording_setup": "44.1 kHz / 16-bit / Mono",
                "redistribution_note": "Analysis-only from local user archive; zero audio copied into cymbal-lab.",
            },
        },
        "references": {},
        "synth_baselines": {},
        "same_session_zone_ratios": {},
    }

    loaded_for_plot: dict[str, Any] = {}

    for item in REFERENCE_CATALOG:
        rid = item["id"]
        loaded = load_reference_audio(
            SOUNDS_DIR / item["archive"],
            member=item["member"],
            channel_index=item["channel"],
        )
        print(f"Analyzing {rid} ({loaded.orig_sample_rate}Hz, {loaded.audio.size/loaded.sample_rate:.2f}s)...", flush=True)
        detailed = analyze_cymbal_recording_detailed(loaded.audio, loaded.sample_rate, label=rid, run_esprit=True)
        results["references"][rid] = {
            "kit": item["kit"],
            "zone": item["zone"],
            "velocity_tier": item["velocity_tier"],
            "same_gain_group": item["same_gain_group"],
            "archive": item["archive"],
            "member": item["member"],
            "channel_used": loaded.channel_used,
            "orig_sample_rate": loaded.orig_sample_rate,
            "orig_channels": loaded.orig_channels,
            "orig_dtype": loaded.orig_dtype,
            "sha256": loaded.sha256,
            "analysis": detailed,
        }
        loaded_for_plot[rid] = (loaded, detailed)

    for sid, rel_path in SYNTH_BASELINES:
        p = ROOT / rel_path
        loaded = load_reference_audio(p)
        print(f"Analyzing synth baseline {sid}...", flush=True)
        detailed = analyze_cymbal_recording_detailed(loaded.audio, loaded.sample_rate, label=sid, run_esprit=True)
        results["synth_baselines"][sid] = {"file": rel_path, "analysis": detailed}
        loaded_for_plot[sid] = (loaded, detailed)

    # Compute same-session zone level ratios ONLY within verified same-session groups
    for grp, bow_id, bell_id, edge_id in [
        ("drskit_ohr", "drskit_ohr_bow_med", "drskit_ohr_bell_tip_med", "drskit_ohr_edge_med"),
        ("drskit_close", "drskit_close_bow_med", "drskit_close_bell_tip_med", "drskit_close_edge_med"),
        ("avl_aax20", "avl_aax20_bow_med", "avl_aax20_bell_med", "avl_aax20_edge_med"),
        ("avl_zila24", "avl_zila24_bow_med", "avl_zila24_bell_med", "avl_zila24_edge_med"),
    ]:
        bow_b = results["references"][bow_id]["analysis"]["basic"]
        bell_b = results["references"][bell_id]["analysis"]["basic"]
        edge_b = results["references"][edge_id]["analysis"]["basic"]
        results["same_session_zone_ratios"][grp] = {
            "bell_minus_bow_peak_db": round(bell_b["peak_dbfs"] - bow_b["peak_dbfs"], 2),
            "bell_minus_bow_rms_db": round(bell_b["rms_dbfs"] - bow_b["rms_dbfs"], 2),
            "edge_minus_bow_peak_db": round(edge_b["peak_dbfs"] - bow_b["peak_dbfs"], 2),
            "edge_minus_bow_rms_db": round(edge_b["rms_dbfs"] - bow_b["rms_dbfs"], 2),
            "caveat": "AVL samples may have per-hit trimming/normalization; DRSKit is unnormalized raw multi-mic capture.",
        }

    # Generate comparison plots
    plot_reference_comparison_panel(
        [
            ("DRSKit F602 OHR Bow Med", results["references"]["drskit_ohr_bow_med"]["analysis"]),
            ("DRSKit F602 Close Bow Med", results["references"]["drskit_close_bow_med"]["analysis"]),
            ("AVL Sabian AAX 20\" Bow Med", results["references"]["avl_aax20_bow_med"]["analysis"]),
            ("AVL Zildjian A 24\" Bow Med", results["references"]["avl_zila24_bow_med"]["analysis"]),
            ("CY3 Combined Bow Hard", results["synth_baselines"]["cy3_bow_hard_combined"]["analysis"]),
            ("CY3 NL-Only Bow Hard", results["synth_baselines"]["cy3_bow_hard_nl"]["analysis"]),
        ],
        title="CY4 Real Reference Rides vs CY3 Baseline: Bow 1/3-Octave Spectrum & T60",
        out_path=OUT_PLOTS / "cy4_ref_vs_cy3_bow_third_octave.png",
    )

    plot_reference_comparison_panel(
        [
            ("DRSKit OHR Bell Tip", results["references"]["drskit_ohr_bell_tip_med"]["analysis"]),
            ("AVL AAX 20\" Bell", results["references"]["avl_aax20_bell_med"]["analysis"]),
            ("AVL Zildjian 24\" Bell", results["references"]["avl_zila24_bell_med"]["analysis"]),
            ("CY3 Combined Bell Med", results["synth_baselines"]["cy3_bell_med_combined"]["analysis"]),
            ("CY2 C04 Bell Med", results["synth_baselines"]["cy2_c04_bell_med"]["analysis"]),
        ],
        title="CY4 Real Reference Rides vs CY3 Baseline: Bell 1/3-Octave Spectrum & T60",
        out_path=OUT_PLOTS / "cy4_ref_vs_cy3_bell_third_octave.png",
    )

    # Overview diagnostic plots for 2 key real recordings (DRSKit OHR Bow Hard & AVL AAX 20" Bow Hard)
    for rid, ttl in [
        ("drskit_ohr_bow_hard", "Real Reference: DRSKit Paiste Formula 602 (OHR, Bow Hard)"),
        ("avl_aax20_bow_hard", "Real Reference: AVL Sabian AAX 20\" Ride (Bow Hard)"),
    ]:
        ld, _ = loaded_for_plot[rid]
        plot_audio_overview(ld.audio, ld.sample_rate, title=ttl, out_path=OUT_PLOTS / f"cy4_ref_overview_{rid}.png")

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    atomic_write_json(OUT_META, results)
    print(f"Done in {results['elapsed_s']}s -> {OUT_META}")

    # Compact console summary table
    print("\n=== SUMMARY TABLE ===")
    print(f"{'ID':28s} {'Dur':5s} {'Atkms':5s} {'Cent':6s} {'WashC':6s} {'Flux':5s} {'TailR':5s} {'Mod%':5s} {'T60_Lo':6s} {'T60_Md':6s} {'T60_Hi':6s}")
    for grp_name, mapping in [("REF", results["references"]), ("SYN", results["synth_baselines"])]:
        for k, v in mapping.items():
            a = v["analysis"]
            b = a["basic"]
            atk = a["attack"]
            fw = a["flux_wash_tail"]
            mb = a["third_octave"]["macro_bands"]
            t_lo = mb["Low (100-400 Hz)"]["median_t60_s"]
            t_md = mb["Mid (1.2-3.5 kHz)"]["median_t60_s"]
            t_hi = mb["High-Mid (3.5-8 kHz)"]["median_t60_s"]
            s_lo = f"{t_lo:.2f}" if t_lo else "  N/A"
            s_md = f"{t_md:.2f}" if t_md else "  N/A"
            s_hi = f"{t_hi:.2f}" if t_hi else "  N/A"
            print(
                f"{k:28s} {b['duration_s']:5.2f} {atk['attack_onset_to_peak_ms']:5.2f} "
                f"{b['global_spectral_centroid_hz']:6.0f} {b['wash_spectral_centroid_hz']:6.0f} "
                f"{fw.get('mean_timbral_flux',0):5.3f} {fw.get('tail_max_autocorr_r',0):5.3f} "
                f"{fw.get('tail_mod_rms_pct',0):5.1f} {s_lo:6s} {s_md:6s} {s_hi:6s}"
            )
    print("\nSame-session zone ratios:")
    print(json.dumps(results["same_session_zone_ratios"], indent=2))


if __name__ == "__main__":
    main()
