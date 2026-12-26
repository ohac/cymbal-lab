#!/usr/bin/env python3
"""CY2 Phase 1 Diagnostic Investigation:
1. Why CY1 Model B 512 Modes vs 2048 Modes sound substantially different.
2. Why CY1 Bow Medium late tail sounds loop-like / fatiguing.

Reads CY1 presets strictly read-only and saves quantitative reports + diagnostic plots.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cymbal_lab import CymbalConfig, CymbalSynthesizer, StrikeEvent
from cymbal_lab.analysis import ANALYSIS_BANDS, compute_spectral_centroid_curve
from cymbal_lab.strike import generate_strike_force


def _pulse_spectrum_at_freqs(
    event: StrikeEvent,
    freqs_hz: np.ndarray,
    sample_rate: int,
    contact_time_ms_base: float,
) -> np.ndarray:
    """Exact DTFT magnitude of the discrete strike force pulse evaluated at mode frequencies."""
    pulse = generate_strike_force(event, sample_rate, contact_time_ms_base)
    dt = 1.0 / sample_rate
    t = np.arange(pulse.shape[0], dtype=np.float64) * dt
    # |sum_n pulse[n] * dt * exp(-j 2pi f t_n)|
    phase = -2.0 * math.pi * freqs_hz[:, None] * t[None, :]
    spec = np.sum((pulse * dt)[None, :] * np.exp(1j * phase), axis=1)
    return np.abs(spec)


def investigate_512_vs_2048(plate_cfg: CymbalConfig, out_plot: Path) -> dict[str, Any]:
    """Compare CY1 Model B 32/128/512/2048 modes quantitatively."""
    sr = plate_cfg.synthesis.sample_rate
    ev = StrikeEvent.at_zone(
        "bow",
        time_s=0.02,
        velocity=0.68,
        stick_hardness=plate_cfg.strike_defaults.stick_hardness,
    )

    banks = {}
    renders = {}
    for m in (32, 128, 512, 2048):
        cfg = copy.deepcopy(plate_cfg)
        cfg.synthesis.mode_count = m
        syn = CymbalSynthesizer(cfg)
        banks[m] = syn.modes
        renders[m] = syn.render_events([ev], duration_s=4.0)

    b512, b2048 = banks[512], banks[2048]
    keys512 = set(
        zip(
            b512.nodal_diameters.tolist(),
            b512.nodal_circles.tolist(),
            b512.angular_parity.tolist(),
        )
    )
    keys2048 = set(
        zip(
            b2048.nodal_diameters.tolist(),
            b2048.nodal_circles.tolist(),
            b2048.angular_parity.tolist(),
        )
    )
    common_keys = keys512 & keys2048

    # Check whether degenerate pairs (cos & sin of same (n, s)) are kept intact or broken by subsampling!
    def pair_intact_stats(bank) -> dict[str, Any]:
        ns_parities: dict[tuple[int, int], set[int]] = {}
        for n, s, p in zip(
            bank.nodal_diameters.tolist(),
            bank.nodal_circles.tolist(),
            bank.angular_parity.tolist(),
        ):
            if n > 0:
                ns_parities.setdefault((n, s), set()).add(p)
        intact = sum(1 for ps in ns_parities.values() if len(ps) == 2)
        broken = sum(1 for ps in ns_parities.values() if len(ps) == 1)
        return {"intact_pairs": intact, "broken_singletons": broken, "total_ns": len(ns_parities)}

    # Band-by-band mode count, excited radiated energy at t=0, and energy at t=1.5s
    band_stats: dict[str, Any] = {}
    for m in (32, 128, 512, 2048):
        b = banks[m]
        pulse_mag = _pulse_spectrum_at_freqs(
            ev, b.frequencies_hz, sr, plate_cfg.strike_defaults.contact_time_ms_base
        )
        spatial = b.spatial_response(ev.radius_norm, ev.angle_rad)
        # Initial radiated velocity amplitude proxy per mode
        amp0 = np.abs(spatial * b.excitation_gains * b.radiation_weights * pulse_mag)
        e0 = amp0 * amp0
        e_tail = e0 * np.exp(-2.0 * b.decay_rates * 1.5)
        e_total_integrated = e0 / (2.0 * b.decay_rates)

        # Nearest neighbor frequency spacing & audible beating pairs (0.5 - 15 Hz)
        df = np.diff(b.frequencies_hz)
        beating_pairs = int(np.sum((df >= 0.3) & (df <= 15.0)))

        per_band = {}
        for label, flo, fhi in ANALYSIS_BANDS:
            mask = (b.frequencies_hz >= flo) & (b.frequencies_hz < fhi)
            cnt = int(np.sum(mask))
            per_band[label] = {
                "mode_count": cnt,
                "density_per_khz": float(cnt / ((fhi - flo) / 1000.0)),
                "energy_t0_share_pct": float(100.0 * np.sum(e0[mask]) / max(np.sum(e0), 1e-30)),
                "energy_t1p5_share_pct": float(
                    100.0 * np.sum(e_tail[mask]) / max(np.sum(e_tail), 1e-30)
                ),
                "energy_integrated_share_pct": float(
                    100.0 * np.sum(e_total_integrated[mask]) / max(np.sum(e_total_integrated), 1e-30)
                ),
                "energy_t0_abs": float(np.sum(e0[mask])),
                "mean_t60_s": float(np.mean(b.t60_seconds[mask])) if cnt > 0 else 0.0,
            }

        # Attack (0.02-0.15s) vs Wash (0.5-3.5s) audio RMS and spectral centroid
        x = renders[m].audio
        x_att = x[int(0.02 * sr) : int(0.15 * sr)]
        x_wash = x[int(0.50 * sr) : int(3.50 * sr)]

        def spec_cent(sig: np.ndarray) -> float:
            sp = np.abs(np.fft.rfft(sig * np.hanning(sig.size)))
            fr = np.fft.rfftfreq(sig.size, 1.0 / sr)
            return float(np.sum(fr * sp) / max(np.sum(sp), 1e-12))

        band_stats[str(m)] = {
            "pair_stats": pair_intact_stats(b),
            "median_spacing_hz": float(np.median(df)) if df.size else 0.0,
            "beating_neighbor_pairs_0p3_15hz": beating_pairs,
            "total_e0": float(np.sum(e0)),
            "total_e_integrated": float(np.sum(e_total_integrated)),
            "attack_rms_dbfs": float(20 * np.log10(max(np.sqrt(np.mean(x_att**2)), 1e-12))),
            "wash_rms_dbfs": float(20 * np.log10(max(np.sqrt(np.mean(x_wash**2)), 1e-12))),
            "attack_centroid_hz": spec_cent(x_att),
            "wash_centroid_hz": spec_cent(x_wash),
            "bands": per_band,
        }

    # Check RNG damping discrepancy for modes shared between 512 and 2048
    map512 = {
        (int(n), int(s), int(p)): (float(f), float(t60))
        for n, s, p, f, t60 in zip(
            b512.nodal_diameters,
            b512.nodal_circles,
            b512.angular_parity,
            b512.frequencies_hz,
            b512.t60_seconds,
        )
    }
    map2048 = {
        (int(n), int(s), int(p)): (float(f), float(t60))
        for n, s, p, f, t60 in zip(
            b2048.nodal_diameters,
            b2048.nodal_circles,
            b2048.angular_parity,
            b2048.frequencies_hz,
            b2048.t60_seconds,
        )
    }
    t60_rel_diffs = []
    for k in common_keys:
        _, t1 = map512[k]
        _, t2 = map2048[k]
        t60_rel_diffs.append(abs(t1 - t2) / max(t2, 1e-9))

    # Plot diagnostic comparison for 512 vs 2048
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    fig.suptitle(
        "CY1 Diagnostic: Why 512 Modes vs 2048 Modes Sound Substantially Different",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Band energy share at t=0 and t=1.5s
    labels = [b[0].split(" (")[0] for b in ANALYSIS_BANDS]
    x_pos = np.arange(len(labels))
    w = 0.20
    ax = axes[0, 0]
    for idx, (m_key, col) in enumerate([("512", "#1f77b4"), ("2048", "#d62728")]):
        vals0 = [band_stats[m_key]["bands"][b[0]]["energy_t0_share_pct"] for b in ANALYSIS_BANDS]
        vals15 = [band_stats[m_key]["bands"][b[0]]["energy_t1p5_share_pct"] for b in ANALYSIS_BANDS]
        ax.bar(x_pos + (idx * 2 - 1.5) * w, vals0, w, color=col, alpha=0.85, label=f"M={m_key} (t=0s)")
        ax.bar(
            x_pos + (idx * 2 - 0.5) * w,
            vals15,
            w,
            color=col,
            alpha=0.40,
            hatch="//",
            label=f"M={m_key} (t=1.5s)",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Energy Share [%]")
    ax.set_title("Band Energy Share: Attack (t=0s) vs Tail (t=1.5s)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Attack vs Wash 1/12-octave spectra (512 vs 2048)
    ax = axes[0, 1]
    edges = np.geomspace(80.0, 21000.0, 84)
    centers = np.sqrt(edges[:-1] * edges[1:])
    for m, col in [(512, "#1f77b4"), (2048, "#d62728")]:
        for name, sl, ls in [("Attack (0-150ms)", slice(int(0.02 * sr), int(0.17 * sr)), "-"), ("Wash (0.6-3.0s)", slice(int(0.6 * sr), int(3.0 * sr)), "--")]:
            seg = renders[m].audio[sl]
            sp = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) / seg.size
            fr = np.fft.rfftfreq(seg.size, 1.0 / sr)
            vals = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                mk = (fr >= lo) & (fr < hi)
                vals.append(20 * np.log10(max(float(np.sqrt(np.mean(sp[mk] ** 2))) if np.any(mk) else 1e-12, 1e-12)))
            ax.semilogx(centers, vals, ls, lw=1.5, color=col, label=f"M={m} {name}")
    ax.set_xlim(80.0, 21000.0)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("1/12-Octave RMS [dB]")
    ax.set_title("Attack vs Wash Spectra: 512 vs 2048 Modes")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    # 3. Nearest-neighbor frequency spacing histogram (beating roughness)
    ax = axes[1, 0]
    df512 = np.diff(b512.frequencies_hz)
    df2048 = np.diff(b2048.frequencies_hz)
    bins = np.geomspace(0.05, 300.0, 50)
    ax.hist(df512, bins=bins, alpha=0.65, color="#1f77b4", label=f"M=512 (median={np.median(df512):.1f} Hz)")
    ax.hist(df2048, bins=bins, alpha=0.50, color="#d62728", label=f"M=2048 (median={np.median(df2048):.1f} Hz)")
    ax.axvspan(0.5, 15.0, color="gold", alpha=0.2, label="Audible beating zone (0.5-15 Hz)")
    ax.set_xscale("log")
    ax.set_xlabel("Adjacent Mode Spacing Δf [Hz]")
    ax.set_ylabel("Count")
    ax.set_title("Adjacent Mode Spacing & Beating Density")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    # 4. Mode subsampling gain distortion (512 vs 2048 amplitude per mode across freq)
    ax = axes[1, 1]
    ax.semilogx(
        b512.frequencies_hz,
        b512.t60_seconds,
        ".",
        ms=3.5,
        alpha=0.7,
        color="#1f77b4",
        label=f"M=512 (intact pairs={band_stats['512']['pair_stats']['intact_pairs']}, broken={band_stats['512']['pair_stats']['broken_singletons']})",
    )
    ax.semilogx(
        b2048.frequencies_hz,
        b2048.t60_seconds,
        ".",
        ms=2.0,
        alpha=0.35,
        color="#d62728",
        label=f"M=2048 (intact pairs={band_stats['2048']['pair_stats']['intact_pairs']}, broken={band_stats['2048']['pair_stats']['broken_singletons']})",
    )
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Mode T60 [s]")
    ax.set_title("Subsampling Effect on Mode Density & Degenerate Pair Pairing")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=140)
    plt.close(fig)

    return {
        "common_modes_512_2048": len(common_keys),
        "only_in_512": len(keys512 - keys2048),
        "only_in_2048": len(keys2048 - keys512),
        "shared_mode_t60_mean_rel_diff_due_to_rng_order": float(np.mean(t60_rel_diffs)) if t60_rel_diffs else 0.0,
        "shared_mode_t60_max_rel_diff_due_to_rng_order": float(np.max(t60_rel_diffs)) if t60_rel_diffs else 0.0,
        "by_mode_count": band_stats,
    }


def investigate_bow_tail(plate_cfg: CymbalConfig, out_plot: Path) -> dict[str, Any]:
    """Investigate why CY1 Bow Medium late tail sounds loop-like / fatiguing."""
    sr = plate_cfg.synthesis.sample_rate
    syn = CymbalSynthesizer(plate_cfg)
    ev = StrikeEvent.at_zone(
        "bow",
        time_s=0.02,
        velocity=0.62,
        stick_hardness=plate_cfg.strike_defaults.stick_hardness,
    )
    res_fast = syn.render_events([ev], duration_s=4.5, reset_before=True, exact_naive=False)
    # 1. Verify BLAS block acceleration has ZERO loop/block-boundary artifact vs exact sample-by-sample
    # Check 0.5s segment including tail via exact naive (on 1.5s total to be fast yet cover ~140 blocks)
    res_fast_short = syn.render_events([ev], duration_s=1.0, reset_before=True, exact_naive=False)
    res_naive_short = syn.render_events([ev], duration_s=1.0, reset_before=True, exact_naive=True)
    blas_vs_naive_max_err = float(np.max(np.abs(res_fast_short.audio - res_naive_short.audio)))
    blas_vs_naive_rel_err = blas_vs_naive_max_err / max(
        float(np.max(np.abs(res_naive_short.audio))), 1e-12
    )

    x = res_fast.audio
    b = syn.modes
    pulse_mag = _pulse_spectrum_at_freqs(
        ev, b.frequencies_hz, sr, plate_cfg.strike_defaults.contact_time_ms_base
    )
    spatial = b.spatial_response(ev.radius_norm, ev.angle_rad)
    amp0 = np.abs(spatial * b.excitation_gains * b.radiation_weights * pulse_mag) * plate_cfg.synthesis.output_gain

    # 2. Identify dominant surviving narrowband modes at t = 0.2s, 1.5s, 2.5s, 3.5s
    snapshot_dominance: dict[str, Any] = {}
    for t_snap in (0.2, 1.5, 2.5, 3.5):
        amp_t = amp0 * np.exp(-b.decay_rates * t_snap)
        e_t = amp_t * amp_t
        e_sum = float(np.sum(e_t))
        order = np.argsort(e_t)[::-1]
        top_modes = []
        for idx in order[:12]:
            i = int(idx)
            top_modes.append(
                {
                    "mode_idx": i,
                    "freq_hz": float(b.frequencies_hz[i]),
                    "n": int(b.nodal_diameters[i]),
                    "s": int(b.nodal_circles[i]),
                    "parity": int(b.angular_parity[i]),
                    "t60_s": float(b.t60_seconds[i]),
                    "energy_share_pct": float(100.0 * e_t[i] / max(e_sum, 1e-30)),
                }
            )
        # Concentration metric: how much energy is in the top 5 and top 10 modes?
        top5_pct = float(100.0 * np.sum(e_t[order[:5]]) / max(e_sum, 1e-30))
        top10_pct = float(100.0 * np.sum(e_t[order[:10]]) / max(e_sum, 1e-30))
        # Effective number of active modes (inverse participation ratio: (sum e)^2 / sum(e^2))
        eff_modes = float((e_sum * e_sum) / max(float(np.sum(e_t * e_t)), 1e-30))
        snapshot_dominance[f"t={t_snap:.1f}s"] = {
            "effective_mode_count_ipr": eff_modes,
            "top5_energy_share_pct": top5_pct,
            "top10_energy_share_pct": top10_pct,
            "top_modes": top_modes[:8],
        }

    # 3. Late-tail envelope modulation & autocorrelation analysis (t = 1.5s to 4.2s)
    tail = x[int(1.5 * sr) : int(4.2 * sr)]
    t_tail = np.arange(tail.size, dtype=np.float64) / sr + 1.5

    # Remove exponential trend to isolate periodic amplitude modulation (beating / loop feel)
    env_raw = np.abs(hilbert(tail))
    # Smooth envelope to 200 Hz (downsample by 240 -> 200 Hz)
    decim = 240
    n_env = (env_raw.size // decim) * decim
    env_ds = env_raw[:n_env].reshape(-1, decim).mean(axis=1)
    fs_env = sr / decim  # 200 Hz
    t_env = np.arange(env_ds.size, dtype=np.float64) / fs_env + 1.5

    # Detrend log-envelope linearly to get fractional amplitude modulation
    log_env = np.log(np.maximum(env_ds, 1e-12))
    slope, intercept = np.polyfit(t_env, log_env, 1)
    env_trend = np.exp(slope * t_env + intercept)
    env_rel = (env_ds / np.maximum(env_trend, 1e-12)) - 1.0  # relative modulation depth

    # Modulation spectrum (0.2 Hz - 40 Hz)
    mod_win = np.hanning(env_rel.size)
    mod_spec = np.abs(np.fft.rfft(env_rel * mod_win)) / (0.5 * env_rel.size)
    mod_freqs = np.fft.rfftfreq(env_rel.size, d=1.0 / fs_env)
    valid_mod = (mod_freqs >= 0.3) & (mod_freqs <= 40.0)
    mod_order = np.argsort(mod_spec[valid_mod])[::-1]
    vf = mod_freqs[valid_mod]
    vs = mod_spec[valid_mod]
    top_mod_peaks = [
        {"mod_freq_hz": float(vf[i]), "period_ms": float(1000.0 / vf[i]), "depth": float(vs[i])}
        for i in mod_order[:8]
    ]

    # Check if block-boundary rate (48000 / 512 = 93.75 Hz) appears in full envelope spectrum
    env_full_spec = np.abs(np.fft.rfft(env_raw * np.hanning(env_raw.size))) / env_raw.size
    env_full_freqs = np.fft.rfftfreq(env_raw.size, d=1.0 / sr)
    blk_freq = sr / 512.0  # 93.75 Hz
    blk_mask = np.abs(env_full_freqs - blk_freq) < 1.5
    blk_bg_mask = (env_full_freqs >= 60.0) & (env_full_freqs <= 130.0) & (~blk_mask)
    blk_ratio = float(
        np.max(env_full_spec[blk_mask]) / max(float(np.median(env_full_spec[blk_bg_mask])), 1e-15)
    )

    # Normalized autocorrelation of detrended envelope (lags 0.02s to 1.2s)
    env_z = env_rel - np.mean(env_rel)
    ac = np.correlate(env_z, env_z, mode="full")[env_z.size - 1 :]
    ac = ac / max(float(ac[0]), 1e-15)
    ac_lags = np.arange(ac.size, dtype=np.float64) / fs_env
    lag_mask = (ac_lags >= 0.04) & (ac_lags <= 1.2)
    ac_max_idx = int(np.argmax(ac[lag_mask]))
    ac_peak_lag = float(ac_lags[lag_mask][ac_max_idx])
    ac_peak_val = float(ac[lag_mask][ac_max_idx])

    # Modulation RMS depth (quantifies how strongly the tail throbs/loops)
    mod_rms_depth = float(np.sqrt(np.mean(env_rel * env_rel)))
    mod_peak_to_trough_db = float(
        20.0 * np.log10(
            max(float(np.percentile(env_ds / env_trend, 95)), 1e-6)
            / max(float(np.percentile(env_ds / env_trend, 5)), 1e-6)
        )
    )

    # Plot Bow tail diagnostic
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    fig.suptitle(
        "CY1 Diagnostic: Bow Medium Late Tail (1.5–4.2 s) — Loop-Like Beating & Mode Concentration",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Detrended envelope modulation over time
    ax = axes[0, 0]
    ax.plot(t_env, env_rel * 100.0, lw=1.1, color="#c0392b")
    ax.set_title(
        f"Detrended Tail Envelope Modulation (RMS={mod_rms_depth*100:.1f}%, P95/P5={mod_peak_to_trough_db:.1f} dB)"
    )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Relative Amplitude Deviation [%]")
    ax.grid(True, alpha=0.3)

    # 2. Envelope modulation spectrum (beating rates)
    ax = axes[0, 1]
    ax.plot(mod_freqs[valid_mod], mod_spec[valid_mod] * 100.0, lw=1.3, color="#1f4e79")
    for pk in top_mod_peaks[:4]:
        ax.axvline(pk["mod_freq_hz"], color="#d95f02", ls="--", alpha=0.6)
        ax.text(
            pk["mod_freq_hz"] + 0.3,
            pk["depth"] * 100.0,
            f"{pk['mod_freq_hz']:.1f} Hz",
            fontsize=8,
            color="#d95f02",
        )
    ax.set_title("Tail Envelope Modulation Spectrum (Beating Frequencies)")
    ax.set_xlabel("Modulation Frequency [Hz]")
    ax.set_ylabel("Modulation Amplitude [%]")
    ax.grid(True, alpha=0.3)

    # 3. Envelope autocorrelation (shows periodic loop-like repetition!)
    ax = axes[1, 0]
    show = ac_lags <= 1.2
    ax.plot(ac_lags[show], ac[show], lw=1.3, color="#2ca02c")
    ax.axhline(0.0, color="k", lw=0.6)
    ax.axvline(ac_peak_lag, color="#d62728", ls="--", alpha=0.7, label=f"Strongest periodic lag = {ac_peak_lag*1000:.1f} ms (r={ac_peak_val:.2f})")
    ax.set_title("Detrended Tail Envelope Autocorrelation (Periodic Loop Check)")
    ax.set_xlabel("Lag [s]")
    ax.set_ylabel("Normalized Autocorrelation")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 4. Effective active mode count & Top-5 energy concentration over time
    ax = axes[1, 1]
    t_grid = np.linspace(0.05, 4.2, 60)
    ipr_curve = []
    top5_curve = []
    for tg in t_grid:
        et = (amp0 * np.exp(-b.decay_rates * tg)) ** 2
        es = float(np.sum(et))
        ipr_curve.append((es * es) / max(float(np.sum(et * et)), 1e-30))
        top5_curve.append(100.0 * float(np.sum(np.sort(et)[-5:])) / max(es, 1e-30))
    l1 = ax.plot(t_grid, ipr_curve, lw=1.8, color="#1f77b4", label="Effective Active Modes (IPR)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Effective Active Modes (IPR)", color="#1f77b4")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    l2 = ax2.plot(t_grid, top5_curve, "--", lw=1.8, color="#d62728", label="Top-5 Modes Energy Share [%]")
    ax2.set_ylabel("Top-5 Modes Energy Share [%]", color="#d62728")
    ax2.set_ylim(0, 105)
    ax.set_title("Mode Collapse in Tail: Only a Few Narrowband Modes Survive")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8)

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=140)
    plt.close(fig)

    return {
        "blas_vs_naive_max_err": blas_vs_naive_max_err,
        "blas_vs_naive_rel_err": blas_vs_naive_rel_err,
        "block_boundary_93p75hz_peak_to_median_ratio": blk_ratio,
        "tail_envelope_mod_rms_depth": mod_rms_depth,
        "tail_envelope_p95_p5_db": mod_peak_to_trough_db,
        "tail_autocorr_strongest_lag_s": ac_peak_lag,
        "tail_autocorr_strongest_val": ac_peak_val,
        "top_modulation_peaks": top_mod_peaks,
        "snapshot_dominance": snapshot_dominance,
    }


def main() -> None:
    plate_cfg = CymbalConfig.load_json(ROOT / "presets" / "jazz_ride_plate.json")
    plot_dir = ROOT / "outputs" / "plots" / "cy2"
    meta_dir = ROOT / "outputs" / "metadata"
    plot_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    print("[CY2-Diag] 1/2 Investigating 512 vs 2048 Modes...")
    res_modes = investigate_512_vs_2048(plate_cfg, plot_dir / "diag_512_vs_2048_modes.png")

    print("[CY2-Diag] 2/2 Investigating Bow Medium late tail...")
    res_tail = investigate_bow_tail(plate_cfg, plot_dir / "diag_bow_medium_tail.png")

    out = {"modes_512_vs_2048": res_modes, "bow_medium_tail": res_tail}
    out_path = meta_dir / "cy2_cy1_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[CY2-Diag] Saved {out_path}")

    # Concise terminal summary
    print("\n--- 512 vs 2048 Summary ---")
    print(f"Common modes: {res_modes['common_modes_512_2048']}, only_512: {res_modes['only_in_512']}, only_2048: {res_modes['only_in_2048']}")
    print(f"RNG T60 rel diff on shared modes: mean={res_modes['shared_mode_t60_mean_rel_diff_due_to_rng_order']:.3f}, max={res_modes['shared_mode_t60_max_rel_diff_due_to_rng_order']:.3f}")
    for m in ("512", "2048"):
        st = res_modes["by_mode_count"][m]
        print(
            f"  M={m}: pairs intact={st['pair_stats']['intact_pairs']}, broken={st['pair_stats']['broken_singletons']}, "
            f"beating_neighbors={st['beating_neighbor_pairs_0p3_15hz']}, "
            f"att_cent={st['attack_centroid_hz']:.0f}Hz, wash_cent={st['wash_centroid_hz']:.0f}Hz"
        )

    print("\n--- Bow Medium Tail Summary ---")
    print(f"BLAS vs naive rel_err={res_tail['blas_vs_naive_rel_err']:.2e}, 93.75Hz block ratio={res_tail['block_boundary_93p75hz_peak_to_median_ratio']:.2f}")
    print(f"Tail mod RMS={res_tail['tail_envelope_mod_rms_depth']*100:.1f}%, P95/P5={res_tail['tail_envelope_p95_p5_db']:.1f} dB, strongest autocorr lag={res_tail['tail_autocorr_strongest_lag_s']*1000:.1f}ms (r={res_tail['tail_autocorr_strongest_val']:.3f})")
    for snap, info in res_tail["snapshot_dominance"].items():
        print(f"  {snap}: IPR={info['effective_mode_count_ipr']:.1f} modes, top5={info['top5_energy_share_pct']:.1f}%, top10={info['top10_energy_share_pct']:.1f}%")
    print("  Top modes at t=2.5s:")
    for tm in res_tail["snapshot_dominance"]["t=2.5s"]["top_modes"][:6]:
        print(f"    f={tm['freq_hz']:7.2f}Hz (n={tm['n']:2d},s={tm['s']:2d},p={tm['parity']:+d}) T60={tm['t60_s']:.2f}s share={tm['energy_share_pct']:.1f}%")


if __name__ == "__main__":
    main()
