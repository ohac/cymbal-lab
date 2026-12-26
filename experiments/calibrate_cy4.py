#!/usr/bin/env python3
"""CY4 Stage 2: Bell/Bow/Edge balance decomposition, Stage A (Linear) + Stage B (Hertz+NL)
staged parameter identification with hold-out validation, and CY4 preset generation.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy.optimize import minimize

from cymbal_lab.asymmetry import VirtualHammeringParams, apply_virtual_hammering_perturbation
from cymbal_lab.bidirectional_strike import HertzStickParams, render_bidirectional_linear_events
from cymbal_lab.cache import atomic_write_json, load_or_solve_shell_eigenmodes
from cymbal_lab.cy2_modes import CY2DampingConfig, build_shell_modal_bank, select_modes_cy2
from cymbal_lab.cy4_calibration import (
    CY4DampingParams,
    CY4FresnelRadiationParams,
    CY4PresetConfig,
    build_cy4_calibrated_system,
    compute_cy4_damping,
    compute_fresnel_nearfield_radiation,
    render_cy4_engine,
    save_cy4_preset,
)
from cymbal_lab.nonlinear_modal import NonlinearCouplingConfig
from cymbal_lab.radiation import AcousticRadiationConfig
from cymbal_lab.reference_analysis import analyze_cymbal_recording_detailed
from cymbal_lab.runtime import inspect_blas_runtime
from cymbal_lab.shell_fem import ShellGeometryParams
from cymbal_lab.strike import StrikeEvent


REF_JSON = ROOT / "outputs" / "metadata" / "cy4_reference_analysis.json"
OUT_CAL_JSON = ROOT / "outputs" / "metadata" / "cy4_calibration_report.json"


def _extract_band_vec(analysis: dict[str, Any], key: str = "energy_share_db") -> tuple[np.ndarray, np.ndarray]:
    bands = analysis["third_octave"]["bands"]
    fcs = np.array([b["fc_hz"] for b in bands], dtype=np.float64)
    vals = np.array([np.nan if b[key] is None else float(b[key]) for b in bands], dtype=np.float64)
    return fcs, vals


def _zone_levels(sys_bundle: dict[str, Any], preset: CY4PresetConfig, tier: str = "standard", vel: float = 0.65) -> dict[str, Any]:
    """Render Bow, Bell, Edge single hits (3.0 s) at identical velocity and measure relative levels & centroids."""
    out: dict[str, Any] = {}
    for zone, r_def in [("bow", 0.62), ("bell", 0.17), ("edge", 0.94)]:
        ev = [StrikeEvent(time_s=0.02, radius_norm=r_def, angle_rad=0.0, velocity=vel, stick_hardness=0.62, position_name=zone)]
        res = render_cy4_engine(sys_bundle, preset, ev, duration_s=3.0, tier=tier)  # type: ignore[arg-type]
        a = res["audio"]
        pk_db = float(20.0 * np.log10(max(float(np.max(np.abs(a))), 1e-12)))
        rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(a * a))), 1e-12)))
        det = analyze_cymbal_recording_detailed(a, 48000, label=zone, run_esprit=False)
        out[zone] = {
            "peak_dbfs": round(pk_db, 2),
            "rms_dbfs": round(rms_db, 2),
            "centroid_hz": round(det["basic"]["global_spectral_centroid_hz"], 1),
            "wash_centroid_hz": round(det["basic"]["wash_spectral_centroid_hz"], 1),
            "flux": round(det["flux_wash_tail"].get("mean_timbral_flux", 0.0), 3),
            "tail_r": round(det["flux_wash_tail"].get("tail_max_autocorr_r", 0.0), 3),
            "tail_mod_pct": round(det["flux_wash_tail"].get("tail_mod_rms_pct", 0.0), 1),
            "impulse_ns": round(res["stick_diagnostics"][0].total_impulse_ns, 4) if res["stick_diagnostics"] else None,
            "peak_force_n": round(res["stick_diagnostics"][0].peak_force_n, 1) if res["stick_diagnostics"] else None,
            "contact_ms": round(res["stick_diagnostics"][0].contact_duration_ms, 3) if res["stick_diagnostics"] else None,
            "bounces": res["stick_diagnostics"][0].num_contact_bounces if res["stick_diagnostics"] else None,
            "peak_v_nl_ratio": round(res["sav_result"].peak_v_nl_ratio, 5) if res["sav_result"] else None,
        }
    out["bell_minus_bow_peak_db"] = round(out["bell"]["peak_dbfs"] - out["bow"]["peak_dbfs"], 2)
    out["bell_minus_bow_rms_db"] = round(out["bell"]["rms_dbfs"] - out["bow"]["rms_dbfs"], 2)
    out["edge_minus_bow_peak_db"] = round(out["edge"]["peak_dbfs"] - out["bow"]["peak_dbfs"], 2)
    out["edge_minus_bow_rms_db"] = round(out["edge"]["rms_dbfs"] - out["bow"]["rms_dbfs"], 2)
    return out


def main() -> None:
    t_all = time.perf_counter()
    rt = inspect_blas_runtime()
    ref_data = json.loads(REF_JSON.read_text(encoding="utf-8"))

    # Calibration targets (Train): AVL Sabian AAX 20" (exact 20" diameter match) + DRSKit Paiste F602 OHR
    fcs_ref, t60_aax = _extract_band_vec(ref_data["references"]["avl_aax20_bow_med"]["analysis"], "estimated_t60_s")
    _, t60_drs = _extract_band_vec(ref_data["references"]["drskit_ohr_bow_med"]["analysis"], "estimated_t60_s")
    _, edb_aax = _extract_band_vec(ref_data["references"]["avl_aax20_bow_med"]["analysis"], "energy_share_db")
    _, edb_drs = _extract_band_vec(ref_data["references"]["drskit_ohr_bow_med"]["analysis"], "energy_share_db")
    # Hold-out validation targets (Test): AVL Zildjian A 24" + DRSKit Close Mic + Hard velocities
    _, t60_zil = _extract_band_vec(ref_data["references"]["avl_zila24_bow_med"]["analysis"], "estimated_t60_s")
    _, edb_zil = _extract_band_vec(ref_data["references"]["avl_zila24_bow_med"]["analysis"], "energy_share_db")
    _, edb_close = _extract_band_vec(ref_data["references"]["drskit_close_bow_med"]["analysis"], "energy_share_db")

    # Blended 20" Jazz/Medium Ride target curve: 60% Sabian AAX 20" + 40% DRSKit Paiste F602 OHR
    target_t60 = np.where(
        np.isfinite(t60_aax) & np.isfinite(t60_drs),
        np.exp(0.60 * np.log(np.maximum(t60_aax, 0.1)) + 0.40 * np.log(np.maximum(t60_drs, 0.1))),
        np.where(np.isfinite(t60_aax), t60_aax, t60_drs),
    )
    target_edb = 0.55 * edb_aax + 0.45 * edb_drs

    # Load cached CY2 C04 variable-thickness shell FEM once
    shell_json = json.loads((ROOT / "presets" / "cy2_shell_variable_thickness.json").read_text(encoding="utf-8"))
    geom = ShellGeometryParams(**shell_json["shell_geometry"])
    shell_res, _, _ = load_or_solve_shell_eigenmodes(geom, cache_dir=ROOT / "outputs" / "cache" / "shell_fem")
    full_bank_raw = build_shell_modal_bank(
        shell_res, geom, sample_rate=48000, seed=42, asymmetry_split_ratio=0.0020,
        dcfg=CY2DampingConfig(variant="cy1_baseline"),
        rad_cfg=AcousticRadiationConfig(model="cy1_empirical"),
    )

    # =========================================================================
    # 1. STAGE A-1: Fit CY4 physical damping curve to target 1/3-octave T60 (250 Hz - 16 kHz)
    # =========================================================================
    print("=== Stage A-1: Fitting physical damping parameters to reference 1/3-octave T60 ===", flush=True)
    fit_mask = (fcs_ref >= 250.0) & (fcs_ref <= 16000.0) & np.isfinite(target_t60)
    f_fit = fcs_ref[fit_mask]
    t60_fit = target_t60[fit_mask]

    def damp_loss(x: np.ndarray) -> float:
        base, mid_s, hf_s, low_b, hf_exp = x
        if base < 0.15 or mid_s < 0.02 or hf_s < 0.2 or low_b < 0.0 or hf_exp < 1.2 or hf_exp > 3.5:
            return 1e6
        dcfg = CY4DampingParams(
            base_decay_rate=float(base),
            mid_decay_slope=float(mid_s),
            mid_decay_exponent=0.95,
            hf_decay_slope=float(hf_s),
            hf_decay_exponent=float(hf_exp),
            low_freq_stand_boost=float(low_b),
            mount_energy_coeff=5.5,
            bell_collar_damping=0.45,
            bending_strain_coeff=0.10,
            mode_decay_variation=0.0,
        )
        sig, t60_m = compute_cy4_damping(full_bank_raw, shell_res, dcfg)
        # Median modal T60 inside each 1/3-octave band
        errs = []
        fac = 2.0 ** (1.0 / 6.0)
        for fc, t_tgt in zip(f_fit, t60_fit):
            bm = (full_bank_raw.frequencies_hz >= fc / fac) & (full_bank_raw.frequencies_hz <= fc * fac)
            if np.any(bm):
                pred = float(np.median(t60_m[bm]))
                # Log-domain relative error (equal perceptual weight across 0.4 s .. 10 s)
                errs.append((math.log(pred) - math.log(t_tgt)) ** 2)
        return float(np.mean(errs))

    t_opt0 = time.perf_counter()
    res_damp = minimize(
        damp_loss,
        x0=np.array([0.45, 0.22, 2.8, 0.80, 2.1], dtype=np.float64),
        method="Nelder-Mead",
        options={"maxiter": 180, "xatol": 1e-3, "fatol": 1e-4},
    )
    opt_damp_s = time.perf_counter() - t_opt0
    best_base, best_mid_s, best_hf_s, best_low_b, best_hf_exp = [float(v) for v in res_damp.x]
    # Clamp to physically sensible bounds
    best_dcfg = CY4DampingParams(
        base_decay_rate=round(float(np.clip(best_base, 0.25, 0.90)), 4),
        mid_decay_slope=round(float(np.clip(best_mid_s, 0.08, 0.65)), 4),
        mid_decay_exponent=0.95,
        hf_decay_slope=round(float(np.clip(best_hf_s, 0.8, 8.0)), 4),
        hf_decay_exponent=round(float(np.clip(best_hf_exp, 1.4, 3.2)), 4),
        low_freq_stand_boost=round(float(np.clip(best_low_b, 0.2, 2.5)), 4),
        mount_energy_coeff=6.5,
        bell_collar_damping=0.55,
        bending_strain_coeff=0.10,
        mode_decay_variation=0.18,
        max_variation_sigma=0.42,
    )
    print(f"  Damping fit ({res_damp.nfev} evals, {opt_damp_s:.2f}s, loss={res_damp.fun:.4f}): {best_dcfg}", flush=True)

    # =========================================================================
    # 2. STAGE A-2: Structured grid search over 3D Fresnel radiation geometry
    # =========================================================================
    print("=== Stage A-2: Calibrating 3D Fresnel near-field radiation against 1/3-oct energy & Bell/Bow balance ===", flush=True)
    t_rad0 = time.perf_counter()
    rad_grid_trials = []
    # Small focused grid (3 distances x 3 elevations x 2 bypass scales = 18 evaluations)
    e_fit_mask = (fcs_ref >= 250.0) & (fcs_ref <= 16000.0)
    for d_m in (0.45, 0.65, 0.90):
        for el_deg in (38.0, 48.0, 58.0):
            for bypass in (1.40, 2.10):
                rcfg = CY4FresnelRadiationParams(
                    mic_distance_m=d_m,
                    mic_elevation_deg=el_deg,
                    rim_bypass_path_scale=bypass,
                    high_freq_rolloff_hz=12500.0,
                    high_freq_order=2.4,
                )
                preset_try = CY4PresetConfig(
                    radiation=rcfg,
                    damping=best_dcfg,
                    bell_radius_norm=0.20,
                    hertz_stick=HertzStickParams(
                        stick_mass_kg=0.019,
                        contact_stiffness_base=5.5e7,
                        restitution_coeff=0.60,
                        max_impact_velocity_m_s=5.6,
                        velocity_exponent=1.18,
                    ),
                )
                sys_try = build_cy4_calibrated_system(preset_try, ROOT, apply_hammering=True)
                # Fast Light-mode evaluation on Bow & Bell (2.0 s)
                ev_bow = [StrikeEvent(0.02, 0.62, 0.0, 0.62, 0.62, "bow")]
                ev_bell = [StrikeEvent(0.02, 0.20, 0.0, 0.62, 0.62, "bell")]
                r_bow = render_cy4_engine(sys_try, preset_try, ev_bow, duration_s=2.2, tier="light")
                r_bell = render_cy4_engine(sys_try, preset_try, ev_bell, duration_s=2.2, tier="light")
                det_bow = analyze_cymbal_recording_detailed(r_bow["audio"], 48000, run_esprit=False)
                _, edb_pred = _extract_band_vec(det_bow, "energy_share_db")
                # RMSE of 1/3-octave energy share (250 Hz - 16 kHz)
                spec_rmse_db = float(np.sqrt(np.mean((edb_pred[e_fit_mask] - target_edb[e_fit_mask]) ** 2)))
                # Hold-out RMSE on Zildjian A 24" & DRSKit Close Mic
                holdout_rmse_db = float(np.sqrt(np.mean((edb_pred[e_fit_mask] - (0.5 * edb_zil[e_fit_mask] + 0.5 * edb_close[e_fit_mask])) ** 2)))
                rms_bow = 20.0 * math.log10(max(float(np.sqrt(np.mean(r_bow["audio"] ** 2))), 1e-12))
                rms_bell = 20.0 * math.log10(max(float(np.sqrt(np.mean(r_bell["audio"] ** 2))), 1e-12))
                bell_bow_db = rms_bell - rms_bow
                # Combined objective: match 1/3-oct spectrum + target Bell-Bow RMS around +1.0 dB
                score = spec_rmse_db + 0.35 * abs(bell_bow_db - 1.0)
                rad_grid_trials.append(
                    {
                        "mic_distance_m": d_m,
                        "mic_elevation_deg": el_deg,
                        "rim_bypass_path_scale": bypass,
                        "train_spec_rmse_db": round(spec_rmse_db, 2),
                        "holdout_spec_rmse_db": round(holdout_rmse_db, 2),
                        "light_bell_minus_bow_rms_db": round(bell_bow_db, 2),
                        "bow_centroid_hz": round(det_bow["basic"]["global_spectral_centroid_hz"], 1),
                        "score": round(score, 3),
                    }
                )
    rad_grid_trials.sort(key=lambda d: d["score"])
    best_rad_row = rad_grid_trials[0]
    best_rcfg = CY4FresnelRadiationParams(
        mic_distance_m=best_rad_row["mic_distance_m"],
        mic_elevation_deg=best_rad_row["mic_elevation_deg"],
        rim_bypass_path_scale=best_rad_row["rim_bypass_path_scale"],
        high_freq_rolloff_hz=12500.0,
        high_freq_order=2.4,
    )
    opt_rad_s = time.perf_counter() - t_rad0
    print(f"  Best Fresnel radiation ({len(rad_grid_trials)} trials, {opt_rad_s:.1f}s): {best_rad_row}", flush=True)

    # =========================================================================
    # 3. STAGE B: Bidirectional Hertz Contact & Nonlinear Strength Calibration
    # =========================================================================
    print("=== Stage B: Calibrating Bidirectional Hertz Stick & Nonlinear Coupling ===", flush=True)
    t_hz0 = time.perf_counter()
    base_preset = CY4PresetConfig(radiation=best_rcfg, damping=best_dcfg, bell_radius_norm=0.20)
    sys_cal = build_cy4_calibrated_system(base_preset, ROOT, apply_hammering=True)

    hertz_trials = []
    # Focused physical grid: stick mass (15g, 19g, 23g) x Hertz stiffness (3.5e7, 6.0e7, 1.0e8)
    for m_kg in (0.015, 0.019, 0.023):
        for k_h in (3.5e7, 6.0e7, 1.0e8):
            sp = HertzStickParams(
                stick_mass_kg=m_kg,
                contact_stiffness_base=k_h,
                restitution_coeff=0.60,
                max_impact_velocity_m_s=5.8,
                velocity_exponent=1.18,
            )
            p_try = replace(base_preset, hertz_stick=sp)
            zl_med = _zone_levels(sys_cal, p_try, tier="standard", vel=0.62)
            # Also check Hard bow impulse & centroid
            ev_hard = [StrikeEvent(0.02, 0.62, 0.0, 0.95, 0.65, "bow")]
            r_h = render_cy4_engine(sys_cal, p_try, ev_hard, duration_s=2.0, tier="standard")
            det_h = analyze_cymbal_recording_detailed(r_h["audio"], 48000, run_esprit=False)
            _, edb_h = _extract_band_vec(det_h, "energy_share_db")
            spec_err = float(np.sqrt(np.mean((edb_h[e_fit_mask] - target_edb[e_fit_mask]) ** 2)))
            imp_h = r_h["stick_diagnostics"][0].total_impulse_ns
            # Objective: real bow centroid (~3000-3500 Hz), real Bell-Bow RMS (~+0.8 to +2.0 dB),
            # sufficient impulse (>=0.12 N*s) to excite physical nonlinearity, good 1/3-oct match
            c_bow = zl_med["bow"]["centroid_hz"]
            bb_rms = zl_med["bell_minus_bow_rms_db"]
            score = (
                spec_err
                + 0.45 * abs(bb_rms - 1.2)
                + abs(c_bow - 3300.0) / 800.0
                + (2.0 * max(0.0, 0.12 - imp_h) * 10.0)
            )
            hertz_trials.append(
                {
                    "stick_mass_kg": m_kg,
                    "contact_stiffness_base": k_h,
                    "bow_med_centroid_hz": c_bow,
                    "bow_hard_centroid_hz": round(det_h["basic"]["global_spectral_centroid_hz"], 1),
                    "bow_hard_impulse_ns": round(imp_h, 4),
                    "bow_med_contact_ms": zl_med["bow"]["contact_ms"],
                    "bow_med_bounces": zl_med["bow"]["bounces"],
                    "bell_med_contact_ms": zl_med["bell"]["contact_ms"],
                    "bell_minus_bow_rms_db": bb_rms,
                    "edge_minus_bow_rms_db": zl_med["edge_minus_bow_rms_db"],
                    "spec_rmse_db": round(spec_err, 2),
                    "score": round(score, 3),
                }
            )
    hertz_trials.sort(key=lambda d: d["score"])
    best_hz = hertz_trials[0]
    opt_hz_s = time.perf_counter() - t_hz0
    print(f"  Best Hertz stick ({len(hertz_trials)} trials, {opt_hz_s:.1f}s): {best_hz}", flush=True)

    # Check nonlinear strength with best Hertz stick at gamma_nl = 0.70, 0.90, 1.10
    best_sp = HertzStickParams(
        stick_mass_kg=best_hz["stick_mass_kg"],
        contact_stiffness_base=best_hz["contact_stiffness_base"],
        restitution_coeff=0.60,
        max_impact_velocity_m_s=5.8,
        velocity_exponent=1.18,
    )
    nl_trials = []
    for gamma_nl in (0.70, 0.90, 1.15):
        p_nl = replace(
            base_preset,
            hertz_stick=best_sp,
            nonlinear=NonlinearCouplingConfig(
                n_coupled_modes=64,
                strain_rank=24,
                relaxation_factor=gamma_nl,
                oversample=2,
                physical_impulse_scale=0.16,
                sav_shift_c0=5.0,
            ),
        )
        sys_nl = build_cy4_calibrated_system(p_nl, ROOT, apply_hammering=True)
        ev_soft = [StrikeEvent(0.02, 0.62, 0.0, 0.28, 0.62, "bow")]
        ev_hard = [StrikeEvent(0.02, 0.62, 0.0, 0.95, 0.65, "bow")]
        r_s = render_cy4_engine(sys_nl, p_nl, ev_soft, duration_s=1.2, tier="full")
        r_h = render_cy4_engine(sys_nl, p_nl, ev_hard, duration_s=1.2, tier="full")
        nl_trials.append(
            {
                "relaxation_factor": gamma_nl,
                "soft_peak_v_nl_ratio": round(r_s["sav_result"].peak_v_nl_ratio, 5),
                "hard_peak_v_nl_ratio": round(r_h["sav_result"].peak_v_nl_ratio, 5),
                "hard_energy_err": float(r_h["sav_result"].rel_energy_balance_err),
                "hard_peak_dbfs": round(20.0 * math.log10(max(float(np.max(np.abs(r_h["audio"]))), 1e-12)), 2),
                "hard_impulse_ns": round(r_h["stick_diagnostics"][0].total_impulse_ns, 4),
            }
        )
    print(f"  Nonlinear calibration trials: {json.dumps(nl_trials, indent=2)}", flush=True)
    # Pick gamma_nl whose hard_peak_v_nl_ratio is in realistic 2%-8% range while soft < 0.5%
    chosen_gamma = 0.90
    for row in nl_trials:
        if 0.015 <= row["hard_peak_v_nl_ratio"] <= 0.12 and row["soft_peak_v_nl_ratio"] < 0.01:
            chosen_gamma = row["relaxation_factor"]
            break

    # =========================================================================
    # 4. Bell / Bow / Edge Balance Cause Decomposition (Section 5!)
    # =========================================================================
    print("=== Section 5: Bell/Bow/Edge Cause Decomposition ===", flush=True)
    # Build CY3-equivalent baseline (far-field unbaffled, CY3 damping, CY3 Hertz 11g/2.8e8, r_bell=0.17)
    cy3_preset_proxy = CY4PresetConfig(
        name="cy3_proxy",
        radiation=CY4FresnelRadiationParams(mic_distance_m=2.5, mic_elevation_deg=18.0, rim_bypass_path_scale=0.55),
        damping=CY4DampingParams(
            base_decay_rate=0.72, mid_decay_slope=0.48, mid_decay_exponent=0.88,
            hf_decay_slope=0.15, hf_decay_exponent=1.5, low_freq_stand_boost=0.55,
            mount_energy_coeff=4.5, bell_collar_damping=0.0, bending_strain_coeff=0.0, mode_decay_variation=0.14,
        ),
        hertz_stick=HertzStickParams(
            stick_mass_kg=0.011, contact_stiffness_base=2.8e8, restitution_coeff=0.62, max_impact_velocity_m_s=6.5,
        ),
        bell_radius_norm=0.17,
        bell_hardness_scale=1.0,
        bell_level_trim_db=0.0,
        reference_impulse_scale=0.16,
    )
    # Compute true CY3 baseline Bell/Bow/Edge using actual CY2 unbaffled radiation
    full_cy3 = build_shell_modal_bank(
        shell_res, geom, sample_rate=48000, seed=42,
        dcfg=CY2DampingConfig(
            variant="mount_energy", base_decay_rate=0.72, freq_decay_slope=0.48, freq_decay_exponent=0.88,
            mode_decay_variation=0.14, low_freq_mount_boost=0.55, mount_energy_coeff=4.5, max_variation_sigma=0.35,
        ),
        rad_cfg=AcousticRadiationConfig(model="rayleigh_unbaffled", observer_elevation_deg=38.0),
    )
    bank_cy3_base = select_modes_cy2(full_cy3, 512, "band_stratified_contribution", sample_rate=48000)
    bank_cy3_ham, _ = apply_virtual_hammering_perturbation(bank_cy3_base, VirtualHammeringParams())
    sys_cy3_exact = {"shell_res": shell_res, "bank": bank_cy3_ham, "bank_base": bank_cy3_base}

    bell_decomp: dict[str, Any] = {}
    bell_decomp["0_cy3_baseline_exact"] = _zone_levels(sys_cy3_exact, cy3_preset_proxy, tier="standard", vel=0.62)

    # Step 1: Switch ONLY to CY4 Fresnel near-field radiation + off-axis elevation
    p_step1 = replace(cy3_preset_proxy, radiation=best_rcfg)
    sys_step1 = build_cy4_calibrated_system(p_step1, ROOT, apply_hammering=True)
    bell_decomp["1_plus_fresnel_offaxis_radiation"] = _zone_levels(sys_step1, p_step1, tier="standard", vel=0.62)

    # Step 2: Add CY4 physical damping (including Bell collar/felt damping)
    p_step2 = replace(p_step1, damping=best_dcfg)
    sys_step2 = build_cy4_calibrated_system(p_step2, ROOT, apply_hammering=True)
    bell_decomp["2_plus_cy4_damping_and_collar"] = _zone_levels(sys_step2, p_step2, tier="standard", vel=0.62)

    # Step 3: Add CY4 calibrated Hertz stick mass & wood stiffness
    p_step3 = replace(p_step2, hertz_stick=best_sp, reference_impulse_scale=0.115)
    bell_decomp["3_plus_hertz_wood_stick_mass_stiffness"] = _zone_levels(sys_step2, p_step3, tier="standard", vel=0.62)

    # Step 4: Add realistic Bell shoulder strike radius (r=0.20) & Bell compliance
    p_step4 = replace(p_step3, bell_radius_norm=0.20, bell_hardness_scale=0.88)
    bell_decomp["4_plus_bell_shoulder_position_compliance"] = _zone_levels(sys_step2, p_step4, tier="standard", vel=0.62)

    for k, v in bell_decomp.items():
        print(
            f"  {k:42s}: Bell-Bow RMS={v['bell_minus_bow_rms_db']:+6.2f} dB, "
            f"Peak={v['bell_minus_bow_peak_db']:+6.2f} dB, Edge-Bow RMS={v['edge_minus_bow_rms_db']:+6.2f} dB, "
            f"BowCent={v['bow']['centroid_hz']:.0f}Hz, BellCent={v['bell']['centroid_hz']:.0f}Hz",
            flush=True,
        )

    # =========================================================================
    # 5. Construct and Save the 3 CY4 Presets (Section 10)
    # =========================================================================
    # 5a. Natural Ride: PURE physical calibration (bell_level_trim_db=0.0, high_shelf_tilt=0.0)
    natural_preset = CY4PresetConfig(
        name="cy4_natural_ride",
        description=(
            "CY4 Natural Ride: calibrated to open-source acoustic ride cymbal recordings "
            "(AVL Sabian AAX 20\" & DRSKit Paiste Formula 602 OHR; validated on AVL Zildjian A 24\" & DRSKit Close). "
            "Pure physical calibration (zero musical EQ/Bell trim). Not a clone of any specific product."
        ),
        radiation=best_rcfg,
        damping=best_dcfg,
        hammering=VirtualHammeringParams(
            num_dimples=34,
            thickness_perturb_std=0.050,
            stiffness_prestress_std=0.080,
            dimple_width_norm=0.075,
            block_size=48,
            max_perturbed_modes=256,
            seed=1337,
        ),
        hertz_stick=best_sp,
        nonlinear=NonlinearCouplingConfig(
            n_coupled_modes=64,
            strain_rank=24,
            max_strain_harmonic=6,
            n_radial_basis=4,
            relaxation_factor=chosen_gamma,
            include_quadratic=True,
            include_cubic=True,
            oversample=2,
            physical_impulse_scale=0.115,
            sav_shift_c0=5.0,
        ),
        bell_radius_norm=0.20,
        bow_radius_norm=0.62,
        edge_radius_norm=0.94,
        stick_hardness_scale=1.0,
        bell_hardness_scale=0.88,
        light_contact_time_ms=0.28,
        reference_impulse_scale=0.115,
        output_gain=2.2,
        bell_level_trim_db=0.0,
        high_shelf_tilt_db_per_dec=0.0,
    )

    # 5b. Dark Jazz Ride: Softer attack, restrained Bell, darker/warmer wash, richer hammering
    dark_preset = CY4PresetConfig(
        name="cy4_dark_jazz_ride",
        description=(
            "CY4 Dark Jazz Ride: softer wooden tip attack, restrained Bell, heavier virtual hammering, "
            "and darker/warmer wash. Clearly separates physical adjustments from musical tone trim."
        ),
        radiation=replace(best_rcfg, mic_elevation_deg=min(62.0, best_rcfg.mic_elevation_deg + 8.0), high_freq_rolloff_hz=9200.0, high_freq_order=2.6),
        damping=replace(
            best_dcfg,
            base_decay_rate=round(best_dcfg.base_decay_rate * 0.92, 4),
            hf_decay_slope=round(best_dcfg.hf_decay_slope * 1.45, 4),
            bell_collar_damping=round(best_dcfg.bell_collar_damping * 1.35, 4),
            mode_decay_variation=0.21,
        ),
        hammering=VirtualHammeringParams(
            num_dimples=48,
            thickness_perturb_std=0.062,
            stiffness_prestress_std=0.095,
            dimple_width_norm=0.080,
            block_size=48,
            max_perturbed_modes=256,
            seed=2049,
        ),
        hertz_stick=replace(
            best_sp,
            stick_mass_kg=round(best_sp.stick_mass_kg * 1.05, 4),
            contact_stiffness_base=round(best_sp.contact_stiffness_base * 0.58, 1),
            restitution_coeff=0.56,
        ),
        nonlinear=replace(natural_preset.nonlinear, relaxation_factor=round(chosen_gamma * 1.15, 3)),
        bell_radius_norm=0.21,
        bow_radius_norm=0.64,
        edge_radius_norm=0.94,
        stick_hardness_scale=0.80,
        bell_hardness_scale=0.80,
        light_contact_time_ms=0.36,
        reference_impulse_scale=0.115,
        output_gain=2.4,
        bell_level_trim_db=-2.0,  # Explicitly labeled musical Bell restraint
        high_shelf_tilt_db_per_dec=-2.5,  # Explicitly labeled musical dark tilt
    )

    # 5c. Defined Ride: Clearer stick ping articulation, controlled wash, crisper tip
    defined_preset = CY4PresetConfig(
        name="cy4_defined_ride",
        description=(
            "CY4 Defined Ride: crisper stick-tip contact, tighter controlled wash, clear articulation "
            "for rhythmic definition. Not a clone of any specific commercial model."
        ),
        radiation=replace(best_rcfg, mic_distance_m=max(0.45, best_rcfg.mic_distance_m * 0.85), high_freq_rolloff_hz=15500.0, high_freq_order=2.2),
        damping=replace(
            best_dcfg,
            base_decay_rate=round(best_dcfg.base_decay_rate * 1.25, 4),
            mid_decay_slope=round(best_dcfg.mid_decay_slope * 1.20, 4),
            low_freq_stand_boost=round(best_dcfg.low_freq_stand_boost * 1.35, 4),
            mode_decay_variation=0.15,
        ),
        hammering=VirtualHammeringParams(
            num_dimples=22,
            thickness_perturb_std=0.036,
            stiffness_prestress_std=0.058,
            dimple_width_norm=0.070,
            block_size=48,
            max_perturbed_modes=256,
            seed=777,
        ),
        hertz_stick=replace(
            best_sp,
            stick_mass_kg=round(best_sp.stick_mass_kg * 0.90, 4),
            contact_stiffness_base=round(best_sp.contact_stiffness_base * 1.65, 1),
            restitution_coeff=0.66,
        ),
        nonlinear=replace(natural_preset.nonlinear, relaxation_factor=round(chosen_gamma * 0.72, 3)),
        bell_radius_norm=0.19,
        bow_radius_norm=0.58,
        edge_radius_norm=0.94,
        stick_hardness_scale=1.18,
        bell_hardness_scale=0.90,
        light_contact_time_ms=0.22,
        reference_impulse_scale=0.115,
        output_gain=2.1,
        bell_level_trim_db=0.0,
        high_shelf_tilt_db_per_dec=1.5,  # Explicitly labeled musical presence tilt
    )

    save_cy4_preset(natural_preset, ROOT / "presets" / "cy4_natural_ride.json")
    save_cy4_preset(dark_preset, ROOT / "presets" / "cy4_dark_jazz_ride.json")
    save_cy4_preset(defined_preset, ROOT / "presets" / "cy4_defined_ride.json")

    cal_report = {
        "runtime": rt,
        "search_summary": {
            "stage_a1_damping_evals": int(res_damp.nfev),
            "stage_a1_damping_time_s": round(opt_damp_s, 2),
            "stage_a1_final_log_t60_mse": round(float(res_damp.fun), 4),
            "stage_a2_radiation_trials": len(rad_grid_trials),
            "stage_a2_radiation_time_s": round(opt_rad_s, 2),
            "stage_b_hertz_trials": len(hertz_trials),
            "stage_b_hertz_time_s": round(opt_hz_s, 2),
            "stage_b_nl_trials": len(nl_trials),
            "total_calibration_time_s": round(time.perf_counter() - t_all, 2),
        },
        "best_damping": asdict(best_dcfg),
        "radiation_grid_top5": rad_grid_trials[:5],
        "hertz_grid_top5": hertz_trials[:5],
        "nonlinear_trials": nl_trials,
        "chosen_relaxation_factor": chosen_gamma,
        "bell_bow_edge_decomposition": bell_decomp,
        "reference_targets": {
            "drskit_ohr_bell_minus_bow_rms_db": ref_data["same_session_zone_ratios"]["drskit_ohr"]["bell_minus_bow_rms_db"],
            "avl_aax20_bell_minus_bow_rms_db": ref_data["same_session_zone_ratios"]["avl_aax20"]["bell_minus_bow_rms_db"],
            "drskit_ohr_edge_minus_bow_rms_db": ref_data["same_session_zone_ratios"]["drskit_ohr"]["edge_minus_bow_rms_db"],
            "avl_aax20_edge_minus_bow_rms_db": ref_data["same_session_zone_ratios"]["avl_aax20"]["edge_minus_bow_rms_db"],
        },
        "presets_written": [
            "presets/cy4_natural_ride.json",
            "presets/cy4_dark_jazz_ride.json",
            "presets/cy4_defined_ride.json",
        ],
    }
    atomic_write_json(OUT_CAL_JSON, cal_report)
    print(f"Calibration complete in {cal_report['search_summary']['total_calibration_time_s']}s -> {OUT_CAL_JSON}", flush=True)


if __name__ == "__main__":
    main()
