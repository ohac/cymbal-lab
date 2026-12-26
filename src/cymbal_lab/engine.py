"""CY5 Unified Parametric Cymbal Engine (Ride, Crash, Hi-Hat plates).

Design principles:
1. Shared physical pipeline across Ride, Crash, and Hi-Hat:
   ShellGeometryParams -> Sanders-Koiter FEM (cached) -> ModalBank -> Damping ->
   Radiation (Rayleigh unbaffled OR 3D Fresnel near-field) -> Optional Virtual Hammering ->
   Optional Sparse SAV Nonlinear Coupling (cached).
2. Strict separation between:
   - Timbre / Instrument Spec (`CymbalEngineSpec`: physical parameters + explicit musical adjustments)
   - Compute Quality (`ComputeQualityConfig`: tier light/minimal_hertz/standard/full, mode counts, rank, oversample)
   - Precomputation (`compile_cymbal` -> `CompiledCymbalArtifact`, serializable for future CY6 Rust/WASM)
     vs Playback Rendering (`render_cymbal`).
3. Full backwards compatibility with CY3 bright/crisp Ride (`cy5_ride_cy3_classic`) and CY4 calibrated Rides.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

from .asymmetry import PerturbedModalBank, VirtualHammeringParams, apply_virtual_hammering_perturbation
from .bidirectional_strike import (
    HertzStickParams,
    StrikeContactDiagnostic,
    render_bidirectional_linear_events,
    render_combined_nonlinear_bidirectional,
)
from .cache import atomic_write_json, atomic_write_npz, load_or_solve_shell_eigenmodes
from .cy2_modes import CY2DampingConfig, build_shell_modal_bank, select_modes_cy2
from .cy4_calibration import (
    CY4DampingParams,
    CY4FresnelRadiationParams,
    compute_cy4_damping,
    compute_fresnel_nearfield_radiation,
)
from .modes import ModalBank
from .nonlinear_modal import (
    NonlinearCouplingConfig,
    SAVSimulationResult,
    SparseNonlinearCoupling,
    build_or_load_physical_shell_coupling,
)
from .radiation import AcousticRadiationConfig
from .resonator import ModalResonatorBank
from .shell_fem import ShellEigenResult, ShellGeometryParams
from .strike import StrikeEvent

QualityTierCY5 = Literal["light", "minimal_hertz", "standard", "full"]
InstrumentFamily = Literal["ride", "crash", "hihat_plate"]
RadiationKind = Literal["rayleigh_unbaffled", "fresnel_nearfield"]
DampingKind = Literal["cy2_mount", "cy4_calibrated"]


@dataclass
class ComputeQualityConfig:
    """Compute quality settings, fully orthogonal to instrument timbre preset."""

    tier: QualityTierCY5 = "full"
    linear_mode_count: int = 512
    nonlinear_mode_count: int = 64
    svd_rank: int = 24
    oversample: int = 2


@dataclass
class MusicalAdjustments:
    """Explicitly separated musical production trim controls (kept distinct from physical parameters)."""

    output_gain: float = 7.5
    bell_level_trim_db: float = 0.0
    high_shelf_tilt_db_per_dec: float = 0.0


@dataclass
class StrikeZoneDefaults:
    """Default physical strike locations and stick-tip compliance per cymbal zone."""

    bell_radius_norm: float = 0.20
    bow_radius_norm: float = 0.62
    edge_radius_norm: float = 0.94
    stick_hardness_scale: float = 1.0
    bell_hardness_scale: float = 1.0
    unidirectional_contact_time_ms: float = 0.24
    reference_impulse_scale: float = 0.115


@dataclass
class CymbalEngineSpec:
    """Complete parametric specification of a single cymbal plate (Ride, Crash, or Hi-Hat plate)."""

    name: str
    family: InstrumentFamily
    description: str
    shell: ShellGeometryParams
    # Acoustic radiation
    radiation_kind: RadiationKind = "fresnel_nearfield"
    fresnel_radiation: CY4FresnelRadiationParams = field(default_factory=CY4FresnelRadiationParams)
    rayleigh_radiation: AcousticRadiationConfig = field(
        default_factory=lambda: AcousticRadiationConfig(model="rayleigh_unbaffled", observer_elevation_deg=38.0)
    )
    # Damping
    damping_kind: DampingKind = "cy4_calibrated"
    cy4_damping: CY4DampingParams = field(default_factory=CY4DampingParams)
    cy2_damping: CY2DampingConfig = field(
        default_factory=lambda: CY2DampingConfig(
            variant="mount_energy",
            base_decay_rate=0.72,
            freq_decay_slope=0.48,
            freq_decay_exponent=0.88,
            mode_decay_variation=0.14,
            low_freq_mount_boost=0.55,
            mount_energy_coeff=4.5,
            max_variation_sigma=0.35,
        )
    )
    # Virtual hammering
    hammering: VirtualHammeringParams = field(default_factory=VirtualHammeringParams)
    hammering_enabled: bool = True
    # Strike & bidirectional Hertz contact
    hertz_stick: HertzStickParams = field(default_factory=HertzStickParams)
    strike_zones: StrikeZoneDefaults = field(default_factory=StrikeZoneDefaults)
    # Nonlinear modal coupling
    nonlinear_relaxation_factor: float = 0.85
    nonlinear_sav_shift_c0: float = 15.0
    exact_damped_prewarp: bool = True
    # Separated musical tone controls
    musical: MusicalAdjustments = field(default_factory=MusicalAdjustments)
    seed: int = 42


@dataclass
class CompiledCymbalArtifact:
    """Precomputed modal bank & sparse nonlinear coupling ready for fast rendering or CY6 Rust export."""

    spec: CymbalEngineSpec
    quality: ComputeQualityConfig
    sample_rate: int
    shell_mass_kg: float
    bank_base: ModalBank  # Axisymmetric (n, s) bank
    bank_active: ModalBank  # PerturbedModalBank if hammering enabled & tier != minimal_hertz
    coupling: Optional[SparseNonlinearCoupling]
    compile_stats: dict[str, Any]


def save_engine_spec(spec: CymbalEngineSpec, path: Path) -> None:
    """Write a CymbalEngineSpec to JSON with explicit physical vs musical classification."""
    payload = asdict(spec)
    payload["phase"] = "CY5"
    payload["schema"] = "cymbal_engine_spec_v1"
    payload["parameter_separation"] = {
        "physical": [
            "shell",
            "radiation_kind",
            "fresnel_radiation",
            "rayleigh_radiation",
            "damping_kind",
            "cy4_damping",
            "cy2_damping",
            "hammering",
            "hertz_stick",
            "strike_zones",
            "nonlinear_relaxation_factor",
            "nonlinear_sav_shift_c0",
            "exact_damped_prewarp",
        ],
        "musical": ["musical (output_gain, bell_level_trim_db, high_shelf_tilt_db_per_dec)"],
    }
    atomic_write_json(path, payload)


def load_engine_spec(path: Path) -> CymbalEngineSpec:
    """Load a CymbalEngineSpec back from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return CymbalEngineSpec(
        name=raw["name"],
        family=raw["family"],
        description=raw["description"],
        shell=ShellGeometryParams(**raw["shell"]),
        radiation_kind=raw["radiation_kind"],
        fresnel_radiation=CY4FresnelRadiationParams(**raw["fresnel_radiation"]),
        rayleigh_radiation=AcousticRadiationConfig(**raw["rayleigh_radiation"]),
        damping_kind=raw["damping_kind"],
        cy4_damping=CY4DampingParams(**raw["cy4_damping"]),
        cy2_damping=CY2DampingConfig(**raw["cy2_damping"]),
        hammering=VirtualHammeringParams(**raw["hammering"]),
        hammering_enabled=bool(raw["hammering_enabled"]),
        hertz_stick=HertzStickParams(**raw["hertz_stick"]),
        strike_zones=StrikeZoneDefaults(**raw["strike_zones"]),
        nonlinear_relaxation_factor=float(raw["nonlinear_relaxation_factor"]),
        nonlinear_sav_shift_c0=float(raw["nonlinear_sav_shift_c0"]),
        exact_damped_prewarp=bool(raw["exact_damped_prewarp"]),
        musical=MusicalAdjustments(**raw["musical"]),
        seed=int(raw.get("seed", 42)),
    )


def compile_cymbal(
    spec: CymbalEngineSpec,
    quality: ComputeQualityConfig,
    root: Path,
    sample_rate: int = 48000,
    build_nonlinear: Optional[bool] = None,
) -> CompiledCymbalArtifact:
    """Precomputation stage: solve/load Shell FEM, compute damping/radiation, optional virtual
    hammering, and optional sparse nonlinear coupling tensors."""
    t0 = time.perf_counter()
    shell_res, fem_hit, fem_s = load_or_solve_shell_eigenmodes(
        spec.shell, cache_dir=root / "outputs" / "cache" / "shell_fem"
    )

    # 1. Build full shell modal bank
    if spec.damping_kind == "cy2_mount" and spec.radiation_kind == "rayleigh_unbaffled":
        full_bank = build_shell_modal_bank(
            shell_res,
            spec.shell,
            sample_rate=sample_rate,
            seed=spec.seed,
            asymmetry_split_ratio=0.0025,
            dcfg=spec.cy2_damping,
            rad_cfg=spec.rayleigh_radiation,
        )
        rad_diag: dict[str, Any] = {"model": "rayleigh_unbaffled"}
    else:
        init_rad = (
            spec.rayleigh_radiation
            if spec.radiation_kind == "rayleigh_unbaffled"
            else AcousticRadiationConfig(model="cy1_empirical")
        )
        init_damp = spec.cy2_damping if spec.damping_kind == "cy2_mount" else CY2DampingConfig(variant="cy1_baseline")
        full_bank = build_shell_modal_bank(
            shell_res,
            spec.shell,
            sample_rate=sample_rate,
            seed=spec.seed,
            asymmetry_split_ratio=0.0020,
            dcfg=init_damp,
            rad_cfg=init_rad,
        )
        if spec.damping_kind == "cy4_calibrated":
            sig, t60 = compute_cy4_damping(full_bank, shell_res, spec.cy4_damping)
            full_bank = replace(full_bank, decay_rates=sig, t60_seconds=t60)
        if spec.radiation_kind == "fresnel_nearfield":
            rw, rad_diag = compute_fresnel_nearfield_radiation(
                full_bank, shell_res, spec.shell, spec.fresnel_radiation
            )
            full_bank = replace(full_bank, radiation_weights=rw)
        else:
            rad_diag = {"model": "rayleigh_unbaffled"}

    # Optional explicit musical tilt (0.0 for pure physical models)
    if abs(spec.musical.high_shelf_tilt_db_per_dec) > 1e-6:
        decades = np.log10(np.maximum(full_bank.frequencies_hz, 200.0) / 2000.0)
        tilt = np.power(10.0, (spec.musical.high_shelf_tilt_db_per_dec * np.maximum(decades, -0.5)) / 20.0)
        full_bank = replace(full_bank, radiation_weights=full_bank.radiation_weights * tilt)

    # 2. Mode selection at requested linear_mode_count
    bank_base = select_modes_cy2(
        full_bank,
        target_mode_count=quality.linear_mode_count,
        strategy="band_stratified_contribution",
        sample_rate=sample_rate,
        contact_time_ms_base=spec.strike_zones.unidirectional_contact_time_ms,
    )

    # 3. Virtual hammering (disabled automatically for tier == 'minimal_hertz' or hammering_enabled=False)
    use_ham = spec.hammering_enabled and (spec.hammering.num_dimples > 0) and (quality.tier != "minimal_hertz")
    if use_ham:
        bank_active, ham_diag = apply_virtual_hammering_perturbation(bank_base, spec.hammering)
    else:
        bank_active = bank_base
        ham_diag = {"is_virtual_hammering": False}

    # 4. Sparse physical nonlinear coupling (only when needed for 'full' or explicitly requested)
    need_nl = (quality.tier == "full") if build_nonlinear is None else bool(build_nonlinear)
    coupling: Optional[SparseNonlinearCoupling] = None
    nl_hit = False
    nl_s = 0.0
    if need_nl and quality.nonlinear_mode_count > 0:
        nl_cfg = NonlinearCouplingConfig(
            n_coupled_modes=min(quality.nonlinear_mode_count, bank_base.num_modes),
            strain_rank=quality.svd_rank,
            max_strain_harmonic=6,
            n_radial_basis=4,
            relaxation_factor=spec.nonlinear_relaxation_factor,
            include_quadratic=True,
            include_cubic=True,
            oversample=quality.oversample,
            physical_impulse_scale=spec.strike_zones.reference_impulse_scale,
            sav_shift_c0=spec.nonlinear_sav_shift_c0,
        )
        coupling, nl_hit, nl_s = build_or_load_physical_shell_coupling(
            shell_res,
            spec.shell,
            bank_base,
            nl_cfg,
            cache_dir=root / "outputs" / "cache" / "nonlinear",
        )

    stats = {
        "compile_total_s": round(time.perf_counter() - t0, 3),
        "fem_cache_hit": fem_hit,
        "fem_time_s": round(fem_s, 3),
        "nl_cache_hit": nl_hit,
        "nl_build_s": round(nl_s, 3),
        "shell_mass_kg": round(float(shell_res.meridian.mass_kg), 4),
        "total_shell_modes": int(full_bank.num_modes),
        "active_linear_modes": int(bank_active.num_modes),
        "fundamental_hz": round(float(bank_active.frequencies_hz[0]), 2),
        "radiation_diag": rad_diag,
        "hammering_diag": ham_diag,
    }
    return CompiledCymbalArtifact(
        spec=spec,
        quality=quality,
        sample_rate=sample_rate,
        shell_mass_kg=float(shell_res.meridian.mass_kg),
        bank_base=bank_base,
        bank_active=bank_active,
        coupling=coupling,
        compile_stats=stats,
    )


def save_compiled_artifact(artifact: CompiledCymbalArtifact, out_dir: Path) -> tuple[Path, Path]:
    """Serialize precomputed modal bank & sparse nonlinear coupling into Rust/WASM-ready
    flat arrays (.npz) + explicit JSON manifest (.meta.json).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{artifact.spec.name}_{artifact.quality.tier}_m{artifact.bank_active.num_modes}"
    npz_path = out_dir / f"{stem}.npz"
    meta_path = out_dir / f"{stem}.meta.json"

    b = artifact.bank_active
    arrays: dict[str, np.ndarray] = {
        "frequencies_hz": b.frequencies_hz.astype(np.float64),
        "decay_rates": b.decay_rates.astype(np.float64),
        "excitation_gains": b.excitation_gains.astype(np.float64),
        "radiation_weights": b.radiation_weights.astype(np.float64),
        "nodal_diameters": b.nodal_diameters.astype(np.int32),
        "nodal_circles": b.nodal_circles.astype(np.int32),
        "angular_parity": b.angular_parity.astype(np.int32),
        "radial_grid": b.radial_grid.astype(np.float64),
        "radial_profiles": b.radial_profiles.astype(np.float64),
    }
    # If PerturbedModalBank, serialize block mixing matrices so Rust/WASM can evaluate hybridized shapes directly!
    has_mixing = isinstance(b, PerturbedModalBank) and len(b.mixing_blocks) > 0
    if has_mixing:
        assert isinstance(b, PerturbedModalBank)
        arrays["num_mixing_blocks"] = np.array([len(b.mixing_blocks)], dtype=np.int32)
        for bi, (blk_idx, C_blk) in enumerate(b.mixing_blocks):
            arrays[f"mix_idx_{bi}"] = blk_idx.astype(np.int32)
            arrays[f"mix_C_{bi}"] = C_blk.astype(np.float64)

    has_nl = artifact.coupling is not None
    if has_nl:
        assert artifact.coupling is not None
        arrays["nl_coupled_indices"] = artifact.coupling.coupled_indices.astype(np.int32)
        arrays["nl_L_mat"] = artifact.coupling.L_mat.astype(np.float64)
        arrays["nl_S_tensor"] = artifact.coupling.S_tensor.astype(np.float64)

    atomic_write_npz(npz_path, **arrays)

    # Estimate compact f32 runtime footprint for CY6 Rust/WASM planning
    f32_modal_bytes = int(b.num_modes * 4 * 8 + b.radial_profiles.size * 4)
    f32_nl_bytes = (
        int((artifact.coupling.L_mat.size + artifact.coupling.S_tensor.size) * 4)
        if artifact.coupling is not None
        else 0
    )
    manifest = {
        "schema": "cymbal_compiled_artifact_v1",
        "spec_name": artifact.spec.name,
        "family": artifact.spec.family,
        "quality": asdict(artifact.quality),
        "sample_rate": artifact.sample_rate,
        "shell_mass_kg": artifact.shell_mass_kg,
        "num_modes": int(b.num_modes),
        "has_mixing_blocks": has_mixing,
        "has_nonlinear_coupling": has_nl,
        "estimated_rust_f32_modal_kb": round(f32_modal_bytes / 1024.0, 2),
        "estimated_rust_f32_nl_kb": round(f32_nl_bytes / 1024.0, 2),
        "compile_stats": artifact.compile_stats,
        "npz_file": npz_path.name,
    }
    atomic_write_json(meta_path, manifest)
    return npz_path, meta_path


def _adapt_events(events: list[StrikeEvent], spec: CymbalEngineSpec) -> list[StrikeEvent]:
    sz = spec.strike_zones
    bell_trim = 10.0 ** (spec.musical.bell_level_trim_db / 20.0)
    out: list[StrikeEvent] = []
    for ev in events:
        r_new = ev.radius_norm
        h_scale = sz.stick_hardness_scale
        v_new = ev.velocity
        if ev.position_name == "bell" or ev.radius_norm < 0.25:
            r_new = sz.bell_radius_norm
            h_scale = sz.stick_hardness_scale * sz.bell_hardness_scale
            if abs(spec.musical.bell_level_trim_db) > 1e-6:
                v_new = float(np.clip(ev.velocity * bell_trim, 0.02, 1.0))
        elif ev.position_name == "edge" or ev.radius_norm > 0.88:
            r_new = sz.edge_radius_norm
        elif ev.position_name == "bow":
            r_new = sz.bow_radius_norm
        out.append(
            StrikeEvent(
                time_s=ev.time_s,
                radius_norm=r_new,
                angle_rad=ev.angle_rad,
                velocity=v_new,
                stick_hardness=float(np.clip(ev.stick_hardness * h_scale, 0.05, 0.98)),
                position_name=ev.position_name,
            )
        )
    return out


def render_cymbal(
    artifact: CompiledCymbalArtifact,
    events: list[StrikeEvent],
    duration_s: float,
    tier_override: Optional[QualityTierCY5] = None,
) -> dict[str, Any]:
    """Playback rendering stage using a precompiled CompiledCymbalArtifact."""
    spec = artifact.spec
    tier: QualityTierCY5 = tier_override if tier_override is not None else artifact.quality.tier
    bank = artifact.bank_base if tier == "minimal_hertz" else artifact.bank_active
    sr = artifact.sample_rate
    n_samples = int(round(duration_s * sr))
    ev_eff = _adapt_events(events, spec)

    t0 = time.perf_counter()
    if tier == "light":
        res = ModalResonatorBank(bank, sample_rate=sr)
        audio = (
            res.process_events(
                ev_eff,
                num_samples=n_samples,
                contact_time_ms_base=spec.strike_zones.unidirectional_contact_time_ms,
            )
            * spec.musical.output_gain
        )
        elapsed = time.perf_counter() - t0
        return {
            "tier": "light",
            "audio": audio,
            "render_time_s": elapsed,
            "rtf": elapsed / max(duration_s, 1e-6),
            "stick_diagnostics": None,
            "sav_result": None,
        }

    if tier in ("minimal_hertz", "standard"):
        audio, diags, elapsed = render_bidirectional_linear_events(
            bank,
            ev_eff,
            duration_s=duration_s,
            sample_rate=sr,
            output_gain=spec.musical.output_gain,
            shell_mass_kg=artifact.shell_mass_kg,
            stick_params=spec.hertz_stick,
            reference_impulse_scale=spec.strike_zones.reference_impulse_scale,
        )
        return {
            "tier": tier,
            "audio": audio,
            "render_time_s": elapsed,
            "rtf": elapsed / max(duration_s, 1e-6),
            "stick_diagnostics": diags,
            "sav_result": None,
        }

    if tier == "full":
        if artifact.coupling is None:
            raise ValueError("CompiledCymbalArtifact has no nonlinear coupling; compile with tier='full' or build_nonlinear=True.")
        audio, diags, sav_res = render_combined_nonlinear_bidirectional(
            bank,
            artifact.coupling,
            ev_eff,
            duration_s=duration_s,
            sample_rate=sr,
            output_gain=spec.musical.output_gain,
            shell_mass_kg=artifact.shell_mass_kg,
            stick_params=spec.hertz_stick,
            exact_damped_prewarp=spec.exact_damped_prewarp,
        )
        elapsed = time.perf_counter() - t0
        return {
            "tier": "full",
            "audio": audio,
            "render_time_s": elapsed,
            "rtf": elapsed / max(duration_s, 1e-6),
            "stick_diagnostics": diags,
            "sav_result": sav_res,
        }

    raise ValueError(f"Unknown quality tier: {tier}")


# ---------------------------------------------------------------------------
# Canonical CY5 Ride & Crash Preset Library (all distinct, physical-first)
# ---------------------------------------------------------------------------


def build_cy5_preset_library(root: Path) -> dict[str, CymbalEngineSpec]:
    """Construct the canonical CY5 Ride (5 presets) and Crash (2 presets) library."""
    base_ride_shell_json = json.loads(
        (root / "presets" / "cy2_shell_variable_thickness.json").read_text(encoding="utf-8")
    )
    ride_shell_base = ShellGeometryParams(**base_ride_shell_json["shell_geometry"])

    # Load CY4 calibrated Natural / Dark / Defined JSONs if present so CY4 calibration is preserved verbatim
    cy4_nat_raw = json.loads((root / "presets" / "cy4_natural_ride.json").read_text(encoding="utf-8"))
    cy4_dark_raw = json.loads((root / "presets" / "cy4_dark_jazz_ride.json").read_text(encoding="utf-8"))
    cy4_def_raw = json.loads((root / "presets" / "cy4_defined_ride.json").read_text(encoding="utf-8"))

    # 1. CY3 Classic Ride: exact compatible bright/crisp CY3 Ride timbre (8/11 user 'Good' rating!)
    cy3_classic = CymbalEngineSpec(
        name="cy5_ride_cy3_classic",
        family="ride",
        description=(
            "CY3 Classic Ride (compatibility preset): preserves CY3's bright, crisp ride timbre "
            "(Rayleigh unbaffled radiation, mount-energy damping, 11g crisp Hertz contact, 28-dimple hammering)."
        ),
        shell=ride_shell_base,
        radiation_kind="rayleigh_unbaffled",
        rayleigh_radiation=AcousticRadiationConfig(model="rayleigh_unbaffled", observer_elevation_deg=38.0),
        damping_kind="cy2_mount",
        cy2_damping=CY2DampingConfig(
            variant="mount_energy",
            base_decay_rate=0.72,
            freq_decay_slope=0.48,
            freq_decay_exponent=0.88,
            mode_decay_variation=0.14,
            low_freq_mount_boost=0.55,
            mount_energy_coeff=4.5,
            max_variation_sigma=0.35,
        ),
        hammering=VirtualHammeringParams(
            num_dimples=28,
            thickness_perturb_std=0.045,
            stiffness_prestress_std=0.070,
            dimple_width_norm=0.075,
            block_size=48,
            max_perturbed_modes=256,
            seed=1337,
        ),
        hammering_enabled=True,
        hertz_stick=HertzStickParams(
            stick_mass_kg=0.011,
            contact_stiffness_base=2.8e8,
            restitution_coeff=0.62,
            max_impact_velocity_m_s=6.5,
            velocity_exponent=1.25,
        ),
        strike_zones=StrikeZoneDefaults(
            bell_radius_norm=0.17,
            bow_radius_norm=0.62,
            edge_radius_norm=0.96,
            stick_hardness_scale=1.0,
            bell_hardness_scale=1.0,
            unidirectional_contact_time_ms=0.18,
            reference_impulse_scale=0.16,
        ),
        nonlinear_relaxation_factor=0.70,
        nonlinear_sav_shift_c0=5.0,
        exact_damped_prewarp=False,
        musical=MusicalAdjustments(output_gain=6.8, bell_level_trim_db=0.0, high_shelf_tilt_db_per_dec=0.0),
    )

    # 2. Natural Ride (CY4 calibrated)
    ride_natural = CymbalEngineSpec(
        name="cy5_ride_natural",
        family="ride",
        description="CY4-calibrated Natural Ride ported cleanly into the unified CY5 engine.",
        shell=ride_shell_base,
        radiation_kind="fresnel_nearfield",
        fresnel_radiation=CY4FresnelRadiationParams(**cy4_nat_raw["radiation"]),
        damping_kind="cy4_calibrated",
        cy4_damping=CY4DampingParams(**cy4_nat_raw["damping"]),
        hammering=VirtualHammeringParams(**cy4_nat_raw["hammering"]),
        hammering_enabled=True,
        hertz_stick=HertzStickParams(**cy4_nat_raw["hertz_stick"]),
        strike_zones=StrikeZoneDefaults(
            bell_radius_norm=cy4_nat_raw["bell_radius_norm"],
            bow_radius_norm=cy4_nat_raw["bow_radius_norm"],
            edge_radius_norm=cy4_nat_raw["edge_radius_norm"],
            stick_hardness_scale=cy4_nat_raw["stick_hardness_scale"],
            bell_hardness_scale=cy4_nat_raw["bell_hardness_scale"],
            unidirectional_contact_time_ms=cy4_nat_raw["light_contact_time_ms"],
            reference_impulse_scale=cy4_nat_raw["reference_impulse_scale"],
        ),
        nonlinear_relaxation_factor=float(cy4_nat_raw["nonlinear"]["relaxation_factor"]),
        nonlinear_sav_shift_c0=10.0,
        exact_damped_prewarp=True,
        musical=MusicalAdjustments(
            output_gain=float(cy4_nat_raw["output_gain"]),
            bell_level_trim_db=float(cy4_nat_raw["bell_level_trim_db"]),
            high_shelf_tilt_db_per_dec=float(cy4_nat_raw["high_shelf_tilt_db_per_dec"]),
        ),
    )

    # 3. Dark Jazz Ride (CY4 warm/dark)
    ride_dark = CymbalEngineSpec(
        name="cy5_ride_dark_jazz",
        family="ride",
        description="CY4 Dark Jazz Ride ported into the unified CY5 engine (warm wash, soft wood tip, restrained Bell).",
        shell=ride_shell_base,
        radiation_kind="fresnel_nearfield",
        fresnel_radiation=CY4FresnelRadiationParams(**cy4_dark_raw["radiation"]),
        damping_kind="cy4_calibrated",
        cy4_damping=CY4DampingParams(**cy4_dark_raw["damping"]),
        hammering=VirtualHammeringParams(**cy4_dark_raw["hammering"]),
        hammering_enabled=True,
        hertz_stick=HertzStickParams(**cy4_dark_raw["hertz_stick"]),
        strike_zones=StrikeZoneDefaults(
            bell_radius_norm=cy4_dark_raw["bell_radius_norm"],
            bow_radius_norm=cy4_dark_raw["bow_radius_norm"],
            edge_radius_norm=cy4_dark_raw["edge_radius_norm"],
            stick_hardness_scale=cy4_dark_raw["stick_hardness_scale"],
            bell_hardness_scale=cy4_dark_raw["bell_hardness_scale"],
            unidirectional_contact_time_ms=cy4_dark_raw["light_contact_time_ms"],
            reference_impulse_scale=cy4_dark_raw["reference_impulse_scale"],
        ),
        nonlinear_relaxation_factor=float(cy4_dark_raw["nonlinear"]["relaxation_factor"]),
        nonlinear_sav_shift_c0=10.0,
        exact_damped_prewarp=True,
        musical=MusicalAdjustments(
            output_gain=float(cy4_dark_raw["output_gain"]),
            bell_level_trim_db=float(cy4_dark_raw["bell_level_trim_db"]),
            high_shelf_tilt_db_per_dec=float(cy4_dark_raw["high_shelf_tilt_db_per_dec"]),
        ),
    )

    # 4. Defined Ride (CY4 defined ping)
    ride_defined = CymbalEngineSpec(
        name="cy5_ride_defined",
        family="ride",
        description="CY4 Defined Ride ported into the unified CY5 engine (crisp stick definition, controlled wash).",
        shell=ride_shell_base,
        radiation_kind="fresnel_nearfield",
        fresnel_radiation=CY4FresnelRadiationParams(**cy4_def_raw["radiation"]),
        damping_kind="cy4_calibrated",
        cy4_damping=CY4DampingParams(**cy4_def_raw["damping"]),
        hammering=VirtualHammeringParams(**cy4_def_raw["hammering"]),
        hammering_enabled=True,
        hertz_stick=HertzStickParams(**cy4_def_raw["hertz_stick"]),
        strike_zones=StrikeZoneDefaults(
            bell_radius_norm=cy4_def_raw["bell_radius_norm"],
            bow_radius_norm=cy4_def_raw["bow_radius_norm"],
            edge_radius_norm=cy4_def_raw["edge_radius_norm"],
            stick_hardness_scale=cy4_def_raw["stick_hardness_scale"],
            bell_hardness_scale=cy4_def_raw["bell_hardness_scale"],
            unidirectional_contact_time_ms=cy4_def_raw["light_contact_time_ms"],
            reference_impulse_scale=cy4_def_raw["reference_impulse_scale"],
        ),
        nonlinear_relaxation_factor=float(cy4_def_raw["nonlinear"]["relaxation_factor"]),
        nonlinear_sav_shift_c0=10.0,
        exact_damped_prewarp=True,
        musical=MusicalAdjustments(
            output_gain=float(cy4_def_raw["output_gain"]),
            bell_level_trim_db=float(cy4_def_raw["bell_level_trim_db"]),
            high_shelf_tilt_db_per_dec=float(cy4_def_raw["high_shelf_tilt_db_per_dec"]),
        ),
    )

    # 5. Bright Ride (Physically designed via thicker/higher-arch geometry, crisper Hertz contact,
    #    closer overhead Fresnel angle, and lower high-frequency damping — NOT just an EQ boost!)
    bright_shell = replace(
        ride_shell_base,
        outer_diameter_m=0.508,  # 20" medium-heavy bright ride (~2.45 kg)
        bell_radius_m=0.068,
        bell_height_m=0.027,
        bow_arch_height_m=0.028,  # Higher arch raises membrane stiffness & pitch clarity
        thickness_bell_m=0.00230,
        thickness_bow_m=0.00155,
        thickness_edge_m=0.00095,
    )
    ride_bright = CymbalEngineSpec(
        name="cy5_ride_bright",
        family="ride",
        description=(
            "CY5 Bright Ride: physically shaped via thicker medium-heavy profile (2.4 kg), higher bow arch (28 mm), "
            "brighter crisp Hertz contact (15g / 1.5e8), and open high-frequency radiation (no EQ hack)."
        ),
        shell=bright_shell,
        radiation_kind="fresnel_nearfield",
        fresnel_radiation=CY4FresnelRadiationParams(
            mic_distance_m=0.68,
            mic_elevation_deg=44.0,
            rim_bypass_path_scale=1.15,
            high_freq_rolloff_hz=17000.0,
            high_freq_order=2.0,
        ),
        damping_kind="cy4_calibrated",
        cy4_damping=CY4DampingParams(
            base_decay_rate=0.68,
            mid_decay_slope=0.18,
            mid_decay_exponent=0.90,
            hf_decay_slope=0.65,  # Preserves bright high shimmer longer than Dark/Natural
            hf_decay_exponent=2.4,
            low_freq_stand_boost=1.45,  # Tight low end -> clean bright shimmer
            low_freq_stand_hz=340.0,
            mount_energy_coeff=6.0,
            bell_collar_damping=0.65,
            bending_strain_coeff=0.08,
            mode_decay_variation=0.15,
        ),
        hammering=VirtualHammeringParams(
            num_dimples=20,
            thickness_perturb_std=0.032,
            stiffness_prestress_std=0.052,
            dimple_width_norm=0.070,
            block_size=48,
            max_perturbed_modes=256,
            seed=901,
        ),
        hammering_enabled=True,
        hertz_stick=HertzStickParams(
            stick_mass_kg=0.015,
            contact_stiffness_base=1.5e8,
            restitution_coeff=0.68,
            max_impact_velocity_m_s=6.2,
            velocity_exponent=1.20,
        ),
        strike_zones=StrikeZoneDefaults(
            bell_radius_norm=0.20,
            bow_radius_norm=0.60,
            edge_radius_norm=0.94,
            stick_hardness_scale=1.12,
            bell_hardness_scale=0.96,
            unidirectional_contact_time_ms=0.19,
            reference_impulse_scale=0.13,
        ),
        nonlinear_relaxation_factor=0.72,
        nonlinear_sav_shift_c0=10.0,
        exact_damped_prewarp=True,
        musical=MusicalAdjustments(output_gain=6.5, bell_level_trim_db=0.0, high_shelf_tilt_db_per_dec=0.0),
    )

    # 6. 16" Thin Crash (Thin flexible tapered shell -> large deflection -> strong nonlinear energy transfer!)
    crash_16_shell = ShellGeometryParams(
        profile_type="variable_thickness_shell",
        outer_diameter_m=0.4064,  # 16 inches
        center_hole_diameter_m=0.0127,
        bell_radius_m=0.055,
        bell_height_m=0.020,
        bow_arch_height_m=0.017,  # Shallower flexible crash profile
        edge_lip_droop_m=0.0015,
        thickness_bell_m=0.00130,
        thickness_bow_m=0.00084,
        thickness_edge_m=0.00054,  # Very thin outer rim (~0.92 kg total mass)
        center_support="pinned_felt",
        mount_collar_radius_m=0.020,
        mount_trans_stiffness=1.2e5,
        mount_rot_stiffness=6.0e1,
        num_elements=48,
    )
    crash_16_thin = CymbalEngineSpec(
        name="cy5_crash_16_thin",
        family="crash",
        description=(
            "CY5 16\" Thin Crash: thin tapered shell (1.30->0.84->0.54 mm, ~0.9 kg) with shallow bow curvature "
            "for fast explosive attack, strong von Karman nonlinear energy cascade to HF shimmer, and quick decay."
        ),
        shell=crash_16_shell,
        radiation_kind="fresnel_nearfield",
        fresnel_radiation=CY4FresnelRadiationParams(
            mic_distance_m=0.78,
            mic_elevation_deg=48.0,
            rim_bypass_path_scale=1.35,
            high_freq_rolloff_hz=15500.0,
            high_freq_order=2.1,
        ),
        damping_kind="cy4_calibrated",
        cy4_damping=CY4DampingParams(
            base_decay_rate=0.95,  # Faster crash decay than 20" Ride
            mid_decay_slope=0.28,
            mid_decay_exponent=0.95,
            hf_decay_slope=1.35,
            hf_decay_exponent=2.6,
            low_freq_stand_boost=1.05,
            low_freq_stand_hz=260.0,
            mount_energy_coeff=5.5,
            bell_collar_damping=0.45,
            bending_strain_coeff=0.14,
            mode_decay_variation=0.20,
            max_variation_sigma=0.45,
            seed=301,
        ),
        hammering=VirtualHammeringParams(
            num_dimples=32,
            thickness_perturb_std=0.052,
            stiffness_prestress_std=0.082,
            dimple_width_norm=0.080,
            block_size=48,
            max_perturbed_modes=256,
            seed=3011,
        ),
        hammering_enabled=True,
        hertz_stick=HertzStickParams(
            stick_mass_kg=0.022,
            contact_stiffness_base=8.5e7,
            restitution_coeff=0.58,
            max_impact_velocity_m_s=6.8,  # Crash shank/edge hits have higher velocity
            velocity_exponent=1.15,
        ),
        strike_zones=StrikeZoneDefaults(
            bell_radius_norm=0.20,
            bow_radius_norm=0.65,
            edge_radius_norm=0.93,
            stick_hardness_scale=1.0,
            bell_hardness_scale=1.0,
            unidirectional_contact_time_ms=0.22,
            reference_impulse_scale=0.12,
        ),
        nonlinear_relaxation_factor=0.85,
        nonlinear_sav_shift_c0=25.0,  # Extra SAV shift margin for large-deflection thin crash!
        exact_damped_prewarp=True,
        musical=MusicalAdjustments(output_gain=3.2, bell_level_trim_db=0.0, high_shelf_tilt_db_per_dec=0.0),
        seed=301,
    )

    # 7. 18" Medium Crash (Larger, slightly thicker, fuller lower-mid wash and longer sustain)
    crash_18_shell = ShellGeometryParams(
        profile_type="variable_thickness_shell",
        outer_diameter_m=0.4572,  # 18 inches
        center_hole_diameter_m=0.0127,
        bell_radius_m=0.060,
        bell_height_m=0.022,
        bow_arch_height_m=0.020,
        edge_lip_droop_m=0.0020,
        thickness_bell_m=0.00155,
        thickness_bow_m=0.00102,
        thickness_edge_m=0.00066,  # ~1.35 kg medium crash
        center_support="pinned_felt",
        mount_collar_radius_m=0.021,
        mount_trans_stiffness=1.3e5,
        mount_rot_stiffness=7.0e1,
        num_elements=48,
    )
    crash_18_medium = CymbalEngineSpec(
        name="cy5_crash_18_medium",
        family="crash",
        description=(
            "CY5 18\" Medium Crash: larger 18-inch shell (1.55->1.02->0.66 mm, ~1.35 kg) with fuller low-mid "
            "body, longer sustain, and broad high-frequency wash growth on hard edge strikes."
        ),
        shell=crash_18_shell,
        radiation_kind="fresnel_nearfield",
        fresnel_radiation=CY4FresnelRadiationParams(
            mic_distance_m=0.82,
            mic_elevation_deg=50.0,
            rim_bypass_path_scale=1.40,
            high_freq_rolloff_hz=14500.0,
            high_freq_order=2.2,
        ),
        damping_kind="cy4_calibrated",
        cy4_damping=CY4DampingParams(
            base_decay_rate=0.72,  # Longer sustain than 16" Thin Crash
            mid_decay_slope=0.23,
            mid_decay_exponent=0.95,
            hf_decay_slope=1.15,
            hf_decay_exponent=2.7,
            low_freq_stand_boost=0.85,
            low_freq_stand_hz=250.0,
            mount_energy_coeff=5.8,
            bell_collar_damping=0.45,
            bending_strain_coeff=0.12,
            mode_decay_variation=0.19,
            max_variation_sigma=0.42,
            seed=401,
        ),
        hammering=VirtualHammeringParams(
            num_dimples=36,
            thickness_perturb_std=0.050,
            stiffness_prestress_std=0.080,
            dimple_width_norm=0.078,
            block_size=48,
            max_perturbed_modes=256,
            seed=4011,
        ),
        hammering_enabled=True,
        hertz_stick=HertzStickParams(
            stick_mass_kg=0.023,
            contact_stiffness_base=8.0e7,
            restitution_coeff=0.58,
            max_impact_velocity_m_s=6.8,
            velocity_exponent=1.15,
        ),
        strike_zones=StrikeZoneDefaults(
            bell_radius_norm=0.20,
            bow_radius_norm=0.64,
            edge_radius_norm=0.93,
            stick_hardness_scale=1.0,
            bell_hardness_scale=1.0,
            unidirectional_contact_time_ms=0.24,
            reference_impulse_scale=0.12,
        ),
        nonlinear_relaxation_factor=0.85,
        nonlinear_sav_shift_c0=25.0,
        exact_damped_prewarp=True,
        musical=MusicalAdjustments(output_gain=3.5, bell_level_trim_db=0.0, high_shelf_tilt_db_per_dec=0.0),
        seed=401,
    )

    library = {
        "cy5_ride_cy3_classic": cy3_classic,
        "cy5_ride_natural": ride_natural,
        "cy5_ride_dark_jazz": ride_dark,
        "cy5_ride_defined": ride_defined,
        "cy5_ride_bright": ride_bright,
        "cy5_crash_16_thin": crash_16_thin,
        "cy5_crash_18_medium": crash_18_medium,
    }
    for key, sp in library.items():
        save_engine_spec(sp, root / "presets" / f"{key}.json")
    return library
