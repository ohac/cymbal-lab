"""Explicit configuration schemas for CY1 cymbal synthesis.

Physical parameters that directly enter PDE/acoustic equations are strictly
separated from empirical timbre-shaping parameters. Unused parameter blocks
for a given model type are omitted (set to None) so no unimplemented physical
parameter is exposed as if it were active.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional


ModelType = Literal["kirchhoff_plate", "empirical_inharmonic"]
ModeSelectionStrategy = Literal["full_band_subsample", "lowest"]
RadiationMode = Literal["coincidence_approx", "empirical_tilt"]


@dataclass
class SynthesisConfig:
    """Core synthesis engine configuration."""

    model_type: ModelType = "kirchhoff_plate"
    sample_rate: int = 48000
    seed: int = 42
    mode_count: int = 512
    nyquist_margin: float = 0.45
    mode_selection: ModeSelectionStrategy = "full_band_subsample"
    output_gain: float = 1.0

    def __post_init__(self) -> None:
        if self.model_type not in ("kirchhoff_plate", "empirical_inharmonic"):
            raise ValueError(f"Unsupported model_type: {self.model_type}")
        if self.sample_rate < 8000:
            raise ValueError(f"sample_rate must be >= 8000, got {self.sample_rate}")
        if self.mode_count < 1:
            raise ValueError(f"mode_count must be >= 1, got {self.mode_count}")
        if not (0.05 < self.nyquist_margin < 0.495):
            raise ValueError(
                f"nyquist_margin must be in (0.05, 0.495), got {self.nyquist_margin}"
            )
        if self.mode_selection not in ("full_band_subsample", "lowest"):
            raise ValueError(f"Unsupported mode_selection: {self.mode_selection}")
        if self.output_gain <= 0.0:
            raise ValueError(f"output_gain must be > 0, got {self.output_gain}")

    @property
    def max_mode_freq_hz(self) -> float:
        return self.sample_rate * self.nyquist_margin


@dataclass
class PlatePhysicalParams:
    """Physical parameters directly entering the Kirchhoff-Love circular plate PDE.

    Active ONLY when synthesis.model_type == "kirchhoff_plate".
    Default values reflect a 20-inch thin jazz ride in B20 bronze
    (E = 85.1 GPa, rho = 8700 kg/m^3, nu = 0.36; Ogawa et al., 2019).
    """

    diameter_m: float = 0.508
    thickness_m: float = 0.00110
    density_kg_m3: float = 8700.0
    youngs_modulus_pa: float = 85.1e9
    poissons_ratio: float = 0.36
    air_speed_m_s: float = 343.0

    def __post_init__(self) -> None:
        if self.diameter_m <= 0.0:
            raise ValueError("diameter_m must be > 0")
        if self.thickness_m <= 0.0:
            raise ValueError("thickness_m must be > 0")
        if self.density_kg_m3 <= 0.0:
            raise ValueError("density_kg_m3 must be > 0")
        if self.youngs_modulus_pa <= 0.0:
            raise ValueError("youngs_modulus_pa must be > 0")
        if not (0.0 < self.poissons_ratio < 0.5):
            raise ValueError("poissons_ratio must be in (0, 0.5)")
        if self.air_speed_m_s <= 0.0:
            raise ValueError("air_speed_m_s must be > 0")

    @property
    def radius_m(self) -> float:
        return 0.5 * self.diameter_m

    @property
    def flexural_rigidity(self) -> float:
        """D = E * h^3 / (12 * (1 - nu^2)) [N*m]."""
        return (
            self.youngs_modulus_pa
            * (self.thickness_m**3)
            / (12.0 * (1.0 - self.poissons_ratio**2))
        )

    @property
    def areal_density(self) -> float:
        """rho * h [kg/m^2]."""
        return self.density_kg_m3 * self.thickness_m

    @property
    def mass_kg(self) -> float:
        """Total flat-plate mass [kg]."""
        import math

        return self.areal_density * math.pi * (self.radius_m**2)

    @property
    def coincidence_freq_hz(self) -> float:
        """Critical / coincidence frequency f_c = (c_0^2 / 2pi) * sqrt(rho*h / D)."""
        import math

        return (
            (self.air_speed_m_s**2)
            / (2.0 * math.pi)
            * math.sqrt(self.areal_density / self.flexural_rigidity)
        )


@dataclass
class PlateEmpiricalAdjustments:
    """Empirical symmetry-breaking and mounting adjustments applied to Model B.

    Strictly separated from PlatePhysicalParams because these are not derived
    from the ideal uniform free-edge Kirchhoff-Love PDE.
    """

    asymmetry_split_ratio: float = 0.0025
    mount_center_damping: float = 0.35

    def __post_init__(self) -> None:
        if self.asymmetry_split_ratio < 0.0 or self.asymmetry_split_ratio > 0.1:
            raise ValueError("asymmetry_split_ratio must be in [0.0, 0.1]")
        if self.mount_center_damping < 0.0:
            raise ValueError("mount_center_damping must be >= 0.0")


@dataclass
class EmpiricalModalParams:
    """Empirical modal distribution parameters for Model A (non-PDE baseline).

    Active ONLY when synthesis.model_type == "empirical_inharmonic".
    """

    min_freq_hz: float = 120.0
    max_freq_hz: float = 20000.0
    density_exponent: float = 1.05
    jitter_ratio: float = 0.35

    def __post_init__(self) -> None:
        if self.min_freq_hz <= 0.0:
            raise ValueError("min_freq_hz must be > 0")
        if self.max_freq_hz <= self.min_freq_hz:
            raise ValueError("max_freq_hz must be > min_freq_hz")
        if self.density_exponent <= 0.0:
            raise ValueError("density_exponent must be > 0")
        if not (0.0 <= self.jitter_ratio <= 0.9):
            raise ValueError("jitter_ratio must be in [0.0, 0.9]")


@dataclass
class DampingParams:
    """Empirical frequency-dependent modal damping model.

    sigma(f) = (base_decay_rate + freq_decay_slope * (f / ref_freq_hz)^p) * var_k
    where T60_k = ln(1000) / sigma_k.
    """

    base_decay_rate: float = 0.65
    freq_decay_slope: float = 0.85
    freq_decay_exponent: float = 1.25
    ref_freq_hz: float = 1000.0
    mode_decay_variation: float = 0.22

    def __post_init__(self) -> None:
        if self.base_decay_rate <= 0.0:
            raise ValueError("base_decay_rate must be > 0")
        if self.freq_decay_slope < 0.0:
            raise ValueError("freq_decay_slope must be >= 0")
        if self.freq_decay_exponent <= 0.0:
            raise ValueError("freq_decay_exponent must be > 0")
        if self.ref_freq_hz <= 0.0:
            raise ValueError("ref_freq_hz must be > 0")
        if not (0.0 <= self.mode_decay_variation < 0.95):
            raise ValueError("mode_decay_variation must be in [0.0, 0.95)")


@dataclass
class RadiationParams:
    """Approximate acoustic radiation efficiency weighting per mode.

    When mode == "coincidence_approx" (Model B), the transition frequency is
    computed physically from PlatePhysicalParams.coincidence_freq_hz.
    When mode == "empirical_tilt" (Model A), coincidence_ref_hz is used.
    """

    mode: RadiationMode = "coincidence_approx"
    low_freq_floor: float = 0.10
    rolloff_exponent: float = 1.4
    high_freq_rolloff_hz: float = 15500.0
    coincidence_ref_hz: Optional[float] = None

    def __post_init__(self) -> None:
        if self.mode not in ("coincidence_approx", "empirical_tilt"):
            raise ValueError(f"Unsupported radiation mode: {self.mode}")
        if not (0.0 <= self.low_freq_floor <= 1.0):
            raise ValueError("low_freq_floor must be in [0, 1]")
        if self.rolloff_exponent <= 0.0:
            raise ValueError("rolloff_exponent must be > 0")
        if self.high_freq_rolloff_hz <= 0.0:
            raise ValueError("high_freq_rolloff_hz must be > 0")
        if self.mode == "empirical_tilt" and (
            self.coincidence_ref_hz is None or self.coincidence_ref_hz <= 0.0
        ):
            raise ValueError(
                "coincidence_ref_hz must be > 0 when radiation.mode == 'empirical_tilt'"
            )


@dataclass
class StrikeDefaults:
    """Default strike excitation parameters (empirical contact pulse model)."""

    stick_hardness: float = 0.68
    contact_time_ms_base: float = 0.18
    strike_angle_rad: float = 0.0
    noise_mix: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.stick_hardness <= 1.0):
            raise ValueError("stick_hardness must be in [0.0, 1.0]")
        if self.contact_time_ms_base <= 0.05:
            raise ValueError("contact_time_ms_base must be > 0.05 ms")
        if self.noise_mix < 0.0:
            raise ValueError("noise_mix must be >= 0.0")


@dataclass
class CymbalConfig:
    """Complete, self-describing configuration for a cymbal synthesis preset."""

    name: str = "jazz_ride_plate"
    description: str = ""
    synthesis: SynthesisConfig = field(default_factory=SynthesisConfig)
    plate_physical: Optional[PlatePhysicalParams] = field(
        default_factory=PlatePhysicalParams
    )
    plate_empirical: Optional[PlateEmpiricalAdjustments] = field(
        default_factory=PlateEmpiricalAdjustments
    )
    empirical_modal: Optional[EmpiricalModalParams] = None
    damping: DampingParams = field(default_factory=DampingParams)
    radiation: RadiationParams = field(default_factory=RadiationParams)
    strike_defaults: StrikeDefaults = field(default_factory=StrikeDefaults)

    def __post_init__(self) -> None:
        if self.synthesis.model_type == "kirchhoff_plate":
            if self.plate_physical is None:
                raise ValueError(
                    "plate_physical must be provided when model_type == 'kirchhoff_plate'"
                )
            if self.plate_empirical is None:
                self.plate_empirical = PlateEmpiricalAdjustments()
            if self.empirical_modal is not None:
                raise ValueError(
                    "empirical_modal must be None when model_type == 'kirchhoff_plate' "
                    "to avoid exposing unused parameters"
                )
        elif self.synthesis.model_type == "empirical_inharmonic":
            if self.empirical_modal is None:
                raise ValueError(
                    "empirical_modal must be provided when model_type == 'empirical_inharmonic'"
                )
            if self.plate_physical is not None:
                raise ValueError(
                    "plate_physical must be None when model_type == 'empirical_inharmonic' "
                    "to avoid exposing unimplemented physical parameters"
                )
            if self.radiation.mode == "coincidence_approx":
                raise ValueError(
                    "radiation.mode='coincidence_approx' requires kirchhoff_plate physical params; "
                    "use 'empirical_tilt' for empirical_inharmonic"
                )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        # Drop None top-level optional sections for clean JSON
        return {k: v for k, v in raw.items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CymbalConfig":
        synthesis = SynthesisConfig(**data.get("synthesis", {}))
        plate_physical = (
            PlatePhysicalParams(**data["plate_physical"])
            if data.get("plate_physical") is not None
            else None
        )
        plate_empirical = (
            PlateEmpiricalAdjustments(**data["plate_empirical"])
            if data.get("plate_empirical") is not None
            else None
        )
        empirical_modal = (
            EmpiricalModalParams(**data["empirical_modal"])
            if data.get("empirical_modal") is not None
            else None
        )
        damping = DampingParams(**data.get("damping", {}))
        radiation = RadiationParams(**data.get("radiation", {}))
        strike_defaults = StrikeDefaults(**data.get("strike_defaults", {}))
        return cls(
            name=data.get("name", "unnamed"),
            description=data.get("description", ""),
            synthesis=synthesis,
            plate_physical=plate_physical,
            plate_empirical=plate_empirical,
            empirical_modal=empirical_modal,
            damping=damping,
            radiation=radiation,
            strike_defaults=strike_defaults,
        )

    def save_json(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "CymbalConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
