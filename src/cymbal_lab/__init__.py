"""cymbal-lab: Physical modeling research sandbox for cymbal synthesis (CY1-CY5)."""

# Enforce single-thread BLAS/OMP limits BEFORE importing numpy or scipy anywhere
from .runtime import enforce_single_thread_blas as _enforce_single_thread_blas

_enforce_single_thread_blas()

__version__ = "0.5.5-cy55"

from .config import (
    CymbalConfig,
    DampingParams,
    EmpiricalModalParams,
    PlateEmpiricalAdjustments,
    PlatePhysicalParams,
    RadiationParams,
    StrikeDefaults,
    SynthesisConfig,
)
from .modes import ModalBank, generate_modes
from .resonator import ModalResonatorBank
from .strike import POSITION_PRESETS, StrikeEvent, generate_strike_force
from .synth import CymbalSynthesizer, RenderResult, read_wav, save_wav

__all__ = [
    "__version__",
    "CymbalConfig",
    "SynthesisConfig",
    "PlatePhysicalParams",
    "PlateEmpiricalAdjustments",
    "EmpiricalModalParams",
    "DampingParams",
    "RadiationParams",
    "StrikeDefaults",
    "ModalBank",
    "generate_modes",
    "ModalResonatorBank",
    "StrikeEvent",
    "POSITION_PRESETS",
    "generate_strike_force",
    "CymbalSynthesizer",
    "RenderResult",
    "save_wav",
    "read_wav",
]
