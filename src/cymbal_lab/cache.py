"""Atomic disk caching, incomplete-output detection, and progressive JSONL logging."""

from __future__ import annotations

import hashlib
import json
import os
import time
import wave
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .runtime import get_process_memory_and_threads
from .shell_fem import (
    ShellEigenResult,
    ShellGeometryParams,
    ShellMeridian,
    solve_axisymmetric_shell_eigenmodes,
)

CACHE_SCHEMA_VERSION = "shell_fem_v1_global_cylindrical"


def compute_config_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a JSON-serializable config dict."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def atomic_write_json(path: str | Path, data: dict[str, Any]) -> None:
    """Write JSON to a temporary file in the same directory and atomically rename."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def atomic_write_npz(path: str | Path, **arrays: np.ndarray) -> None:
    """Write a .npz archive atomically via a temporary file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.npz")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, target)


def is_valid_wav_file(path: str | Path, min_frames: int = 100) -> bool:
    """Verify a WAV file exists, opens cleanly, has expected sample count, and is non-truncated."""
    p = Path(path)
    if not p.exists() or p.stat().st_size < 128:
        return False
    try:
        with wave.open(str(p), "rb") as wf:
            n_frames = wf.getnframes()
            sampwidth = wf.getsampwidth()
            n_ch = wf.getnchannels()
            if n_frames < min_frames:
                return False
            expected_data_bytes = n_frames * sampwidth * n_ch
            # File must be at least WAV header (44 bytes) + audio payload
            return p.stat().st_size >= expected_data_bytes + 44
    except Exception:
        return False


def is_valid_json_file(path: str | Path) -> bool:
    p = Path(path)
    if not p.exists() or p.stat().st_size < 2:
        return False
    try:
        json.loads(p.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def is_valid_png_file(path: str | Path) -> bool:
    p = Path(path)
    if not p.exists() or p.stat().st_size < 1024:
        return False
    raw = p.read_bytes()
    # PNG signature + IEND trailer
    return raw.startswith(b"\x89PNG\r\n\x1a\n") and b"IEND" in raw[-32:]


class ProgressLogger:
    """Append-only flushed JSONL progress logger for resumable experiments."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, stage: str, status: str, **fields: Any) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": stage,
            "status": status,
            **get_process_memory_and_threads(),
            **fields,
        }
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
        return entry


def load_or_solve_shell_eigenmodes(
    geom: ShellGeometryParams,
    cache_dir: str | Path,
    f_max_hz: float = 21600.0,
    min_elastic_freq_hz: float = 10.0,
    min_transverse_ke_fraction: float = 0.05,
    n_grid: int = 256,
    max_n: int = 100,
    progress: Optional[ProgressLogger] = None,
) -> tuple[ShellEigenResult, bool, float]:
    """Load validated cached FEM eigenmodes or solve and atomically cache them.

    Returns (ShellEigenResult, cache_hit: bool, elapsed_s: float).
    """
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    key_payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "geom": asdict(geom),
        "f_max_hz": float(f_max_hz),
        "min_elastic_freq_hz": float(min_elastic_freq_hz),
        "min_transverse_ke_fraction": float(min_transverse_ke_fraction),
        "n_grid": int(n_grid),
        "max_n": int(max_n),
    }
    cfg_hash = compute_config_hash(key_payload)
    stem = f"{geom.profile_type}_ne{geom.num_elements}_{cfg_hash[:12]}"
    npz_path = cache_root / f"{stem}.npz"
    meta_path = cache_root / f"{stem}.meta.json"

    t0 = time.perf_counter()

    # Try validated cache hit
    if npz_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("config_hash") == cfg_hash
                and meta.get("schema") == CACHE_SCHEMA_VERSION
            ):
                with np.load(npz_path) as data:
                    freqs = data["frequencies_hz"]
                    if freqs.ndim == 1 and freqs.size > 0 and np.all(np.isfinite(freqs)):
                        meridian = ShellMeridian(
                            r=data["mer_r"],
                            z=data["mer_z"],
                            s=data["mer_s"],
                            phi=data["mer_phi"],
                            kappa_s=data["mer_kappa_s"],
                            kappa_theta=data["mer_kappa_theta"],
                            dkappa_s_ds=data["mer_dkappa_s_ds"],
                            dkappa_theta_ds=data["mer_dkappa_theta_ds"],
                            thickness=data["mer_thickness"],
                            mass_kg=float(meta["shell_metadata"]["shell_mass_kg"]),
                        )
                        res = ShellEigenResult(
                            frequencies_hz=freqs,
                            nodal_diameters=data["nodal_diameters"],
                            nodal_circles=data["nodal_circles"],
                            normal_shapes=data["normal_shapes"],
                            meridional_shapes=data["meridional_shapes"],
                            circumferential_shapes=data["circumferential_shapes"],
                            transverse_energy_fraction=data["transverse_energy_fraction"],
                            bending_energy_fraction=data["bending_energy_fraction"],
                            mount_energy_fraction=data["mount_energy_fraction"],
                            residuals=data["residuals"],
                            meridian=meridian,
                            radial_grid_norm=data["radial_grid_norm"],
                            metadata=dict(meta["shell_metadata"]),
                        )
                        elapsed = time.perf_counter() - t0
                        if progress:
                            progress.log(
                                f"fem_cache:{stem}",
                                "cache_hit",
                                elapsed_s=round(elapsed, 4),
                                config_hash=cfg_hash[:12],
                                unique_modes=int(freqs.size),
                            )
                        return res, True, elapsed
        except Exception as exc:
            # Corrupted or incomplete cache detected — remove and recompute cleanly
            if progress:
                progress.log(
                    f"fem_cache:{stem}",
                    "corrupt_cache_discarded",
                    error=str(exc),
                )
            for p in (npz_path, meta_path):
                if p.exists():
                    p.unlink()

    # Cache miss: compute with exact Sanders-Koiter FEM and atomically persist
    if progress:
        progress.log(
            f"fem_solve:{stem}",
            "started",
            profile=geom.profile_type,
            num_elements=geom.num_elements,
            f_max_hz=f_max_hz,
        )

    res = solve_axisymmetric_shell_eigenmodes(
        geom=geom,
        f_max_hz=f_max_hz,
        min_elastic_freq_hz=min_elastic_freq_hz,
        min_transverse_ke_fraction=min_transverse_ke_fraction,
        n_grid=n_grid,
        max_n=max_n,
    )
    elapsed = time.perf_counter() - t0

    atomic_write_npz(
        npz_path,
        frequencies_hz=res.frequencies_hz,
        nodal_diameters=res.nodal_diameters,
        nodal_circles=res.nodal_circles,
        normal_shapes=res.normal_shapes,
        meridional_shapes=res.meridional_shapes,
        circumferential_shapes=res.circumferential_shapes,
        transverse_energy_fraction=res.transverse_energy_fraction,
        bending_energy_fraction=res.bending_energy_fraction,
        mount_energy_fraction=res.mount_energy_fraction,
        residuals=res.residuals,
        radial_grid_norm=res.radial_grid_norm,
        mer_r=res.meridian.r,
        mer_z=res.meridian.z,
        mer_s=res.meridian.s,
        mer_phi=res.meridian.phi,
        mer_kappa_s=res.meridian.kappa_s,
        mer_kappa_theta=res.meridian.kappa_theta,
        mer_dkappa_s_ds=res.meridian.dkappa_s_ds,
        mer_dkappa_theta_ds=res.meridian.dkappa_theta_ds,
        mer_thickness=res.meridian.thickness,
    )
    atomic_write_json(
        meta_path,
        {
            "schema": CACHE_SCHEMA_VERSION,
            "config_hash": cfg_hash,
            "key_payload": key_payload,
            "solve_time_s": elapsed,
            "shell_metadata": res.metadata,
        },
    )

    if progress:
        progress.log(
            f"fem_solve:{stem}",
            "completed_and_cached",
            elapsed_s=round(elapsed, 3),
            config_hash=cfg_hash[:12],
            unique_modes=int(res.frequencies_hz.size),
            max_residual=res.metadata.get("max_residual"),
        )
    return res, False, elapsed
