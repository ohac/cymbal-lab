"""Runtime resource guard: strict single-thread BLAS/OMP limits and diagnostics.

Must be imported and invoked BEFORE importing numpy or scipy in any script.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def enforce_single_thread_blas(force: bool = False) -> dict[str, str]:
    """Set all BLAS/OpenMP thread environment variables to '1'.

    Call before importing numpy/scipy so OpenBLAS/MKL/OMP initialize single-threaded.
    """
    applied: dict[str, str] = {}
    for var in THREAD_ENV_VARS:
        if force or var not in os.environ:
            os.environ[var] = "1"
        applied[var] = os.environ[var]
    return applied


def get_process_memory_and_threads() -> dict[str, Any]:
    """Read current RSS, peak RSS (VmHWM), and OS thread count from /proc/self/status."""
    info: dict[str, Any] = {
        "os_threads": None,
        "rss_mb": None,
        "peak_rss_mb": None,
    }
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return info
    for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("Threads:"):
            info["os_threads"] = int(line.split()[1])
        elif line.startswith("VmRSS:"):
            info["rss_mb"] = round(int(line.split()[1]) / 1024.0, 2)
        elif line.startswith("VmHWM:"):
            info["peak_rss_mb"] = round(int(line.split()[1]) / 1024.0, 2)
    return info


def inspect_blas_runtime() -> dict[str, Any]:
    """Inspect active BLAS backend and threadpool counts (via threadpoolctl / OpenBLAS / /proc)."""
    env_state = {var: os.environ.get(var) for var in THREAD_ENV_VARS}
    proc_info = get_process_memory_and_threads()

    pools: list[dict[str, Any]] = []
    used_threadpoolctl = False
    try:
        import threadpoolctl  # type: ignore

        used_threadpoolctl = True
        for pool in threadpoolctl.threadpool_info():
            pools.append(
                {
                    "user_api": pool.get("user_api"),
                    "internal_api": pool.get("internal_api"),
                    "prefix": pool.get("prefix"),
                    "num_threads": pool.get("num_threads"),
                    "filepath": pool.get("filepath"),
                }
            )
    except ImportError:
        pass

    # Also query numpy BLAS build config if available
    blas_name = None
    try:
        import numpy as np

        cfg = np.show_config(mode="dicts")
        blas_cfg = cfg.get("Build Dependencies", {}).get("blas", {})
        blas_name = blas_cfg.get("name")
    except Exception:
        pass

    # Fallback direct OpenBLAS query if threadpoolctl wasn't installed
    openblas_threads = None
    if not used_threadpoolctl:
        try:
            import ctypes
            import ctypes.util

            # Inspect loaded shared libraries in /proc/self/maps for libopenblas
            maps_txt = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
            lib_path = None
            for line in maps_txt.splitlines():
                if "libopenblas" in line and ".so" in line:
                    parts = line.split()
                    if len(parts) >= 6:
                        lib_path = parts[-1]
                        break
            if lib_path:
                lib = ctypes.CDLL(lib_path)
                if hasattr(lib, "openblas_get_num_threads"):
                    lib.openblas_get_num_threads.restype = ctypes.c_int
                    openblas_threads = int(lib.openblas_get_num_threads())
        except Exception:
            pass

    return {
        "env": env_state,
        "blas_build_name": blas_name,
        "used_threadpoolctl": used_threadpoolctl,
        "threadpools": pools,
        "openblas_direct_num_threads": openblas_threads,
        **proc_info,
    }
