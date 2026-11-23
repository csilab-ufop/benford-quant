"""Load the optional BenQ CUDA operators.

Precompiled wheels expose ``benford_quant._C``. Source-only wheels retain the
CUDA sources and compile them once, on demand, through PyTorch's extension
cache. Importing :mod:`benford_quant` never triggers a compilation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import os
from pathlib import Path
from typing import Optional

import torch


SOURCE_NAMES = (
    "benq_ops.cpp",
    "dequantize_groupwise_w4.cu",
    "dequantize_legacy_w4.cu",
    "linear_groupwise_w4.cu",
    "linear_legacy_w4.cu",
)


class BenqCudaExtensionError(RuntimeError):
    """Raised when the optional BenQ CUDA backend cannot be loaded."""


@dataclass(frozen=True)
class CudaExtensionStatus:
    """Result of a non-compiling CUDA backend availability check."""

    available: bool
    backend: str
    reason: str
    torch_cuda_version: Optional[str]
    cuda_home: Optional[str]
    sources_present: bool


def _enabled(environment_name: str, *, default: bool) -> bool:
    value = os.environ.get(environment_name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _source_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "csrc"


def _source_paths() -> tuple[Path, ...]:
    source_dir = _source_dir()
    return tuple(source_dir / name for name in SOURCE_NAMES)


def _prebuilt_extension_present() -> bool:
    try:
        return importlib.util.find_spec("benford_quant._C") is not None
    except (ImportError, AttributeError, ValueError):
        return False


@lru_cache(maxsize=1)
def cuda_extension_status() -> CudaExtensionStatus:
    """Inspect CUDA backend prerequisites without compiling the extension."""

    source_paths = _source_paths()
    sources_present = all(path.is_file() for path in source_paths)
    torch_cuda_version = torch.version.cuda

    if not _enabled("BENQ_ENABLE_CUDA", default=True):
        return CudaExtensionStatus(
            False,
            "disabled",
            "CUDA kernels were disabled by BENQ_ENABLE_CUDA=0.",
            torch_cuda_version,
            None,
            sources_present,
        )

    if torch_cuda_version is None:
        return CudaExtensionStatus(
            False,
            "unavailable",
            "The installed PyTorch build has no CUDA support.",
            None,
            None,
            sources_present,
        )

    if not torch.cuda.is_available():
        return CudaExtensionStatus(
            False,
            "unavailable",
            "PyTorch cannot access an NVIDIA CUDA device.",
            torch_cuda_version,
            None,
            sources_present,
        )

    if _prebuilt_extension_present():
        return CudaExtensionStatus(
            True,
            "precompiled",
            "A precompiled benford_quant._C extension is installed.",
            torch_cuda_version,
            None,
            sources_present,
        )

    if not _enabled("BENQ_CUDA_JIT", default=True):
        return CudaExtensionStatus(
            False,
            "unavailable",
            "No precompiled extension is installed and BENQ_CUDA_JIT=0.",
            torch_cuda_version,
            None,
            sources_present,
        )

    if not sources_present:
        missing = ", ".join(path.name for path in source_paths if not path.is_file())
        return CudaExtensionStatus(
            False,
            "unavailable",
            f"The installed package is missing CUDA sources: {missing}.",
            torch_cuda_version,
            None,
            False,
        )

    # Import lazily so ordinary CPU-only imports do not initialize the C++
    # extension machinery.
    from torch.utils.cpp_extension import CUDA_HOME

    cuda_home = str(CUDA_HOME) if CUDA_HOME is not None else None
    if CUDA_HOME is None:
        return CudaExtensionStatus(
            False,
            "unavailable",
            "CUDA toolkit/NVCC was not found. Set CUDA_HOME or install a "
            "precompiled Benford-Quant wheel.",
            torch_cuda_version,
            None,
            True,
        )

    nvcc_names = ("nvcc.exe",) if os.name == "nt" else ("nvcc",)
    if not any((Path(CUDA_HOME) / "bin" / name).is_file() for name in nvcc_names):
        return CudaExtensionStatus(
            False,
            "unavailable",
            f"CUDA_HOME={CUDA_HOME} does not contain the NVCC compiler.",
            torch_cuda_version,
            cuda_home,
            True,
        )

    return CudaExtensionStatus(
        True,
        "jit",
        "CUDA sources will be compiled and cached on first use.",
        torch_cuda_version,
        cuda_home,
        True,
    )


def cuda_extension_available() -> bool:
    """Return whether the optimized CUDA path can be used in this process."""

    return cuda_extension_status().available


def _jit_extension_name(source_paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    # Avoid reusing a binary produced against a different PyTorch/CUDA ABI
    # from the persistent extension cache.
    digest.update(torch.__version__.encode("utf-8"))
    digest.update(str(torch.version.cuda).encode("utf-8"))
    cxx11_abi = getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", "unknown")
    digest.update(str(cxx11_abi).encode("utf-8"))
    digest.update(b"cxx=-O3;nvcc=-O3")
    for path in source_paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return f"benq_cuda_ops_{digest.hexdigest()[:12]}"


@lru_cache(maxsize=1)
def load_benq_cuda_extension() -> str:
    """Load the BenQ operators and return ``precompiled`` or ``jit``.

    Raises:
        BenqCudaExtensionError: if neither a compatible precompiled extension
            nor a working local CUDA toolchain is available.
    """

    status = cuda_extension_status()
    if not status.available:
        raise BenqCudaExtensionError(
            f"BenQ CUDA extension is unavailable: {status.reason} "
            "The PyTorch dequantizer remains available as a fallback."
        )

    if status.backend == "precompiled":
        try:
            importlib.import_module("benford_quant._C")
        except (ImportError, OSError) as error:
            raise BenqCudaExtensionError(
                "The precompiled BenQ CUDA extension could not be imported. "
                "Its PyTorch/CUDA ABI may not match this environment."
            ) from error
        return "precompiled"

    source_paths = _source_paths()
    try:
        from torch.utils.cpp_extension import load

        load(
            name=_jit_extension_name(source_paths),
            sources=[str(path) for path in source_paths],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            extra_include_paths=[str(_source_dir())],
            with_cuda=True,
            verbose=_enabled("BENQ_CUDA_VERBOSE", default=False),
        )
    except Exception as error:
        raise BenqCudaExtensionError(
            "Failed to JIT-compile the BenQ CUDA extension. Check that "
            "CUDA_HOME points to a toolkit compatible with the installed "
            "PyTorch build. Set BENQ_CUDA_VERBOSE=1 for compiler output."
        ) from error
    return "jit"


def clear_cuda_extension_cache() -> None:
    """Clear Python-side availability caches (primarily for diagnostics)."""

    cuda_extension_status.cache_clear()
    load_benq_cuda_extension.cache_clear()
