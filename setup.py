"""Build configuration for the benford-quant Python package.

The default wheel is Python-only and carries the CUDA/C++ sources used by the
runtime JIT loader. Release jobs can set ``BENQ_BUILD_CUDA=1`` to build the
same sources into ``benford_quant._C`` ahead of time.
"""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent
CSRC = Path("benford_quant") / "csrc"
CUDA_SOURCES = [
    CSRC / "benq_ops.cpp",
    CSRC / "dequantize_groupwise_w4.cu",
    CSRC / "dequantize_legacy_w4.cu",
    CSRC / "linear_groupwise_w4.cu",
    CSRC / "linear_legacy_w4.cu",
]


def read_version() -> str:
    namespace: dict[str, str] = {}
    version_file = ROOT / "benford_quant" / "_version.py"
    exec(version_file.read_text(encoding="utf-8"), namespace)
    return namespace["__version__"]


def optional_cuda_extension():
    """Return build arguments for an opt-in, precompiled CUDA wheel."""

    if os.environ.get("BENQ_BUILD_CUDA") != "1":
        return [], {}

    try:
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    except ImportError as error:
        raise RuntimeError(
            "BENQ_BUILD_CUDA=1 requires PyTorch in the build environment. "
            "Install PyTorch first and build with --no-build-isolation."
        ) from error

    missing_sources = [
        str(path) for path in CUDA_SOURCES if not (ROOT / path).is_file()
    ]
    if missing_sources:
        raise RuntimeError(
            "Cannot build the BenQ CUDA extension; missing sources: "
            + ", ".join(missing_sources)
        )

    extension = CUDAExtension(
        name="benford_quant._C",
        sources=[path.as_posix() for path in CUDA_SOURCES],
        include_dirs=[CSRC.as_posix()],
        extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
    )
    command_classes = {
        "build_ext": BuildExtension.with_options(no_python_abi_suffix=True),
    }
    return [extension], command_classes


ext_modules, cmdclass = optional_cuda_extension()

setup(
    name="benford-quant",
    version=read_version(),
    author=(
        "Arthur Negrão, Pedro Silva, Vander L. S. Freitas, "
        "Gladston Moreira, Eduardo Luz"
    ),
    description=(
        "Benford-inspired post-training quantization with optimized CUDA "
        "dequantization and fused linear kernels"
    ),
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/csilab-ufop/benford-quant",
    project_urls={
        "Paper": "https://openreview.net/forum?id=YiLcQY4Nje",
        "Source": "https://github.com/csilab-ufop/benford-quant",
        "Issues": "https://github.com/csilab-ufop/benford-quant/issues",
    },
    packages=find_packages(exclude=("tests", "tests.*", "benchmarks")),
    include_package_data=True,
    package_data={
        "benford_quant": ["csrc/*.cpp", "csrc/*.cu", "csrc/*.h"],
    },
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "pyyaml",
        "torch>=2.0",
    ],
    extras_require={
        "analysis": [
            "accelerate",
            "datasets",
            "matplotlib",
            "scipy",
            "seaborn",
            "tqdm",
            "transformers",
        ],
        "dev": [
            "build",
            "pytest",
            "twine",
        ],
    },
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    zip_safe=False,
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Programming Language :: C++",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
