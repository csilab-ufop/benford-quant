# Benford’s Law as a Distributional Prior for Post-Training Quantization of Large Language Models

## Abstract

Post-training quantization (PTQ) is a practical way to reduce the memory footprint of large language models, but low-bit quantization is sensitive to mismatches between the quantization codebook and the empirical weight/activation distributions. We revisit Benford-like leading-digit statistics as a lightweight diagnostic of scale-broad behavior in transformer tensors. Across several model families, we observe a consistent functional dichotomy: transformational nn.Linear weights tend to be Benford-like, whereas LayerNorm parameters systematically deviate. Motivated by this observation, we propose BenQ, a data-free PTQ codebook that uses a simple log-spaced grid as a proxy for scale-broad distributions and applies it selectively to transformational layers while keeping stability-critical parameters in higher precision. In 4-bit group-wise PTQ, BenQ consistently improves over uniform RTN and trades wins with NF4 across architectures and tasks, while remaining substantially simpler than optimization-based methods. We additionally report dynamic activation quantization as an exploratory stress test: the results show that log-spaced grids can reduce RTN failures in some families, but also reveal that outlier handling remains essential for reliable low-bit activation PTQ.

## Project Structure

*   `/benford_quant`: Core source code for the library.
*   `/configs`: YAML configuration files to replicate experiments.
*   `/scripts`: High-level scripts to run analyses and benchmarks.

## Installation

Install the library and its minimal runtime dependencies with:

```bash
pip install benford-quant
```

Until a release is published to PyPI, install it directly from the repository:

```bash
pip install "git+https://github.com/csilab-ufop/benford-quant.git"
```

The experiment and plotting dependencies are optional:

```bash
pip install "benford-quant[analysis]"
```

For local development, use `pip install -e ".[analysis,dev]"`.

### CUDA acceleration

Benford-Quant includes the CUDA/C++ sources for four W4 operators:

- Legacy BenQ dequantization;
- BenQ-GA (groupwise) dequantization;
- Legacy BenQ fused FP16 linear/GEMV;
- BenQ-GA fused FP16 GEMV.

The default package is portable across PyTorch/CUDA versions. On the first
CUDA operator call, it compiles the extension with PyTorch and stores the
result in PyTorch's extension cache. This mode requires:

- an NVIDIA GPU and driver;
- a CUDA-enabled PyTorch installation;
- a local CUDA toolkit with NVCC (`CUDA_HOME` must point to it);
- a host C++ compiler and, preferably, Ninja.

Compilation does not occur during `import benford_quant`. If a compatible
precompiled extension is installed it is preferred automatically; otherwise
the JIT extension is used. `QuantizedLinear` falls back to the original
PyTorch dequantizer when the CUDA backend prerequisites are unavailable.

To produce a platform-specific wheel with the CUDA extension already built:

```bash
pip install torch
BENQ_BUILD_CUDA=1 pip wheel . --no-build-isolation --no-deps -w dist
```

That wheel is tied to the Python, PyTorch, CUDA and platform ABI used to build
it, so releases of precompiled wheels need an explicit compatibility matrix.

Useful environment variables:

- `BENQ_ENABLE_CUDA=0`: force the PyTorch fallback;
- `BENQ_CUDA_JIT=0`: accept only a precompiled extension;
- `BENQ_CUDA_VERBOSE=1`: show JIT compiler output;
- `TORCH_CUDA_ARCH_LIST`: select the GPU architectures compiled by NVCC.

The backend can be inspected without triggering compilation:

```python
from benford_quant.ops import cuda_extension_status

print(cuda_extension_status())
```

## Usage

#### Benford's Law Compliance Analysis
To analyze how well a model's weights and activations follow Benford's Law, use the `run_analysis.py` script. This script now produces a highly detailed, two-level analysis:
1.  **Aggregated Analysis:** A view of the entire model's compliance.
2.  **Per-Layer Analysis:** A granular breakdown of compliance for every individual parameter tensor.

```bash
python scripts/run_analysis.py --config_path configs/analysis_bloom-1b1.yml
```

#### Analysis of weight values

```bash
python scripts/run_value_analysis.py --config_path value_analysis_bloom-1b1.yml
```

#### Quantization Benchmark
To quantize a model using Benford-Quant (or other methods) and evaluate its perplexity, use the `run_quantization.py` script:
```bash
python scripts/run_quantization.py --config_path configs/quant_bloom1b1_benford.yml
```
You can compare different quantization methods by simply changing the `method` field in your configuration YAML file (e.g., from `benford-quant` to `uniform-rtn`).

## How It Works (Brief Explanation)

Benford-Quant leverages the insight that the distribution of parameters in many neural networks is logarithmic. Instead of spacing quantization levels uniformly across the entire range of values, our method creates non-uniform levels. These levels are clustered more densely around values that are predicted to be more common by Benford's Law (e.g., values starting with '1') and more sparsely for less common values (e.g., those starting with '9'). This allocates precision more efficiently, better preserving the model's performance after quantization.

## Paper

Paper was published on [TMLR](https://jmlr.org/tmlr/), and is available at [OpenReview](https://openreview.net/forum?id=YiLcQY4Nje)

## Authors

- Arthur Negrão
- Pedro Silva
- Vander L. S. Freitas
- Gladston Moreira
- Eduardo Luz
