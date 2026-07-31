# Benford’s Law as a Distributional Prior for Post-Training Quantization of Large Language Models

## Abstract

Post-training quantization (PTQ) is a practical way to reduce the memory footprint of large language models, but low-bit quantization is sensitive to mismatches between the quantization codebook and the empirical weight/activation distributions. We revisit Benford-like leading-digit statistics as a lightweight diagnostic of scale-broad behavior in transformer tensors. Across several model families, we observe a consistent functional dichotomy: transformational nn.Linear weights tend to be Benford-like, whereas LayerNorm parameters systematically deviate. Motivated by this observation, we propose BenQ, a data-free PTQ codebook that uses a simple log-spaced grid as a proxy for scale-broad distributions and applies it selectively to transformational layers while keeping stability-critical parameters in higher precision. In 4-bit group-wise PTQ, BenQ consistently improves over uniform RTN and trades wins with NF4 across architectures and tasks, while remaining substantially simpler than optimization-based methods. We additionally report dynamic activation quantization as an exploratory stress test: the results show that log-spaced grids can reduce RTN failures in some families, but also reveal that outlier handling remains essential for reliable low-bit activation PTQ.

## Project Structure

*   `/benford_quant`: Core source code for the library.
*   `/configs`: YAML configuration files to replicate experiments.
*   `/scripts`: High-level scripts to run analyses and benchmarks.

## Installation

1.  Unzip the project file
    
2.  Install the dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Install the package in editable mode:
    ```bash
    pip install -e .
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
