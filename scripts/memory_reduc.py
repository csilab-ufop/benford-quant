"""
Memory reduction report.

Loads each model listed in the YAML config, quantizes it with BenQ using both
the `legacy` and `groupwise` logics, and prints a table comparing:
    - original model weight (MB)
    - quantized model weight (MB)
    - embedding matrix weight (MB)   (input + output embeddings; tied weights
                                     counted only once)
    - overall saving ratio (x)

The embedding column is reported separately because input/output embedding
matrices are NOT quantized by `apply_quantization` and tend to dominate the
quantized footprint, especially on smaller models. Knowing the embedding size
makes it possible to reason about the achievable bound for weight-only
quantization.
"""

import argparse
import gc
import json
import logging
import os
import sys
from typing import Any, Dict, Iterable, List, Set, Tuple

import torch

# Allow running from the repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from benford_quant.utils import load_config, setup_logging
from benford_quant.models.wrapper import QuantizedLinear, apply_quantization

try:
    from transformers import AutoModelForCausalLM
except ImportError:
    print("Please install the required libraries: pip install -r requirements.txt")
    sys.exit(1)


# ----------------------------------------------------------------------------
# Memory measurement helpers
# ----------------------------------------------------------------------------

def _tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def measure_original_bytes(model: torch.nn.Module) -> int:
    """Sum of all parameter bytes in the model, deduplicating tied weights."""
    seen: Set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += _tensor_bytes(p)
    return total


def measure_quantized_bytes(model: torch.nn.Module) -> int:
    """Bytes of the model after `apply_quantization` ran on it.

    For each `QuantizedLinear` we use its precomputed `quantized_nbytes` (which
    already accounts for packed weights + scales/ranges) plus the bias bytes.
    Every other module contributes its own parameters (recurse=False so we do
    not double-count). Tied parameters are deduplicated by `id`.
    """
    seen: Set[int] = set()
    total = 0
    for module in model.modules():
        if isinstance(module, QuantizedLinear):
            total += int(module.quantized_nbytes)
            bias = getattr(module, 'bias', None)
            if isinstance(bias, torch.Tensor) and id(bias) not in seen:
                seen.add(id(bias))
                total += _tensor_bytes(bias)
            continue

        for _, p in module.named_parameters(recurse=False):
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += _tensor_bytes(p)
    return total


def measure_embedding_bytes(model: torch.nn.Module) -> Tuple[int, List[str]]:
    """Bytes used by the input/output embedding matrices.

    Most HF causal LMs expose them as `get_input_embeddings()` (typically
    `model.embed_tokens`) and `get_output_embeddings()` (typically `lm_head`).
    When the model ties the input/output embeddings, the two share the same
    weight tensor and we count it only once.
    """
    seen: Set[int] = set()
    total = 0
    names: List[str] = []

    candidates: List[Tuple[str, Any]] = []
    try:
        candidates.append(("input_embeddings", model.get_input_embeddings()))
    except (AttributeError, NotImplementedError):
        pass
    try:
        candidates.append(("output_embeddings", model.get_output_embeddings()))
    except (AttributeError, NotImplementedError):
        pass

    for label, emb in candidates:
        if emb is None:
            continue
        weight = getattr(emb, 'weight', None)
        if not isinstance(weight, torch.Tensor):
            continue
        if id(weight) in seen:
            continue
        seen.add(id(weight))
        total += _tensor_bytes(weight)
        names.append(f"{label} [{type(emb).__name__}]")
    return total, names


# ----------------------------------------------------------------------------
# Per-(model, logic) measurement
# ----------------------------------------------------------------------------

def _bytes_to_mb(n: int) -> float:
    return n / (1024 ** 2)


def measure_one(
    model_name: str,
    benford_logic: str,
    quant_cfg: Dict[str, Any],
    trust_remote_code: bool,
    logger: logging.Logger,
) -> Dict[str, Any]:
    logger.info("Loading model '%s' for benford_logic='%s'...", model_name, benford_logic)
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.float32,
        device_map='auto',
    )

    original_bytes = measure_original_bytes(base)
    embedding_bytes, embedding_names = measure_embedding_bytes(base)

    full_cfg = {
        'quantization': {
            **quant_cfg,
            'method': 'benford-quant',
            'benford_logic': benford_logic,
            'target': 'weights',
        }
    }

    apply_quantization(base, full_cfg)
    quantized_bytes = measure_quantized_bytes(base)

    row = {
        'model': model_name,
        'benford_logic': benford_logic,
        'original_bytes': original_bytes,
        'quantized_bytes': quantized_bytes,
        'embedding_bytes': embedding_bytes,
        'original_MB': _bytes_to_mb(original_bytes),
        'quantized_MB': _bytes_to_mb(quantized_bytes),
        'embedding_MB': _bytes_to_mb(embedding_bytes),
        'saving_x': (original_bytes / quantized_bytes) if quantized_bytes > 0 else float('inf'),
        'embedding_modules': embedding_names,
    }

    del base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row


# ----------------------------------------------------------------------------
# Table rendering
# ----------------------------------------------------------------------------

def render_table(rows: Iterable[Dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Logic",
        "Original (MB)",
        "Quantized (MB)",
        "Embedding (MB)",
        "Saving (x)",
    ]

    def cell(row: Dict[str, Any]) -> List[str]:
        return [
            str(row['model']),
            str(row['benford_logic']),
            f"{row['original_MB']:.2f}",
            f"{row['quantized_MB']:.2f}",
            f"{row['embedding_MB']:.2f}",
            f"{row['saving_x']:.2f}",
        ]

    data = [cell(r) for r in rows]
    if data:
        widths = [
            max(len(headers[i]), *(len(r[i]) for r in data))
            for i in range(len(headers))
        ]
    else:
        widths = [len(h) for h in headers]

    sep_inner = "+".join("-" * (w + 2) for w in widths)
    sep = f"+{sep_inner}+"
    header_line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"

    lines = [sep, header_line, sep]
    for row in data:
        lines.append("| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |")
    lines.append(sep)
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantize a list of models with BenQ (legacy + groupwise) and "
                    "report memory reduction.")
    parser.add_argument('--config_path', type=str, required=True,
                        help='Path to the YAML configuration file.')
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Starting memory reduction script...")

    config = load_config(args.config_path)

    models_cfg = config.get('models')
    if not models_cfg:
        raise ValueError("Config must contain a 'models' list (HF model names).")

    if isinstance(models_cfg, str):
        models_cfg = [models_cfg]

    # Accept either ["name", ...] or [{"name": "...", "trust_remote_code": true}, ...]
    model_entries: List[Tuple[str, bool]] = []
    for entry in models_cfg:
        if isinstance(entry, str):
            model_entries.append((entry, True))
        elif isinstance(entry, dict):
            model_entries.append((entry['name'], bool(entry.get('trust_remote_code', True))))
        else:
            raise ValueError(f"Unsupported entry in 'models': {entry!r}")

    benford_logics: List[str] = list(
        config.get('benford_logics', ['legacy', 'groupwise'])
    )

    # Quantizer args (shared across logics). 'method', 'benford_logic' and 'target'
    # are forced by this script.
    quant_cfg = dict(config.get('quantization', {}))
    for forced in ('method', 'benford_logic', 'target'):
        quant_cfg.pop(forced, None)
    quant_cfg.setdefault('weight_bits', 4)
    quant_cfg.setdefault('group_size', 64)
    quant_cfg.setdefault('level_distribution', 'log-uniform')
    quant_cfg.setdefault('calibrate', True)
    quant_cfg.setdefault('calibration_method', 'percentile')
    quant_cfg.setdefault('calibration_value', 0.999)

    rows: List[Dict[str, Any]] = []
    for model_name, trust_remote_code in model_entries:
        for logic in benford_logics:
            logger.info("=" * 60)
            logger.info("Measuring %s | logic=%s", model_name, logic)
            try:
                row = measure_one(
                    model_name=model_name,
                    benford_logic=logic,
                    quant_cfg=quant_cfg,
                    trust_remote_code=trust_remote_code,
                    logger=logger,
                )
            except Exception as exc:
                logger.exception("Failed to measure %s (%s): %s", model_name, logic, exc)
                rows.append({
                    'model': model_name,
                    'benford_logic': logic,
                    'original_MB': 0.0,
                    'quantized_MB': 0.0,
                    'embedding_MB': 0.0,
                    'saving_x': 0.0,
                    'error': str(exc),
                })
                continue
            rows.append(row)
            logger.info(
                "Done %s/%s: orig=%.2fMB, quant=%.2fMB, emb=%.2fMB, saving=%.2fx",
                model_name, logic,
                row['original_MB'], row['quantized_MB'],
                row['embedding_MB'], row['saving_x'],
            )

    table = render_table(rows)
    print()
    print(table)
    print()

    output_path = config.get('output_file')
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        payload = {
            'quantization': quant_cfg,
            'benford_logics': benford_logics,
            'results': rows,
        }
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=4, default=str)
        logger.info("Saved results to %s", output_path)

    logger.info("Memory reduction script finished.")


if __name__ == "__main__":
    main()
