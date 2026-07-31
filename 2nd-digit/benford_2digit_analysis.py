"""
Generalized Benford's law analysis for the first two significant digits
of the weights of a HuggingFace model.

Usage:
    python benford_2digit_analysis.py --model bigscience/bloom-1b1
    python benford_2digit_analysis.py --model meta-llama/Llama-3.2-1B --output llama_2digit.json
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import chisquare
from transformers import AutoModelForCausalLM


TWO_DIGIT_KEYS = [str(d) for d in range(10, 100)]


def benford_two_digit_dist() -> dict[str, float]:
    return {str(d): math.log10(1.0 + 1.0 / d) for d in range(10, 100)}


def extract_two_digits(tensor: torch.Tensor) -> np.ndarray:
    """Return the first two significant digits (10..99) of each value."""
    arr = tensor.detach().to(torch.float64).cpu().numpy().ravel()
    arr = np.abs(arr)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    exp = np.floor(np.log10(arr))
    leading = np.floor(arr / np.power(10.0, exp - 1)).astype(np.int64)
    # Guard against floating-point edge cases (e.g. 9.9999... -> 100).
    leading = np.clip(leading, 10, 99)
    return leading


def analyze_tensor(tensor: torch.Tensor, benford: dict[str, float]) -> dict | None:
    digits = extract_two_digits(tensor)
    total = int(digits.size)
    if total == 0:
        return None

    counts = np.bincount(digits, minlength=100)[10:100]
    observed_probs = counts / total
    benford_probs = np.array([benford[k] for k in TWO_DIGIT_KEYS])

    abs_dev = np.abs(observed_probs - benford_probs)
    expected_counts = benford_probs * total
    # chisquare requires identical sums; rescale to avoid numerical warnings.
    expected_counts = expected_counts * (counts.sum() / expected_counts.sum())
    chi2_stat, p_value = chisquare(f_obs=counts, f_exp=expected_counts)

    return {
        "observed_dist": {k: float(v) for k, v in zip(TWO_DIGIT_KEYS, observed_probs)},
        "benford_dist": {k: float(v) for k, v in zip(TWO_DIGIT_KEYS, benford_probs)},
        "mean_absolute_deviation": float(abs_dev.mean()),
        "std_absolute_deviation": float(abs_dev.std()),
        "max_absolute_deviation": float(abs_dev.max()),
        "min_absolute_deviation": float(abs_dev.min()),
        "digit_deviation_sum": float(abs_dev.sum()),
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_value),
        "total_count": total,
    }


def aggregate(per_layer: dict[str, dict], benford: dict[str, float]) -> dict:
    total = sum(layer["total_count"] for layer in per_layer.values())
    if total == 0:
        return {}
    weighted_obs = np.zeros(90, dtype=np.float64)
    for layer in per_layer.values():
        w = layer["total_count"] / total
        weighted_obs += w * np.array([layer["observed_dist"][k] for k in TWO_DIGIT_KEYS])
    benford_probs = np.array([benford[k] for k in TWO_DIGIT_KEYS])
    abs_dev = np.abs(weighted_obs - benford_probs)
    return {
        "observed_dist": {k: float(v) for k, v in zip(TWO_DIGIT_KEYS, weighted_obs)},
        "benford_dist": {k: float(v) for k, v in zip(TWO_DIGIT_KEYS, benford_probs)},
        "mean_absolute_deviation": float(abs_dev.mean()),
        "std_absolute_deviation": float(abs_dev.std()),
        "max_absolute_deviation": float(abs_dev.max()),
        "min_absolute_deviation": float(abs_dev.min()),
        "digit_deviation_sum": float(abs_dev.sum()),
        "total_count": int(total),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bigscience/bloom-1b1",
                        help="Model ID on the HuggingFace Hub.")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: <model>_benford_2digit_stats.json).")
    parser.add_argument("--dtype", default="float32",
                        choices=["float32", "float16", "bfloat16"],
                        help="dtype used when loading the model.")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }

    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    benford = benford_two_digit_dist()
    per_layer: dict[str, dict] = {}

    with torch.no_grad():
        for name, param in model.named_parameters():
            stats = analyze_tensor(param, benford)
            if stats is None:
                print(f"  skipped (empty): {name}")
                continue
            per_layer[name] = stats
            print(f"  {name}: n={stats['total_count']} MAD={stats['mean_absolute_deviation']:.4g}")

    result = {
        "model": args.model,
        "dtype": args.dtype,
        "weights": {
            "per_layer_analysis": per_layer,
            "aggregate": aggregate(per_layer, benford),
        },
    }

    if args.output is None:
        safe = args.model.replace("/", "_")
        out_path = Path(f"{safe}_benford_2digit_stats.json")
    else:
        out_path = Path(args.output)

    out_path.write_text(json.dumps(result, indent=4), encoding="utf-8")
    print(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
