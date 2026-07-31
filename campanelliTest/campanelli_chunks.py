"""
Campanelli (2022) Benford's law tests applied to LLM weights from HuggingFace.

Implements (equation numbers refer to the paper):
  d*       Normalized Euclidean distance (Cho & Gaines 2007)         Eq. 3
  d*_N     Euclidean distance statistic (Morrow 2014)                Eq. 4
  chi2     Pearson chi-squared                                        Eq. 2
  MC       Monte Carlo p-values for d*_N  (small N <= 1000)
  eps-B    epsilon-Benford test for very large N (Campanelli 2022)   Eq. 5-7

Usage:
    python campanelli.py <hf_model_name_or_path> [--eps 0.20] [--layer-analysis]

Example:
    python campanelli.py gpt2
    python campanelli.py meta-llama/Llama-3.2-1B --layer-analysis
"""

import argparse
import sys
import warnings
from collections import defaultdict

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# 1. Benford core
# ---------------------------------------------------------------------------

BENFORD_PROBS = np.array([np.log10(1.0 + 1.0 / d) for d in range(1, 10)])

# Normalization constant D (Eq. 3): Euclidean distance when P = delta_{d=9}
_D = float(np.sqrt(np.sum(BENFORD_PROBS[:8] ** 2) + (BENFORD_PROBS[8] - 1.0) ** 2))


def first_significant_digits(arr: np.ndarray) -> np.ndarray:
    """Return the first significant digit (1-9) for each element."""
    flat = np.asarray(arr, dtype=np.float32).ravel()
    flat = flat[np.isfinite(flat) & (flat != 0.0)]
    flat = np.abs(flat)
    exp = np.floor(np.log10(flat))
    mantissa = flat / np.power(10.0, exp)
    digits = np.floor(mantissa).astype(np.int32)
    return np.clip(digits, 1, 9)


def digit_frequencies(digits: np.ndarray) -> np.ndarray:
    """Observed relative frequency P(d) for d = 1..9, shape (9,)."""
    counts = np.bincount(digits, minlength=10)[1:10].astype(np.float64)
    return counts / counts.sum()


def digit_counts_from_array(arr: np.ndarray) -> np.ndarray:
    """
    Count first significant digits without retaining the full digit array.
    Works in float32 to halve peak memory vs float64.
    Returns int64 array of shape (9,) with counts for digits 1..9.
    """
    flat = np.asarray(arr, dtype=np.float32).ravel()
    flat = flat[np.isfinite(flat) & (flat != 0.0)]
    flat = np.abs(flat)
    exp = np.floor(np.log10(flat))
    mantissa = flat / np.power(10.0, exp)
    digits = np.clip(np.floor(mantissa).astype(np.int32), 1, 9)
    return np.bincount(digits, minlength=10)[1:10].astype(np.int64)


# ---------------------------------------------------------------------------
# 2. Test statistics
# ---------------------------------------------------------------------------

def stat_normalized_euclidean(P_obs: np.ndarray) -> float:
    """d* in [0, 1] (Eq. 3). Size-independent, not a proper test statistic."""
    return float(np.sqrt(np.sum((P_obs - BENFORD_PROBS) ** 2)) / _D)


def stat_euclidean_dN(P_obs: np.ndarray, N: int) -> float:
    """d*_N = sqrt(N * sum((P(d)-P_B(d))^2)) (Eq. 4)."""
    return float(np.sqrt(N * np.sum((P_obs - BENFORD_PROBS) ** 2)))


def stat_chi2(P_obs: np.ndarray, N: int) -> float:
    """chi2 = N * sum((P_B-P)^2 / P_B) (Eq. 2)."""
    return float(N * np.sum((BENFORD_PROBS - P_obs) ** 2 / BENFORD_PROBS))


# ---------------------------------------------------------------------------
# 3. P-values
# ---------------------------------------------------------------------------

def pvalue_chi2(chi2_val: float, df: int = 8) -> float:
    """Chi-squared p-value (conservative for discrete distributions)."""
    return float(stats.chi2.sf(chi2_val, df))


def pvalue_euclidean_mc(
    d_N_obs: float,
    N: int,
    n_sim: int = 50_000,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Monte Carlo p-value for d*_N under H0: Benford.
    Uses multinomial sampling — vectorized for speed.
    Only reliable for N <= 1000; for larger N use the eps-Benford test.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    counts = rng.multinomial(N, BENFORD_PROBS, size=n_sim)   # (n_sim, 9)
    P_sims = counts / N
    d_N_sims = np.sqrt(N * np.sum((P_sims - BENFORD_PROBS) ** 2, axis=1))
    return float(np.mean(d_N_sims >= d_N_obs))


# ---------------------------------------------------------------------------
# 4. Epsilon-Benford test (Section 3, Eq. 7 + Table 4)
#
# theta_N^(eps) = (a + b*N^{-1/2} + c*N^{-1}) * sqrt(N)
#
# For N > 1e5 the statistic d*_N^(eps)/sqrt(N) converges to the asymptotic
# values given by Eqs. 9-14 of the paper.
# ---------------------------------------------------------------------------

# Table 4: {stat: {eps: {range: (a, b, c)}}}
#   range 'lo': 50 <= N <= 1000
#   range 'hi': 1000 < N <= 1e5
_TABLE4 = {
    "mean": {
        0.05: {"lo": (0.0024, 0.8429, 0.1592), "hi": (0.0085, 0.3686,  9.329)},
        0.10: {"lo": (0.0090, 0.7536, 0.5061), "hi": (0.0187, 0.1252, 11.10 )},
        0.15: {"lo": (0.0180, 0.6478, 0.8886), "hi": (0.0285, 0.0568,  9.570)},
        0.20: {"lo": (0.0287, 0.5274, 1.3311), "hi": (0.0382, 0.0327,  7.999)},
        0.25: {"lo": (0.0393, 0.4382, 1.5933), "hi": (0.0478, 0.0189,  6.811)},
    },
    "std": {
        0.05: {"lo": (0.0009, 0.2425, 0.0171), "hi": (0.0025, 0.1275, 2.058)},
        0.10: {"lo": (0.0031, 0.2176, 0.1027), "hi": (0.0055, 0.0648, 2.637)},
        0.15: {"lo": (0.0060, 0.1875, 0.2099), "hi": (0.0085, 0.0375, 2.621)},
        0.20: {"lo": (0.0091, 0.1596, 0.3028), "hi": (0.0114, 0.0259, 2.231)},
        0.25: {"lo": (0.0121, 0.1423, 0.3310), "hi": (0.0145, 0.0095, 2.259)},
    },
    # critical values at CDF levels 0.90, 0.95, 0.99, 0.999
    "q90": {
        0.05: {"lo": (0.0034, 1.1701, 0.1253), "hi": (0.0120, 0.5272, 12.18)},
        0.10: {"lo": (0.0132, 1.0400, 0.6570), "hi": (0.0264, 0.1943, 14.82)},
        0.15: {"lo": (0.0264, 0.8842, 1.2222), "hi": (0.0403, 0.0922, 13.05)},
        0.20: {"lo": (0.0412, 0.7373, 1.7073), "hi": (0.0542, 0.0480, 11.12)},
        0.25: {"lo": (0.0564, 0.6109, 2.0842), "hi": (0.0679, 0.0331,  9.398)},
    },
    "q95": {
        0.05: {"lo": (0.0040, 1.2794, 0.1662), "hi": (0.0130, 0.6121, 12.63)},
        0.10: {"lo": (0.0151, 1.1325, 0.7568), "hi": (0.0286, 0.2607, 15.38)},
        0.15: {"lo": (0.0291, 0.9790, 1.2903), "hi": (0.0437, 0.1328, 14.28)},
        0.20: {"lo": (0.0452, 0.8181, 1.8199), "hi": (0.0588, 0.0742, 12.41)},
        0.25: {"lo": (0.0610, 0.7041, 2.1113), "hi": (0.0737, 0.0497, 10.73)},
    },
    "q99": {
        0.05: {"lo": (0.0048, 1.5143, 0.1805), "hi": (0.0145, 0.8291, 12.52)},
        0.10: {"lo": (0.0180, 1.3483, 0.7872), "hi": (0.0319, 0.4373, 16.38)},
        0.15: {"lo": (0.0335, 1.1962, 1.3040), "hi": (0.0488, 0.2810, 15.84)},
        0.20: {"lo": (0.0520, 1.0014, 2.0509), "hi": (0.0657, 0.2074, 13.80)},
        0.25: {"lo": (0.0688, 0.9084, 2.1364), "hi": (0.0828, 0.0978, 14.68)},
    },
    "q999": {
        0.05: {"lo": (0.0092, 1.685,  0.9586), "hi": (0.0158, 1.1156, 12.73)},
        0.10: {"lo": (0.0189, 1.697,  0.3014), "hi": (0.0342, 0.7717, 14.63)},
        0.15: {"lo": (0.0365, 1.534,  0.7803), "hi": (0.0528, 0.5464, 16.07)},
        0.20: {"lo": (0.0547, 1.370,  1.4935), "hi": (0.0712, 0.4710, 13.99)},
        0.25: {"lo": (0.0770, 1.161,  2.2538), "hi": (0.0902, 0.2273, 18.90)},
    },
}

# Asymptotic linear fits for d*^(eps)/sqrt(N) as N -> inf (Eqs. 9-14)
_ASYMPTOTIC = {
    "mean": (-0.0011, 0.1960),
    "std":  (-0.0004, 0.0596),
    "q90":  (-0.0017, 0.2791),
    "q95":  (-0.0020, 0.3033),
    "q99":  (-0.0024, 0.3410),
    "q999": (-0.0029, 0.3717),
}

_VALID_EPS = [0.05, 0.10, 0.15, 0.20, 0.25]
_ALPHA_TO_QKEY = {0.10: "q90", 0.05: "q95", 0.01: "q99", 0.001: "q999"}


def _fitting_value(stat_key: str, eps: float, N: int) -> float:
    """
    Compute theta_N^(eps) via the fitting formula (Eq. 7) for a tabulated eps,
    or via the asymptotic linear formula (Eqs. 9-14) for N > 1e5.
    """
    if N > 1e5:
        a0, slope = _ASYMPTOTIC[stat_key]
        asymptote = a0 + slope * eps
        return asymptote * np.sqrt(N)

    if eps not in _TABLE4[stat_key]:
        raise ValueError(f"eps must be one of {_VALID_EPS} for N <= 1e5, got {eps}")

    rng_key = "lo" if N <= 1000 else "hi"
    a, b, c = _TABLE4[stat_key][eps][rng_key]
    return (a + b / np.sqrt(N) + c / N) * np.sqrt(N)


def _validate_eps(eps: float, N: int) -> float:
    """
    For N > 1e5 any eps > 0 is valid (asymptotic formula).
    For N <= 1e5 eps must be a tabulated value; snap with a warning otherwise.
    The paper notes the asymptotic fits are unreliable near eps = 0.
    """
    if eps <= 0:
        raise ValueError("eps must be > 0")
    if N > 1e5:
        if eps < 0.01:
            warnings.warn(
                f"eps={eps} is very small; the asymptotic fits (Eqs. 9-14) "
                "are not reliable near eps=0 (Campanelli 2022, Sec. 3).",
                stacklevel=3,
            )
        return eps
    # N <= 1e5: must use Table 4 — snap to nearest tabulated value
    snapped = min(_VALID_EPS, key=lambda v: abs(v - eps))
    if snapped != eps:
        warnings.warn(
            f"eps={eps} not tabulated for N <= 1e5; snapping to eps={snapped}. "
            "Use N > 1e5 for arbitrary eps via asymptotic formula.",
            stacklevel=3,
        )
    return snapped


def epsilon_benford_pvalue_bracket(d_N_obs: float, N: int, eps: float) -> str:
    """
    Bracket the p-value for the eps-Benford null hypothesis.
    For N > 1e5 accepts any eps > 0 (asymptotic formula, Eqs. 11-14).
    For N <= 1e5 eps must be one of [0.05, 0.10, 0.15, 0.20, 0.25] (Table 4).
    """
    eps = _validate_eps(eps, N)
    cv = {
        alpha: _fitting_value(_ALPHA_TO_QKEY[alpha], eps, N)
        for alpha in (0.10, 0.05, 0.01, 0.001)
    }
    if d_N_obs >= cv[0.001]:
        return "< 0.001"
    if d_N_obs >= cv[0.01]:
        return "(0.001, 0.01)"
    if d_N_obs >= cv[0.05]:
        return "(0.01, 0.05)"
    if d_N_obs >= cv[0.10]:
        return "(0.05, 0.10)"
    return "> 0.10"


def epsilon_benford_pvalue_upper(d_N_obs: float, N: int, eps: float) -> float:
    """
    Return the largest alpha at which H0 (eps-Benford) is *not* rejected.
    For N > 1e5 accepts any eps > 0 (asymptotic formula, Eqs. 11-14).
    """
    eps = _validate_eps(eps, N)
    for alpha in (0.001, 0.01, 0.05, 0.10):
        if d_N_obs >= _fitting_value(_ALPHA_TO_QKEY[alpha], eps, N):
            return alpha
    return 1.0


def find_min_eps(d_N_norm: float, alpha: float = 0.10) -> float:
    """
    Smallest eps such that H0 (eps-Benford) is NOT rejected at level alpha.
    Valid for large N (uses asymptotic Eqs. 11-14).

    Inverts the threshold formula: d*_N/sqrt(N) = a0 + slope * eps
    => eps_min = (d_N_norm - a0) / slope

    Parameters
    ----------
    d_N_norm : float
        d*_N / sqrt(N)  — the size-independent observed statistic.
    alpha : float
        Significance level: 0.10, 0.05, 0.01, or 0.001.
    """
    if alpha not in _ALPHA_TO_QKEY:
        raise ValueError(f"alpha must be one of {list(_ALPHA_TO_QKEY)}")
    a0, slope = _ASYMPTOTIC[_ALPHA_TO_QKEY[alpha]]
    eps_min = (d_N_norm - a0) / slope
    if eps_min < 0.01:
        warnings.warn(
            f"Computed eps_min={eps_min:.4f} is very small; "
            "asymptotic fits are unreliable near eps=0 (Campanelli 2022, Sec. 3).",
            stacklevel=2,
        )
    return float(np.clip(eps_min, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 5. Single-group test runner
# ---------------------------------------------------------------------------

def benford_test(
    data: np.ndarray,
    *,
    label: str = "",
    eps: float = 0.20,
    mc_n_sim: int = 50_000,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Run the full Campanelli test battery on a numerical array.

    For N <= 1000 : d*_N p-value via Monte Carlo.
    For N  > 1000 : eps-Benford test (Table 4) — reports p-value bracket.

    Returns a dict with all statistics and p-values.
    """
    digits = first_significant_digits(data)
    N = int(len(digits))

    if N == 0:
        return {"label": label, "N": 0, "error": "no valid data"}

    P_obs = digit_frequencies(digits)
    d_star = stat_normalized_euclidean(P_obs)
    d_N    = stat_euclidean_dN(P_obs, N)
    chi2   = stat_chi2(P_obs, N)
    p_chi2 = pvalue_chi2(chi2)

    # N-independent statistic (Eq. after Eq. 8)
    d_N_normalized = d_N / np.sqrt(N)

    if N <= 1000:
        p_eucl = pvalue_euclidean_mc(d_N, N, n_sim=mc_n_sim, rng=rng)
        p_eucl_str = f"{p_eucl:.4f}"
        test_regime = "standard (MC)"
        eps_min = None
    else:
        p_eucl = epsilon_benford_pvalue_upper(d_N, N, eps)
        p_eucl_str = epsilon_benford_pvalue_bracket(d_N, N, eps)
        test_regime = f"eps-Benford (eps={eps:.4g})"
        # minimum eps compatible at each significance level (large N only)
        eps_min = {a: find_min_eps(d_N_normalized, alpha=a) for a in (0.10, 0.05, 0.01, 0.001)}

    return {
        "label":         label,
        "N":             N,
        "P_obs":         P_obs,
        "d_star":        d_star,
        "d_N":           d_N,
        "d_N_norm":      d_N_normalized,
        "p_eucl":        p_eucl,
        "p_eucl_str":    p_eucl_str,
        "chi2":          chi2,
        "p_chi2":        p_chi2,
        "test_regime":   test_regime,
        "eps_min":       eps_min,   # dict {alpha: eps_min} or None for small N
    }


def benford_test_from_counts(
    counts: np.ndarray,
    *,
    label: str = "",
    eps: float = 0.20,
    mc_n_sim: int = 50_000,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Same as benford_test but accepts pre-computed digit counts (shape 9).
    Use this when weights were accumulated incrementally to save memory.
    """
    N = int(counts.sum())
    if N == 0:
        return {"label": label, "N": 0, "error": "no valid data"}
    P_obs = counts.astype(np.float64) / N
    # reuse benford_test logic by passing a fake array that produces the right digits
    # — more direct: replicate the statistics computation inline
    d_star  = stat_normalized_euclidean(P_obs)
    d_N     = stat_euclidean_dN(P_obs, N)
    chi2    = stat_chi2(P_obs, N)
    p_chi2  = pvalue_chi2(chi2)
    d_N_normalized = d_N / np.sqrt(N)

    if N <= 1000:
        p_eucl     = pvalue_euclidean_mc(d_N, N, n_sim=mc_n_sim, rng=rng)
        p_eucl_str = f"{p_eucl:.4f}"
        test_regime = "standard (MC)"
        eps_min     = None
    else:
        p_eucl      = epsilon_benford_pvalue_upper(d_N, N, eps)
        p_eucl_str  = epsilon_benford_pvalue_bracket(d_N, N, eps)
        test_regime = f"eps-Benford (eps={eps:.4g})"
        eps_min     = {a: find_min_eps(d_N_normalized, alpha=a) for a in (0.10, 0.05, 0.01, 0.001)}

    return {
        "label":       label,
        "N":           N,
        "P_obs":       P_obs,
        "d_star":      d_star,
        "d_N":         d_N,
        "d_N_norm":    d_N_normalized,
        "p_eucl":      p_eucl,
        "p_eucl_str":  p_eucl_str,
        "chi2":        chi2,
        "p_chi2":      p_chi2,
        "test_regime": test_regime,
        "eps_min":     eps_min,
    }


# ---------------------------------------------------------------------------
# 6. HuggingFace model weight loading — streaming (memory-efficient)
# ---------------------------------------------------------------------------

def _layer_index(param_name: str) -> str:
    """Layer group key from a HuggingFace parameter name."""
    for part in param_name.split("."):
        if part.isdigit():
            return f"layer_{int(part):03d}"
    return "other"


def analyze_model_streaming(
    model_name_or_path: str,
    *,
    eps: float = 0.20,
    mc_n_sim: int = 50_000,
    rng: np.random.Generator | None = None,
    layer_analysis: bool = False,
    param_analysis: bool = False,
    trust_remote_code: bool = False,
    min_param_size: int = 50,
) -> dict:
    """
    Memory-efficient analysis for large models.

    Loads the model in bfloat16, iterates parameters one at a time, accumulates
    digit counts (9 integers per group), then frees each tensor immediately.
    Peak extra RAM beyond the model itself is O(1) — no numpy copy of all weights.

    Returns a dict with keys:
      "all"    -> benford_test result for all weights combined
      "layers" -> list of results per transformer layer  (if layer_analysis=True)
      "params" -> list of results per parameter tensor   (if param_analysis=True)
    """
    try:
        import gc
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as e:
        sys.exit(f"Missing dependency: {e}. Install with: pip install torch transformers")

    print(f"Loading model '{model_name_or_path}' in bfloat16 …")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        )
    model.eval()

    all_counts    = np.zeros(9, dtype=np.int64)
    layer_counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(9, dtype=np.int64))
    param_counts: list[tuple[str, np.ndarray]] = []
    total_tensors = 0
    total_params  = 0

    print("  Accumulating digit counts …")
    for name, param in model.named_parameters():
        w = param.detach().cpu().float().numpy()   # float32: one tensor at a time
        c = digit_counts_from_array(w)
        del w                                      # free the float32 copy immediately

        all_counts   += c
        total_params += int(c.sum())
        total_tensors += 1

        if layer_analysis:
            layer_counts[_layer_index(name)] += c
        if param_analysis and int(c.sum()) >= min_param_size:
            param_counts.append((name, c.copy()))

    del model
    gc.collect()
    print(f"  Done. {total_tensors} tensors, {total_params:,} valid values.\n")

    kw = dict(eps=eps, mc_n_sim=mc_n_sim, rng=rng)
    result: dict = {
        "all": benford_test_from_counts(all_counts, label="ALL WEIGHTS", **kw),
    }
    if layer_analysis:
        result["layers"] = [
            benford_test_from_counts(c, label=k, **kw)
            for k, c in sorted(layer_counts.items())
        ]
    if param_analysis:
        result["params"] = [
            benford_test_from_counts(c, label=name, **kw)
            for name, c in param_counts
        ]
    return result


# ---------------------------------------------------------------------------
# 8. Output formatting
# ---------------------------------------------------------------------------

_COL_W = 52   # label column width


def _fmt_p(p_str) -> str:
    if isinstance(p_str, float):
        if p_str < 0.0001:
            return "< 0.0001"
        return f"{p_str:.4f}"
    return str(p_str)


def print_header():
    print(
        f"{'Label':<{_COL_W}} {'N':>10}  {'d*':>8}  {'d*_N':>8}  "
        f"{'d*_N/√N':>8}  {'p(d*_N)':>14}  {'χ²':>10}  {'p(χ²)':>8}"
    )
    print("-" * (_COL_W + 90))


def print_result(r: dict):
    if "error" in r:
        print(f"{r['label']:<{_COL_W}} -- {r['error']}")
        return
    print(
        f"{r['label']:<{_COL_W}} {r['N']:>10,}  {r['d_star']:>8.4f}  "
        f"{r['d_N']:>8.4f}  {r['d_N_norm']:>8.5f}  "
        f"{_fmt_p(r['p_eucl_str']):>14}  {r['chi2']:>10.2f}  "
        f"{r['p_chi2']:>8.4f}"
    )
    if r.get("eps_min"):
        em = r["eps_min"]
        print(
            f"  {'':>{_COL_W}} eps_min:  "
            f"α=0.10→{em[0.10]:.4f}  "
            f"α=0.05→{em[0.05]:.4f}  "
            f"α=0.01→{em[0.01]:.4f}  "
            f"α=0.001→{em[0.001]:.4f}"
        )


def print_digit_distribution(r: dict):
    """Print a small ASCII bar chart of the observed vs Benford distribution."""
    if "P_obs" not in r:
        return
    print(f"\n  Digit distribution for: {r['label']}")
    print(f"  {'d':>3}  {'P_obs':>7}  {'P_B':>7}  {'diff':>8}  bar")
    for d in range(1, 10):
        p_obs = r["P_obs"][d - 1]
        p_b   = BENFORD_PROBS[d - 1]
        bar   = "█" * int(p_obs * 50)
        print(f"  {d:>3}  {p_obs:>7.4f}  {p_b:>7.4f}  {p_obs-p_b:>+8.4f}  {bar}")
    print()


# ---------------------------------------------------------------------------
# 9. CLI entry point
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(
        description="Test Benford's law on HuggingFace LLM weights (Campanelli 2022)"
    )
    p.add_argument("model", help="HuggingFace model name or local path")
    p.add_argument(
        "--eps",
        type=float,
        default=0.20,
        help=(
            "eps for eps-Benford test when N > 1000 (default: 0.20). "
            f"For N > 1e5: any eps > 0 accepted (asymptotic formula, Eqs. 9-14). "
            f"For N <= 1e5: must be one of {_VALID_EPS} (Table 4)."
        ),
    )
    p.add_argument(
        "--layer-analysis",
        action="store_true",
        help="Also run per-layer analysis",
    )
    p.add_argument(
        "--param-analysis",
        action="store_true",
        help="Also run per-parameter-tensor analysis (can be long)",
    )
    p.add_argument(
        "--plot",
        action="store_true",
        help="Show digit-distribution bar chart for the all-weights result",
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to from_pretrained",
    )
    p.add_argument(
        "--mc-sims",
        type=int,
        default=50_000,
        help="Monte Carlo simulations for p-value when N <= 1000 (default: 50000)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return p.parse_args()


def main():
    args = _parse_args()
    rng = np.random.default_rng(args.seed)

    print("=" * (_COL_W + 90))
    print("BENFORD TEST  (Campanelli 2022)")
    print(f"Model: {args.model}   eps={args.eps:.4g}   MC sims={args.mc_sims:,}")
    print("=" * (_COL_W + 90))
    print()

    results = analyze_model_streaming(
        args.model,
        eps=args.eps,
        mc_n_sim=args.mc_sims,
        rng=rng,
        layer_analysis=args.layer_analysis,
        param_analysis=args.param_analysis,
        trust_remote_code=args.trust_remote_code,
    )

    # --- All weights combined ---
    print_header()
    all_result = results["all"]
    print_result(all_result)
    print(f"  [test regime: {all_result['test_regime']}]")
    print()

    if args.plot:
        print_digit_distribution(all_result)

    # --- Per-layer ---
    if args.layer_analysis:
        print("\n--- Per-layer results ---")
        print_header()
        for r in results.get("layers", []):
            print_result(r)
        print()

    # --- Per-parameter ---
    if args.param_analysis:
        print("\n--- Per-parameter-tensor results ---")
        print_header()
        for r in results.get("params", []):
            print_result(r)
        print()

    print("Note: p(d*_N) uses Monte Carlo for N<=1000, eps-Benford asymptotic formula for N>1e5.")
    print("      For N<=1e5: eps must be in [0.05,0.10,0.15,0.20,0.25] (Table 4).")
    print("      For N>1e5:  any eps>0 accepted; unreliable near eps=0 (Campanelli 2022, Sec. 3).")
    print("      eps_min: smallest eps compatible with data at each significance level.")
    print("      p(χ²) is conservative for discrete distributions (qualitative use only).")
    print("      Goodman's rule d* < 0.25 is shown to be statistically unfounded (Sec. 2).")


if __name__ == "__main__":
    main()
