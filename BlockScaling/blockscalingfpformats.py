"""
    python main.py --model meta-llama/Llama-3.1-8B --format nvfp4 --output results.json
"""

import argparse
import json
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    force=True
)

from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, FPQuantConfig

from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM


def evaluate_perplexity(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    dataset_name: str,
    dataset_subset: str,
    device: str,
    n_samples: int = 128,
    seq_len: int = 2048,
    batch_size: int = 8,
) -> float:
    """
    Calculates perplexity GPT-2 style (Radford et al. 2019):
    - concat validation set texts
    - split in fixed size blocks (seq_len, e.g.: 2048)
    - computes perplexity over tokens
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Loading full dataset '{dataset_name}' subset '{dataset_subset}' for perplexity evaluation.")

    dataset = load_dataset(dataset_name, dataset_subset, split="validation")

    full_text = "\n\n".join(dataset["text"])

    encodings = tokenizer(full_text, return_tensors="pt")
    input_ids = encodings.input_ids[0]

    logger.info(f"Total tokens in validation set: {len(input_ids)}")

    n_tokens = len(input_ids)
    n_batches = n_tokens // seq_len
    input_ids = input_ids[: n_batches * seq_len]
    input_ids = input_ids.view(n_batches, seq_len).to(device)

    total_loss = 0.0
    total_tokens = 0

    model.eval()
    with torch.no_grad():
        for i in tqdm(range(n_batches), desc="Perplexity (concat mode)"):
            batch = input_ids[i].unsqueeze(0).to(device)
            labels = batch.clone()

            outputs = model(batch, labels=labels)
            loss = outputs.loss.item()

            total_loss += loss * seq_len
            total_tokens += seq_len

    avg_neg_log_likelihood = total_loss / total_tokens
    ppl = torch.exp(torch.tensor(avg_neg_log_likelihood))
    return ppl.item()


def build_quant_config(args) -> FPQuantConfig:
    return FPQuantConfig(
        forward_dtype=args.format,
        forward_method=args.forward_method,
        backward_dtype="bf16",
        hadamard_group_size=args.hadamard_group_size,
        pseudoquantization=args.pseudoquantization,
        store_master_weights=False,
        modules_to_not_convert=["lm_head"],
    )


def load_model_and_tokenizer(args):
    logger = logging.getLogger(__name__)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    if args.no_quantize:
        logger.info("Loading model (no quantization).")
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    else:
        quant_config = build_quant_config(args)
        logger.info(f"Loading model with FPQuantConfig: forward_dtype={args.format}, "
                    f"method={args.forward_method}, pseudoquant={args.pseudoquantization}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=quant_config, **kwargs
        )

    return model, tokenizer


def run_lm_eval(model, tokenizer, tasks, batch_size, limit=None):
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        batch_size=batch_size,
        limit=limit,
    )
    return results["results"]


def parse_args():
    p = argparse.ArgumentParser(description="Quantize HF model with FPQuantConfig and evaluate.")
    p.add_argument("--model", default="meta-llama/Meta-Llama-3-8B", help="HF model id or local path.")
    p.add_argument("--output", default="llama3-8b-results-mxfp4.json", help="Output JSON path.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--trust-remote-code", action="store_true")

    p.add_argument("--no-quantize", action="store_true", help="Skip quantization (baseline run).")
    p.add_argument("--format", default="mxfp4", choices=["nvfp4", "mxfp4"],
                   help="FP quantization format (forward_dtype).")
    p.add_argument("--forward-method", default="abs_max", choices=["abs_max", "quest"])
    p.add_argument("--hadamard-group-size", type=int, default=32)
    p.add_argument("--pseudoquantization", default=True, action="store_true",
                   help="Use pseudo-quantization (no kernels, runs anywhere).")

    p.add_argument("--ppl-dataset", default="wikitext")
    p.add_argument("--ppl-subset", default="wikitext-2-raw-v1")
    p.add_argument("--ppl-seq-len", type=int, default=2048)
    p.add_argument("--ppl-batch-size", type=int, default=8)

    p.add_argument("--lm-eval-batch-size", default="auto",
                   help="Batch size for lm-eval (int or 'auto').")
    p.add_argument("--limit", type=int, default=None,
                   help="Optional sample limit per lm-eval task (debug).")
    p.add_argument("--skip-tasks", nargs="*", default=[],
                   choices=["perplexity", "lambada_openai", "mmlu", "hellaswag"])

    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    model, tokenizer = load_model_and_tokenizer(args)

    results = {
        "config": {
            "model": args.model,
            "quantized": not args.no_quantize,
            "format": None if args.no_quantize else args.format,
            "forward_method": None if args.no_quantize else args.forward_method,
            "hadamard_group_size": None if args.no_quantize else args.hadamard_group_size,
            "pseudoquantization": None if args.no_quantize else args.pseudoquantization,
        },
        "results": {},
    }

    if "perplexity" not in args.skip_tasks:
        logger.info("=== Task 1/4: Perplexity ===")
        ppl = evaluate_perplexity(
            model=model,
            tokenizer=tokenizer,
            dataset_name=args.ppl_dataset,
            dataset_subset=args.ppl_subset,
            device=args.device,
            seq_len=args.ppl_seq_len,
            batch_size=args.ppl_batch_size,
        )
        results["results"]["perplexity"] = {
            "dataset": f"{args.ppl_dataset}/{args.ppl_subset}",
            "seq_len": args.ppl_seq_len,
            "value": ppl,
        }
        logger.info(f"Perplexity = {ppl}")

    lm_eval_tasks = [t for t in ["lambada_openai", "mmlu", "hellaswag"] if t not in args.skip_tasks]
    if lm_eval_tasks:
        logger.info(f"=== lm-eval tasks: {lm_eval_tasks} ===")
        bsz = args.lm_eval_batch_size
        if bsz != "auto":
            bsz = int(bsz)
        eval_results = run_lm_eval(model, tokenizer, lm_eval_tasks, bsz, args.limit)
        for task, metrics in eval_results.items():
            results["results"][task] = metrics

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str, ensure_ascii=False)

    logger.info(f"Results written to {out_path.resolve()}")
    print(json.dumps(results, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
