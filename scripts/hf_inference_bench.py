#!/usr/bin/env python3
"""Simple Hugging Face Transformers generation benchmark."""
import argparse
import json
import os
import time
from datetime import datetime, timezone


def read_prompts(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--prompts", default="prompts/sample_prompts.txt")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", default="results/hf_inference.jsonl")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = read_prompts(args.prompts)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model.eval()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    start = time.time()
    total_tokens = 0
    samples = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        before = time.time()
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        elapsed = time.time() - before
        generated = output.shape[-1] - inputs["input_ids"].shape[-1]
        total_tokens += int(generated)
        samples.append({
            "prompt": prompt,
            "generated_tokens": int(generated),
            "elapsed_sec": elapsed,
            "tokens_per_sec": float(generated / elapsed) if elapsed > 0 else None,
        })

    total_elapsed = time.time() - start
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "backend": "transformers",
        "model": args.model,
        "device": device,
        "prompt_count": len(prompts),
        "max_new_tokens": args.max_new_tokens,
        "elapsed_sec": total_elapsed,
        "tokens_generated": total_tokens,
        "tokens_per_sec": float(total_tokens / total_elapsed) if total_elapsed > 0 else None,
        "samples": samples,
    }

    with open(args.output, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
