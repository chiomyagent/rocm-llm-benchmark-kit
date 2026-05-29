# ROCm LLM Benchmark Kit

Reproducible benchmark kit for testing LLM inference and lightweight fine-tuning workflows on AMD ROCm GPUs.

This repository is designed for developers evaluating AMD GPU cloud resources for practical AI workloads: vLLM serving, PyTorch/Hugging Face inference, batched generation, embedding generation, and LoRA fine-tuning readiness checks.

## Goals

- Validate ROCm compatibility for common open-source LLM workflows.
- Benchmark latency, throughput, memory usage, and stability.
- Compare model serving modes: single prompt, batch prompts, and OpenAI-compatible vLLM endpoint.
- Provide a simple reporting format for AMD GPU evaluation.
- Keep workloads reproducible and transparent.

## Target stack

- AMD ROCm
- Python 3.10+
- PyTorch ROCm build
- Hugging Face Transformers
- vLLM ROCm build
- PEFT / LoRA tooling

## Workloads

1. **Single-request inference** — latency and token/s for one prompt.
2. **Batch inference** — throughput under concurrent prompt batches.
3. **Embedding generation** — retrieval-style workload baseline.
4. **vLLM endpoint smoke test** — OpenAI-compatible API check.
5. **LoRA readiness** — dependency and memory sanity check for fine-tuning.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/env_check.py
python scripts/hf_inference_bench.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --prompts prompts/sample_prompts.txt
```

For ROCm-specific PyTorch install, follow AMD/PyTorch official ROCm wheel instructions for your ROCm version, then rerun:

```bash
python scripts/env_check.py
```

## Output

Benchmark rows are written to `results/` as JSONL. Example fields:

```json
{
  "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
  "device": "cuda",
  "backend": "transformers",
  "prompt_count": 8,
  "elapsed_sec": 12.4,
  "tokens_generated": 512,
  "tokens_per_sec": 41.2,
  "timestamp": "2026-05-29T00:00:00Z"
}
```

On ROCm, PyTorch reports AMD GPU devices through the CUDA compatibility API, so `torch.cuda.is_available()` can be true.

## Planned benchmark report

After running on AMD Developer Cloud, publish:

- GPU model and ROCm version
- PyTorch/vLLM compatibility notes
- single-request latency
- batch throughput
- max context length tested
- memory usage observations
- common install issues and fixes

## Disclaimer

This repository is not affiliated with AMD. It is an independent developer benchmark kit for evaluating ROCm-based LLM workloads.
