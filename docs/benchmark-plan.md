# Benchmark Plan

## Hardware

Record:

- AMD GPU model
- VRAM
- ROCm version
- driver version
- instance type
- region

## Tests

### 1. Environment check

```bash
python scripts/env_check.py | tee results/env.json
```

### 2. Transformers inference

```bash
python scripts/hf_inference_bench.py   --model TinyLlama/TinyLlama-1.1B-Chat-v1.0   --max-new-tokens 128
```

### 3. vLLM endpoint

Start vLLM separately, then:

```bash
python scripts/vllm_endpoint_check.py --model <served-model-name>
```

### 4. LoRA readiness

```bash
python scripts/lora_readiness_check.py
```

## Report sections

- Setup issues
- Working package versions
- Throughput
- Latency
- Memory notes
- Recommendations
