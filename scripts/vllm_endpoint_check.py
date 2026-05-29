#!/usr/bin/env python3
"""Smoke-test an OpenAI-compatible vLLM endpoint."""
import argparse
import json
import time
from datetime import datetime, timezone

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Explain AMD ROCm in one paragraph.")
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
    }

    start = time.time()
    resp = requests.post(f"{args.base_url}/chat/completions", json=payload, timeout=120)
    elapsed = time.time() - start

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "backend": "vllm-openai-compatible",
        "base_url": args.base_url,
        "model": args.model,
        "status_code": resp.status_code,
        "elapsed_sec": elapsed,
        "response_preview": resp.text[:500],
    }
    print(json.dumps(row, indent=2))
    resp.raise_for_status()


if __name__ == "__main__":
    main()
