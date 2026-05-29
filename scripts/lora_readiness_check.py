#!/usr/bin/env python3
"""Dependency and memory readiness check for LoRA fine-tuning experiments."""
import json
from datetime import datetime, timezone


def main():
    result = {"timestamp": datetime.now(timezone.utc).isoformat(), "checks": {}}
    for name in ["torch", "transformers", "accelerate"]:
        try:
            mod = __import__(name)
            result["checks"][name] = {"ok": True, "version": getattr(mod, "__version__", "unknown")}
        except Exception as exc:
            result["checks"][name] = {"ok": False, "error": str(exc)}

    try:
        import torch
        result["gpu"] = {
            "available": torch.cuda.is_available(),
            "count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
        }
    except Exception as exc:
        result["gpu_error"] = str(exc)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
