#!/usr/bin/env python3
"""Environment sanity check for ROCm / PyTorch LLM benchmarking."""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone


def run(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=10).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def main():
    info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "rocm_smi": run(["rocm-smi"]),
        "rocminfo": run(["rocminfo"]),
    }

    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if torch.cuda.is_available():
            info["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            info["hip_version"] = getattr(torch.version, "hip", None)
    except Exception as exc:
        info["torch_error"] = str(exc)

    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
