from __future__ import annotations

import torch


def pick_device(requested: str) -> str:
    if requested == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested
    if device == "cuda":
        if not torch.cuda.is_available():
            print("CUDA not available. Falling back to CPU.")
            return "cpu"
        try:
            arch_list = torch.cuda.get_arch_list()
            major, minor = torch.cuda.get_device_capability()
            sm = f"sm_{major}{minor}"
            if arch_list and sm not in arch_list:
                print(f"CUDA arch {sm} not supported by this PyTorch build. Falling back to CPU.")
                return "cpu"
        except Exception:
            pass
    return device
