# openfold/utils/device.py
import torch


def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def empty_cache(device: torch.device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        # exists on recent torch builds
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
