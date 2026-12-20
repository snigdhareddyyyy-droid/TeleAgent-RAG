"""Explicit, testable device policy for local inference."""


def resolve_device(requested=None, *, prefer_mps=True, torch_module=None):
    """Auto-select CUDA, optionally MPS, then CPU; explicit choices must work."""
    requested = "auto" if requested is None else requested.lower()
    if requested == "cpu":
        return "cpu"
    if requested not in {"auto", "cuda", "mps"} and not (
        requested.startswith("cuda:") and requested[5:].isdigit()
    ):
        raise ValueError(f"Unsupported device {requested!r}; use auto, cpu, cuda or mps")

    if torch_module is None:
        import torch as torch_module

    cuda_available = torch_module.cuda.is_available()
    mps = getattr(torch_module.backends, "mps", None)
    mps_available = mps is not None and mps.is_available()

    if requested == "auto":
        if cuda_available:
            return "cuda"
        if prefer_mps and mps_available:
            return "mps"
        return "cpu"
    if requested.startswith("cuda"):
        if not cuda_available:
            raise RuntimeError("CUDA was requested but is unavailable; choose auto or cpu")
        if ":" in requested and int(requested.split(":")[1]) >= torch_module.cuda.device_count():
            raise RuntimeError(f"CUDA device {requested} is unavailable")
        return requested
    if not mps_available:
        raise RuntimeError("MPS was requested but is unavailable; choose auto or cpu")
    return "mps"


def generation_precision(device, load_in_4bit=True):
    """NF4 on CUDA only; use FP16 on GPU and FP32 on CPU."""
    if device.startswith("cuda") and load_in_4bit:
        return "nf4"
    return "float16" if device.startswith("cuda") or device == "mps" else "float32"
