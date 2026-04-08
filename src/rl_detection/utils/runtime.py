from __future__ import annotations

from contextlib import nullcontext
import logging
from pathlib import Path

import torch


def setup_run_logger(log_dir: str | Path, log_name: str) -> tuple[logging.Logger, Path, Path]:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    info_path = log_dir / f"{log_name}.log"
    error_path = log_dir / f"{log_name}.error.log"

    logger_name = f"rl_detection.{log_name}.{log_dir.resolve()}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    info_handler = logging.FileHandler(info_path, encoding="utf-8")
    info_handler.setLevel(logging.INFO)
    info_handler.setFormatter(formatter)

    error_handler = logging.FileHandler(error_path, encoding="utf-8")
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)

    logger.addHandler(info_handler)
    logger.addHandler(error_handler)
    return logger, info_path, error_path


def resolve_runtime_device(
    requested_device: str | torch.device | None,
    *,
    enable_amp: bool = False,
    logger: logging.Logger | None = None,
    context: str = "runtime",
) -> dict:
    requested = str(requested_device or "cuda").strip()
    resolved = requested
    warnings: list[str] = []

    if requested.startswith("cuda") and not torch.cuda.is_available():
        resolved = "cpu"
        warnings.append(
            f"{context} requested device '{requested}', but CUDA is not available; falling back to cpu."
        )

    device = torch.device(resolved)
    use_cuda = device.type == "cuda"
    use_amp = bool(enable_amp) and use_cuda
    use_pin_memory = use_cuda

    if enable_amp and not use_amp:
        warnings.append(f"{context} disabled AMP because the resolved device is '{device}'.")

    for message in warnings:
        if logger:
            logger.warning("%s", message)

    return {
        "requested_device": requested,
        "resolved_device": str(device),
        "device": device,
        "use_cuda": use_cuda,
        "use_amp": use_amp,
        "use_pin_memory": use_pin_memory,
        "warnings": warnings,
    }


def amp_autocast_context(*, use_amp: bool, device_type: str = "cuda"):
    if not use_amp:
        return nullcontext()
    return torch.amp.autocast(device_type=device_type, enabled=True)


def build_grad_scaler(*, use_amp: bool, device_type: str = "cuda"):
    grad_scaler_cls = getattr(getattr(torch, "amp", None), "GradScaler", None)
    if grad_scaler_cls is not None:
        for args, kwargs in (
            ((), {"device": device_type, "enabled": use_amp}),
            ((device_type,), {"enabled": use_amp}),
            ((), {"enabled": use_amp}),
        ):
            try:
                return grad_scaler_cls(*args, **kwargs)
            except TypeError:
                continue
    from torch.cuda.amp import GradScaler as CudaGradScaler

    return CudaGradScaler(enabled=use_amp)


def maybe_pin_tensor(tensor: torch.Tensor, enabled: bool) -> torch.Tensor:
    return tensor.pin_memory() if enabled else tensor


def format_seconds(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
