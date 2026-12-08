"""Torch when it imports, NumPy otherwise. CUDA and ROCm share torch.cuda.

ROCm builds set torch.version.hip. Device strings live only in this module.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass


@dataclass(frozen=True)
class Backend:
    name: str
    device: str
    hip: str | None
    detail: str
    warning: str | None = None

    def as_dict(self) -> dict:
        return {
            "backend": self.name,
            "detail": self.detail,
            "device": self.device,
            "hip": self.hip,
            "warning": self.warning,
        }


def detect_backend(preference: str = "auto", torch_module=None, importer=None) -> Backend:
    """preference: auto, cpu, cuda, numpy.

    importer replaces the torch import. Tests pass importer=lambda: raise ImportError.
    """
    pref = (preference or "auto").lower()
    if pref == "numpy":
        return Backend("numpy", "cpu", None, "numpy-fallback")
    load = importer or _import_torch
    if torch_module is not None:
        module = torch_module
    else:
        try:
            module = load()
        except Exception as exc:  # noqa: BLE001 - missing torch is a supported fallback
            warnings.warn(f"torch unavailable ({exc}); using NumPy", RuntimeWarning, stacklevel=2)
            return Backend("numpy", "cpu", None, "numpy-fallback", warning=str(exc))
    hip = getattr(getattr(module, "version", None), "hip", None)
    cuda_ok = False
    try:
        cuda_ok = bool(module.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"cuda probe failed ({exc}); using CPU", RuntimeWarning, stacklevel=2)
        return Backend("torch", "cpu", hip if isinstance(hip, str) else None, "cpu", warning=str(exc))
    hip_text = hip if isinstance(hip, str) and hip else None
    if pref == "cpu" or not cuda_ok:
        if pref == "cuda" and not cuda_ok:
            warnings.warn("cuda requested but no GPU is available; using CPU", RuntimeWarning, stacklevel=2)
            return Backend("torch", "cpu", hip_text, "cpu", warning="no-gpu")
        return Backend("torch", "cpu", hip_text, "cpu")
    detail = "rocm" if hip_text else "cuda"
    # PyTorch exposes both NVIDIA and ROCm through the cuda device API.
    return Backend("torch", "cuda", hip_text, detail)


def _import_torch():
    import torch

    return torch


def matmul(left, right, backend: Backend):
    """Small matmul used by substrates. Falls back to a pure-Python product."""
    if backend.name == "torch":
        try:
            import torch

            a = torch.tensor(left, dtype=torch.float64)
            b = torch.tensor(right, dtype=torch.float64)
            device = "cuda" if backend.device == "cuda" else "cpu"
            return torch.matmul(a.to(device), b.to(device)).detach().cpu().tolist()
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"torch matmul failed ({exc}); using NumPy or pure Python", RuntimeWarning, stacklevel=2)
    try:
        import numpy as np

        return np.matmul(np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)).tolist()
    except Exception:
        return _py_matmul(left, right)


def _py_matmul(left, right):
    rows = len(left)
    cols = len(right[0]) if right else 0
    inner = len(right)
    out = []
    for i in range(rows):
        row = []
        for j in range(cols):
            total = 0.0
            for k in range(inner):
                total += float(left[i][k]) * float(right[k][j])
            row.append(total)
        out.append(row)
    return out
