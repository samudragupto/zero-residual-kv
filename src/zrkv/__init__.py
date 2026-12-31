"""zero-residual-kv (zrkv): CUDA-accelerated selective KV-cache scrubbing."""

from zrkv.engine.session import SecureKVEngine, Session
from zrkv.policies.base import EvictionReport, Policy

__version__ = "0.1.0"

__all__ = [
    "EvictionReport",
    "Policy",
    "SecureKVEngine",
    "Session",
    "__version__",
]
