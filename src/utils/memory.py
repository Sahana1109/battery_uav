"""Memory release helpers for cloud deployments."""

from __future__ import annotations

import gc
import sys


def release_unused_memory() -> None:
    """Collect Python garbage and ask Linux glibc to return freed heap arenas."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
