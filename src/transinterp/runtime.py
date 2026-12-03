"""Runtime tuning.

Small transformers are *memory-bandwidth* bound, not compute bound. On a
many-core machine torch's default of one thread per core spends more time in
synchronisation than in arithmetic, and a 50-step training run can go from 4
seconds to 4 minutes. This module picks a sane default and lets the user
override it.

Measured on a 48-core container, 2-layer/4-head/d=128, 50 steps:

    threads=1   3.85 s
    threads=2   5.29 s
    threads=8  13.75 s

So the default is deliberately small. Set ``TRANSINTERP_THREADS`` to override.
"""

from __future__ import annotations

import os


def configure_threads(n: int | None = None) -> int:
    """Set torch's intra-op thread count and return the value used."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return 0

    if n is None:
        env = os.getenv("TRANSINTERP_THREADS")
        if env:
            try:
                n = int(env)
            except ValueError:
                n = None
    if n is None:
        n = 1
    n = max(1, n)
    torch.set_num_threads(n)
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    return n
