"""
sequential.py – Baseline sequential image processing.

Applies the chosen filter to the entire image in a single process / thread.
This is our T_seq reference for all speedup calculations.
"""

from __future__ import annotations

import numpy as np

from .filters import apply_filter, AVAILABLE_FILTERS
from .utils import time_function


def run_sequential(img: np.ndarray,
                   filter_name: str,
                   repeat: int = 3,
                   **filter_kwargs) -> tuple[np.ndarray, float]:
    """
    Apply *filter_name* to *img* sequentially.

    Parameters
    ----------
    img         : Input image (H×W×C or H×W uint8).
    filter_name : One of AVAILABLE_FILTERS.
    repeat      : Number of timing runs (best-of for warmup).

    Returns
    -------
    (processed_image, mean_time_seconds)
    """
    if filter_name not in AVAILABLE_FILTERS:
        raise ValueError(f"Unknown filter: {filter_name!r}. "
                         f"Choose from {AVAILABLE_FILTERS}")

    result, mean_t = time_function(
        apply_filter, img, filter_name,
        repeat=repeat,
        **filter_kwargs
    )
    return result, mean_t
