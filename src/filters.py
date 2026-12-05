"""
filters.py – Core image-processing operations.

All six filters are implemented here using pure NumPy so that sequential,
parallel, and distributed modes execute *identical* mathematical logic.
No OpenCV filter shortcuts (such as cv2.GaussianBlur or cv2.Sobel) are used
for convolution so there is real CPU-bound matrix computation to parallelize.

Design Notes for Parallel & Distributed Tiling
----------------------------------------------
1. Convolution-based filters (`gaussian_blur`, `sobel_edges`, `sharpen`) depend
   on a local spatial neighborhood of radius `r = kernel_size // 2`. When an
   image is partitioned into horizontal strips, each strip must include `r`
   extra "halo" (overlap) rows above and below so border pixels match the
   sequential output.
2. `sobel_edges` uses fixed theoretical gradient normalization (`magnitude / 4.0`,
   clipped to `[0, 1]`) rather than per-image `magnitude.max()`. A global
   `max()` would create horizontal seam artifacts if evaluated per tile; fixed
   scaling keeps Sobel purely local (halo = 1) while avoiding noise inflation on
   low-contrast regions.
3. `histogram_equalization` depends on the global pixel intensity distribution
   (CDF). To keep parallel and distributed outputs 100% pixel-identical to
   sequential without seams, we expose `compute_histogram`,
   `lut_from_histogram`, and `apply_lut` so parallel/distributed modes run an
   exact two-pass MapReduce (Map: partial histograms -> Reduce: global LUT ->
   Map: LUT lookup).
4. `pipeline` chains multiple filters. When all steps in the pipeline are local,
   the required halo radius is simply the sum of the individual step radii
   (receptive-field accumulation), enabling single-pass tiled execution!
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_float(img: np.ndarray) -> np.ndarray:
    """Convert uint8 image to float32 in [0.0, 1.0].

    Using float32 halves memory footprint and improves CPU L2/L3 cache locality
    compared to float64, while retaining 24 bits of mantissa (~10,000x finer
    than 8-bit uint8 pixels).
    """
    if img.dtype == np.float32:
        return img
    return img.astype(np.float32) / np.float32(255.0)


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """Clip float array in [0.0, 1.0] and round to uint8 [0, 255]."""
    return np.clip(np.rint(img * np.float32(255.0)), 0, 255).astype(np.uint8)


def _convolve2d(
    img: np.ndarray,
    kernel: np.ndarray,
    block_h: int = 64,
    block_w: int = 256,
) -> np.ndarray:
    """
    Cache-blocked 2-D spatial convolution in pure NumPy (no cv2/scipy).

    Processes the image in (block_h x block_w) tiles using a pre-allocated
    working buffer (~64 KB for 64x256 float32) so inner operations stay inside
    each CPU core's L1/L2 cache instead of thrashing system RAM bandwidth.

    Parameters
    ----------
    img : np.ndarray
        2-D float32 array representing a single channel.
    kernel : np.ndarray
        2-D float32 kernel with odd dimensions (kh x kw).

    Returns
    -------
    np.ndarray
        2-D float32 convolved array of the same shape as `img`.
    """
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros(img.shape, dtype=np.float32)
    h, w = img.shape
    tmp = np.empty((min(block_h, h), min(block_w, w)), dtype=np.float32)

    for y0 in range(0, h, block_h):
        y1 = min(h, y0 + block_h)
        cur_bh = y1 - y0
        for x0 in range(0, w, block_w):
            x1 = min(w, x0 + block_w)
            cur_bw = x1 - x0
            buf = tmp[:cur_bh, :cur_bw]
            ob = out[y0:y1, x0:x1]
            for i in range(kh):
                r0 = y0 + i
                r1 = r0 + cur_bh
                for j in range(kw):
                    w_ij = kernel[i, j]
                    if w_ij != 0.0:
                        np.multiply(
                            padded[r0:r1, x0 + j : x0 + j + cur_bw],
                            w_ij,
                            out=buf,
                        )
                        np.add(ob, buf, out=ob)
    return out


def _per_channel(func: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """Apply a 2-D single-channel filter independently to every RGB channel."""
    def wrapper(img: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        if img.ndim == 2:
            return func(img, *args, **kwargs)
        channels = [
            func(img[:, :, c], *args, **kwargs)
            for c in range(img.shape[2])
        ]
        return np.stack(channels, axis=2)

    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


# ---------------------------------------------------------------------------
# 1. Grayscale conversion
# ---------------------------------------------------------------------------

def grayscale(img: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to 2-D grayscale using ITU-R BT.601 luminance weights:
        Y = 0.299 * R + 0.587 * G + 0.114 * B
    If `img` is already 2-D, returns a copy.
    """
    if img.ndim == 2:
        return img.copy()
    f = _to_float(img)
    gray = (
        np.float32(0.299) * f[:, :, 0]
        + np.float32(0.587) * f[:, :, 1]
        + np.float32(0.114) * f[:, :, 2]
    )
    return _to_uint8(gray)


# ---------------------------------------------------------------------------
# 2. Gaussian blur (custom 2-D convolution)
# ---------------------------------------------------------------------------

def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Build a normalized 2-D Gaussian kernel of shape (size, size)."""
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    gauss1d = np.exp(-0.5 * (ax / np.float32(sigma)) ** 2)
    gauss2d = np.outer(gauss1d, gauss1d).astype(np.float32)
    return gauss2d / gauss2d.sum()


@_per_channel
def _gaussian_blur_channel(channel: np.ndarray, size: int, sigma: float) -> np.ndarray:
    kernel = _gaussian_kernel(size, sigma)
    result = _convolve2d(_to_float(channel), kernel)
    return _to_uint8(result)


def gaussian_blur(img: np.ndarray, size: int = 7, sigma: float = 1.5) -> np.ndarray:
    """
    Apply Gaussian smoothing using custom 2-D convolution.

    Parameters
    ----------
    img : np.ndarray
        Input uint8 array of shape (H, W) or (H, W, C).
    size : int, optional
        Odd kernel width/height (default 7, halo = 3).
    sigma : float, optional
        Gaussian standard deviation (default 1.5).
    """
    if size % 2 == 0:
        size += 1
    return _gaussian_blur_channel(img, size, sigma)


# ---------------------------------------------------------------------------
# 3. Sobel edge detection
# ---------------------------------------------------------------------------

SOBEL_X = np.array(
    [[-1, 0, 1],
     [-2, 0, 2],
     [-1, 0, 1]],
    dtype=np.float32,
)

SOBEL_Y = np.array(
    [[-1, -2, -1],
     [ 0,  0,  0],
     [ 1,  2,  1]],
    dtype=np.float32,
)


def sobel_edges(img: np.ndarray) -> np.ndarray:
    """
    Compute Sobel gradient magnitude edge map (returns 2-D uint8 image).

    Note: We normalize gradients by the theoretical single-axis Sobel maximum
    (4.0 for inputs in [0, 1]) rather than per-tile `max()`. This makes the
    operator strictly local (halo = 1) with zero horizontal seam artifacts.
    """
    if img.ndim == 3:
        gray = _to_float(grayscale(img))
    else:
        gray = _to_float(img)
    gx = _convolve2d(gray, SOBEL_X)
    gy = _convolve2d(gray, SOBEL_Y)
    magnitude = np.sqrt(gx * gx + gy * gy)
    normalized = np.clip(magnitude / np.float32(4.0), np.float32(0.0), np.float32(1.0))
    return _to_uint8(normalized)


# ---------------------------------------------------------------------------
# 4. Sharpen filter
# ---------------------------------------------------------------------------

SHARPEN_KERNEL = np.array(
    [[ 0, -1,  0],
     [-1,  5, -1],
     [ 0, -1,  0]],
    dtype=np.float32,
)


@_per_channel
def _sharpen_channel(channel: np.ndarray) -> np.ndarray:
    result = _convolve2d(_to_float(channel), SHARPEN_KERNEL)
    return _to_uint8(result)


def sharpen(img: np.ndarray) -> np.ndarray:
    """Sharpen edges using a 3x3 Laplacian-boost convolution kernel."""
    return _sharpen_channel(img)


# ---------------------------------------------------------------------------
# 5. Histogram equalization & brightness/contrast adjustment
# ---------------------------------------------------------------------------

def compute_histogram(img: np.ndarray) -> np.ndarray:
    """
    Compute 256-bin uint64 histogram(s) for a 2-D or 3-D uint8 image.

    Returns shape (256,) for grayscale or (C, 256) for multi-channel images.
    """
    if img.ndim == 2:
        return np.bincount(img.ravel(), minlength=256).astype(np.uint64)
    return np.stack(
        [np.bincount(img[:, :, c].ravel(), minlength=256).astype(np.uint64)
         for c in range(img.shape[2])],
        axis=0,
    )


def lut_from_histogram(hist: np.ndarray, total_pixels: int) -> np.ndarray:
    """
    Build a uint8 equalization Look-Up Table (LUT) from a global histogram.

    Handles both (256,) and (C, 256) histogram arrays cleanly.
    """
    def _single_lut(h: np.ndarray) -> np.ndarray:
        cdf = h.cumsum()
        nonzero = cdf[cdf > 0]
        if nonzero.size == 0:
            return np.arange(256, dtype=np.uint8)
        cdf_min = int(nonzero[0])
        denom = total_pixels - cdf_min
        if denom <= 0:
            return np.arange(256, dtype=np.uint8)
        scaled = np.rint(((cdf.astype(np.float64) - cdf_min) / denom) * 255.0)
        return np.clip(scaled, 0, 255).astype(np.uint8)

    if hist.ndim == 1:
        return _single_lut(hist)
    return np.stack([_single_lut(hist[c]) for c in range(hist.shape[0])], axis=0)


def apply_lut(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply a uint8 LUT (shape (256,) or (C, 256)) to an image."""
    if img.ndim == 2:
        return lut[img]
    return np.stack([lut[c][img[:, :, c]] for c in range(img.shape[2])], axis=2)


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """
    Global histogram equalization using the exact CDF-to-LUT mapping.
    """
    hist = compute_histogram(img)
    total_pixels = int(img.shape[0] * img.shape[1])
    lut = lut_from_histogram(hist, total_pixels)
    return apply_lut(img, lut)


def brightness_contrast(
    img: np.ndarray,
    alpha: float = 1.2,
    beta: float = 20.0,
) -> np.ndarray:
    """
    Linear brightness/contrast transform: out = clip(alpha * in + beta, 0, 255).
    """
    out = img.astype(np.float32) * np.float32(alpha) + np.float32(beta)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 6. Pipeline mode (chaining multiple filters)
# ---------------------------------------------------------------------------

DEFAULT_PIPELINE_STEPS: list[str] = [
    "gaussian_blur",
    "sobel_edges",
    "sharpen",
    "brightness_contrast",
]

FILTER_DISPATCH: dict[str, Callable[..., np.ndarray]] = {
    "grayscale": grayscale,
    "gaussian_blur": gaussian_blur,
    "sobel_edges": sobel_edges,
    "sharpen": sharpen,
    "histogram_equalization": histogram_equalization,
    "brightness_contrast": brightness_contrast,
}

AVAILABLE_FILTERS: list[str] = [
    "grayscale",
    "gaussian_blur",
    "sobel_edges",
    "sharpen",
    "histogram_equalization",
    "brightness_contrast",
    "pipeline",
]


def pipeline(
    img: np.ndarray,
    steps: Optional[list[str]] = None,
) -> np.ndarray:
    """
    Execute a sequential chain of filters on `img`.

    Parameters
    ----------
    img : np.ndarray
        Input uint8 image.
    steps : list[str], optional
        Ordered filter names. Defaults to
        ['gaussian_blur', 'sobel_edges', 'sharpen', 'brightness_contrast'].
    """
    if steps is None:
        steps = DEFAULT_PIPELINE_STEPS

    result = img.copy()
    for step in steps:
        fn = FILTER_DISPATCH.get(step)
        if fn is None:
            raise ValueError(
                f"Unknown pipeline step: {step!r}. "
                f"Available: {list(FILTER_DISPATCH)}"
            )
        result = fn(result)
    return result


def get_filter_halo(filter_name: str, **kwargs: Any) -> int:
    """
    Return the vertical/horizontal halo radius (in pixels) required so that
    strip/tile execution matches full-image sequential execution.
    """
    if filter_name in ("grayscale", "brightness_contrast", "histogram_equalization"):
        return 0
    if filter_name in ("sobel_edges", "sharpen"):
        return 1
    if filter_name == "gaussian_blur":
        size = int(kwargs.get("size", 7))
        if size % 2 == 0:
            size += 1
        return size // 2
    if filter_name == "pipeline":
        steps = kwargs.get("steps") or DEFAULT_PIPELINE_STEPS
        return sum(get_filter_halo(step) for step in steps)
    raise ValueError(f"Unknown filter: {filter_name!r}")


def is_global_filter(filter_name: str, **kwargs: Any) -> bool:
    """Return True if the filter requires global cross-tile reduction."""
    if filter_name == "histogram_equalization":
        return True
    if filter_name == "pipeline":
        steps = kwargs.get("steps") or DEFAULT_PIPELINE_STEPS
        return "histogram_equalization" in steps
    return False


def apply_filter(img: np.ndarray, filter_name: str, **kwargs: Any) -> np.ndarray:
    """Dispatch to the named filter function with optional keyword args."""
    if filter_name == "pipeline":
        return pipeline(img, **kwargs)
    fn = FILTER_DISPATCH.get(filter_name)
    if fn is None:
        raise ValueError(
            f"Unknown filter: {filter_name!r}. Choose from {AVAILABLE_FILTERS}"
        )
    return fn(img, **kwargs)
