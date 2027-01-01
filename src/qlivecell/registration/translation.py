"""Translation from scikit-image cross-correlation on equal native grids.

Guizar-Sicairos, Thurman and Fienup (2008), doi:10.1364/OL.33.000156.
"""
from importlib.metadata import version
import warnings

import numpy as np
from scipy.fft import next_fast_len
from skimage.registration import phase_cross_correlation

from .transforms import _integer, _new_registration, _real, _scale, _shape


def _image_pair(reference, moving, scale):
    reference, moving = np.asarray(reference), np.asarray(moving)
    shape = _shape(reference.shape)
    if moving.shape != shape:
        raise ValueError("Reference and moving images must share a native spatial grid.")
    if any(image.dtype.kind not in "iuf" or not np.isfinite(image).all() for image in (reference, moving)):
        raise ValueError("Registration requires finite real-valued images.")
    scale = _scale(scale, len(shape))
    # Preserve float64 measurements and substantial integer dynamic range.
    dtype = np.float32
    if any(image.dtype.itemsize > 2 and image.dtype != np.float32 for image in (reference, moving)):
        dtype = np.float64
    return reference.astype(dtype, copy=False), moving.astype(dtype, copy=False), scale


def _grid_overlap(shape, pull):
    # Count reference sample centers whose mapped coordinates stay acquired.
    lower = np.maximum(0, np.ceil(-pull))
    upper = np.minimum(np.asarray(shape) - 1, np.floor(np.asarray(shape) - 1 - pull))
    return float(np.prod(np.maximum(0, upper - lower + 1) / np.asarray(shape)))


def _translation_options(ndim, *, normalization="phase", upsample_factor=20,
                         boundary="periodic", max_shift=None, min_overlap=0.0, disambiguate=False):
    if normalization is not None and (not isinstance(normalization, str) or normalization != "phase"):
        raise ValueError("normalization must be 'phase' or None.")
    upsample_factor = _integer(upsample_factor, "upsample_factor", 1)
    if not isinstance(boundary, str) or boundary not in ("periodic", "linear"):
        raise ValueError("boundary must be 'periodic' or 'linear'.")
    if not isinstance(disambiguate, (bool, np.bool_)) or (disambiguate and boundary != "periodic"):
        raise ValueError("disambiguate requires the periodic boundary and a Boolean setting.")
    min_overlap = _real(min_overlap, "min_overlap")
    if not 0 <= min_overlap <= 1:
        raise ValueError("min_overlap must lie in [0, 1].")
    if max_shift is not None:
        bounds = (max_shift,) * ndim if np.isscalar(max_shift) else max_shift
        try:
            bounds = tuple(_real(value, "max_shift") for value in bounds)
        except TypeError as error:
            raise ValueError("max_shift must be a scalar or a limit for each axis.") from error
        if len(bounds) != ndim or any(value < 0 for value in bounds):
            raise ValueError("max_shift requires nonnegative limits in spatial axis order.")

    return dict(normalization=normalization, boundary=boundary, disambiguate=bool(disambiguate),
                upsample_factor=upsample_factor, min_overlap=min_overlap,
                max_shift=None if max_shift is None else bounds)


def register_translation(reference, moving, *, scale, normalization="phase", upsample_factor=20,
                         boundary="periodic", max_shift=None, min_overlap=0.0, disambiguate=False):
    """Estimate a reference-to-moving translation and return (map or None, diagnostics).

    Scale and max_shift use the same physical units in native order. A scalar
    max_shift limits each axis individually. This checks the selected peak and
    rejects it if needed. It does not choose a weaker peak inside the limit.
    The linear boundary option zero-pads to eliminate circular aliasing.
    min_overlap bounds the fraction of reference sample centers with support.
    """
    reference, moving, scale = _image_pair(reference, moving, scale)
    ndim = reference.ndim
    settings = _translation_options(
        ndim, normalization=normalization, upsample_factor=upsample_factor, boundary=boundary,
        max_shift=max_shift, min_overlap=min_overlap, disambiguate=disambiguate,
    )
    diagnostics = dict(backend="scikit-image", version=version("scikit-image"), **settings)
    if any(image.min() == image.max() for image in (reference, moving)):
        return None, dict(diagnostics, status="constant_image")

    shape = reference.shape
    if boundary == "linear":
        padding = [(0, next_fast_len(2 * length - 1) - length) for length in shape]
        reference, moving = np.pad(reference, padding), np.pad(moving, padding)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        shift, error, phase = phase_cross_correlation(reference, moving, upsample_factor=settings["upsample_factor"],
                                                      normalization=normalization, disambiguate=bool(disambiguate))
    diagnostics["estimator_warnings"] = [str(message.message) for message in messages]
    if disambiguate and any("disambiguation is degenerate" in message for message in diagnostics["estimator_warnings"]):
        return None, dict(diagnostics, status="ambiguous_periodic_shift")
    pull = -np.asarray(shift)
    if not np.isfinite(pull).all():
        return None, dict(diagnostics, status="nonfinite_estimate")
    with np.errstate(over="ignore"):
        physical = pull * scale
    if not np.isfinite(physical).all():
        return None, dict(diagnostics, status="nonfinite_physical_displacement")
    overlap = _grid_overlap(shape, pull)
    diagnostics.update(pull_samples=tuple(float(v) for v in pull), pull_physical=tuple(float(v) for v in physical),
                       overlap_fraction=overlap, correlation_error=float(error) if np.isfinite(error) else None,
                       global_phase=float(phase) if np.isfinite(phase) else None)
    if overlap == 0 or overlap < settings["min_overlap"]:
        return None, dict(diagnostics, status="insufficient_overlap")
    bounds = settings["max_shift"]
    if bounds is not None and np.any(np.abs(physical) > bounds):
        return None, dict(diagnostics, status="outside_shift_limit")
    matrix = np.eye(ndim + 1)
    matrix[:-1, -1] = pull
    registration = _new_registration(shape, scale, matrix=matrix, transformation="translation",
                                     backend="phase_correlation")
    return registration, dict(diagnostics, status="estimated")


def register_translation_stack(images, *, scale, mode="reference", reference_index=0, accumulate=True, **options):
    """Fit indexed TYX or TZYX images without reading the full pixel series at once.

    Reference mode estimates all images to the selected anchor. Consecutive
    mode walks outwards from it, and can retain adjacent maps for later
    support evaluation. Configuration is checked before reading any image,
    including for a singleton sequence. Any rejected pair prevents
    publication of a stack.
    """
    count = _integer(len(images), "observation count", 1)
    anchor = _integer(reference_index, "reference_index", 0)
    if anchor >= count:
        raise ValueError("reference_index is outside the acquisition.")
    if not isinstance(mode, str) or mode not in ("reference", "consecutive"):
        raise ValueError("Use reference or consecutive mode.")
    if not isinstance(accumulate, (bool, np.bool_)):
        raise ValueError("accumulate must be Boolean.")
    try:
        scale = tuple(scale)
    except TypeError as error:
        raise ValueError("Supply explicit scale in spatial axis order.") from error
    if len(scale) not in (2, 3):
        raise ValueError("Supply scale in YX or ZYX order.")
    scale = _scale(scale, len(scale))
    options = _translation_options(len(scale), **options)
    reference = np.asarray(images[anchor])
    reference, _, scale = _image_pair(reference, reference, scale)
    shape = reference.shape
    transforms = np.repeat(np.eye(reference.ndim + 1)[None], count, axis=0)
    diagnostics = [None] * count
    diagnostics[anchor] = dict(status="reference", observation_index=anchor, reference_index=anchor)
    for indices in (range(anchor + 1, count), range(anchor - 1, -1, -1)):
        previous, target = reference, anchor
        for index in indices:
            moving = np.asarray(images[index])
            transform, detail = register_translation(previous, moving, scale=scale, **options)
            diagnostics[index] = dict(detail, observation_index=index, reference_index=target)
            if transform is None:
                return None, diagnostics
            matrix = transform["matrix"]
            transforms[index] = matrix @ transforms[target] if mode == "consecutive" and accumulate else matrix
            if mode == "consecutive":
                previous, target = moving, index
    return _new_registration(shape, scale, matrix=transforms, transformation="translation",
                             backend="phase_correlation", frames=count, mode=mode,
                             reference_index=anchor, accumulate=bool(accumulate)), diagnostics
