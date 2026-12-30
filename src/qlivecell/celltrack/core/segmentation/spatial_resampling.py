import warnings
from math import floor, isfinite
from numbers import Real

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

from .illumination import _check_counts


SPATIAL_METHODS = ("spatial_resampling", "isotropization")


def check_spatial_resampling_args(args, voxel_size, spatial_shape, segment3D):
    """Resolve the inference grid on the native spatial extent.

    Parameters
    ----------
    args : dict
        Spatial operation and scope. Provide either output samples per
        native sample (`scale`) or physical `target_spacing_um`.
        Isotropization requires one scalar physical target spacing.
    voxel_size : sequence of float or None
        Native ZYX spacing in micrometres. Physical targets require
        calibration on each selected axis.
    spatial_shape : tuple of int
        Native ZYX shape.
    segment3D : bool or None
        Whether inference uses an entire volume, when known.

    Returns
    -------
    dict
        Operation settings with the output shape and achieved spacing in
        YX or ZYX order. The achieved spacing can differ from the
        request after rounding the sample count.
    """
    method, scope = args["method"], args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError(f"{method} requires scope='plane' or 'volume'.")
    if scope == "volume" and segment3D is False:
        raise ValueError("Volume spatial preprocessing requires direct 3D segmentation.")
    if spatial_shape is None:
        raise ValueError("Spatial preprocessing requires the native spatial shape.")
    if scope == "volume" and spatial_shape[0] < 2:
        raise ValueError("Volume spatial preprocessing requires multiple native Z planes.")

    unknown = args.keys() - {"method", "scope", "scale", "target_spacing_um"}
    if unknown:
        raise ValueError(f"Unknown {method} arguments: {unknown!r}.")
    if ("scale" in args) == ("target_spacing_um" in args):
        raise ValueError("Specify exactly one of scale and target_spacing_um.")
    parameter = "scale" if "scale" in args else "target_spacing_um"
    values = args[parameter]
    axes = 2 if scope == "plane" else 3
    if isinstance(values, Real):
        values = (values,) * axes
    elif method == "isotropization":
        raise ValueError("isotropization requires a scalar target_spacing_um.")
    if method == "isotropization" and parameter != "target_spacing_um":
        raise ValueError("isotropization requires a scalar target_spacing_um.")
    if (not isinstance(values, (tuple, list, np.ndarray))
            or (isinstance(values, np.ndarray) and values.ndim != 1)
            or len(values) != axes
            or any(not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                   or not isfinite(value) or value <= 0 for value in values)):
        raise ValueError(f"{parameter} must contain finite positive values in {'YX' if axes == 2 else 'ZYX'} order.")

    native_shape = spatial_shape[-axes:]
    native_spacing = voxel_size[-axes:]
    if parameter == "target_spacing_um":
        if None in native_spacing:
            raise ValueError("Physical resampling requires known native spacing on every selected axis.")
        values = tuple(spacing / target for spacing, target in zip(native_spacing, values))

    samples = [length * float(scale) for length, scale in zip(native_shape, values)]
    if any(not isfinite(count) or count >= np.iinfo(np.intp).max for count in samples):
        raise ValueError("Spatial preprocessing output shape is too large.")
    shape = tuple(max(1, floor(count + .5)) for count in samples)
    if scope == "volume" and shape[0] < 2:
        raise ValueError("Volume spatial preprocessing must leave multiple Z planes for direct 3D segmentation.")
    spacing = tuple(None if value is None else value * (old / new)
                    for value, old, new in zip(native_spacing, native_shape, shape))
    return dict(method=method, scope=scope, native_shape=tuple(native_shape), shape=shape, voxel_size_um=spacing)


def resample_image(image, shape):
    """Interpolate selected channels to a center-aligned working grid.

    Parameters
    ----------
    image : numpy.ndarray
        A CYX plane or ZCYX observation. The input is unchanged.
    shape : tuple of int
        Output spatial shape in YX or ZYX order.

    Returns
    -------
    numpy.ndarray
        Model input in the same intensity units. Changed grids use
        float32 for Boolean, integers through 16 bits and floats
        through 32 bits. Wider samples use float64. An equal grid
        returns the input.

    Notes
    -----
    Outer voxel faces keep their locations. With `step = native / work`,
    working index i samples native index `(i + .5) * step - .5`.
    Linear interpolation extends the nearest edge value. Shrinking
    axes are Gaussian filtered first with sigma `(step - 1) / 2` in
    native samples and reflective boundaries. No channel is interpolated
    with another. Intensity range and the distribution can change.
    """
    native_shape = image.shape[:-3] + image.shape[-2:]
    if native_shape == shape:
        return image
    _check_counts(image)
    narrow = image.dtype.itemsize <= 2 or (image.dtype.kind == "f" and image.dtype.itemsize == 4)
    dtype = np.float32 if narrow else np.float64
    step = np.asarray(native_shape, dtype=float) / shape
    sigma = np.maximum(0, (step - 1) / 2)
    downsample = np.any(sigma)
    output = np.empty((*shape[:-2], image.shape[-3], *shape[-2:]), dtype=dtype)
    for channel in range(image.shape[-3]):
        source = image[..., channel, :, :]
        if source.dtype.kind == "f" and source.dtype.itemsize == 2:
            source = source.astype(np.float32)
        if downsample:
            source = gaussian_filter(source, sigma, mode="reflect", output=dtype)
        affine_transform(source, step, (step - 1) / 2, order=1, mode="nearest",
                         output=output[..., channel, :, :], prefilter=False)
    if not (isfinite(output.min()) and isfinite(output.max())):
        raise FloatingPointError("Spatial interpolation produced nonfinite intensities.")
    return output


def restore_native_labels(raster, native_shape, min_size=0):
    """Select nearest working-grid labels at the native voxel centers.

    Parameters
    ----------
    raster : numpy.ndarray
        Nonnegative integer YX or ZYX model labels. Zero is background.
    native_shape : tuple of int
        Original spatial YX or ZYX dimensions.
    min_size : int, optional
        Minimum native pixel or voxel count per surviving instance.
        Zero or a negative value disables size filtering.

    Returns
    -------
    native : numpy.ndarray
        Native-grid labels. Remaining IDs are preserved.
    lost : int
        Count of instances with no native samples before size filtering.

    Notes
    -----
    Nearest-neighbor selection at a native center rounds a tie to
    the higher working index. Integer index arithmetic makes this
    rule independent of floating-point rounding in the coordinate map.
    Gathering labels preserves their integer values and geometry.
    """
    if raster.ndim not in (2, 3) or raster.ndim != len(native_shape):
        raise ValueError("Spatial reconstruction requires matching YX or ZYX dimensions.")
    if raster.dtype.kind not in "biu" or (raster.dtype.kind == "i" and raster.min() < 0):
        raise ValueError("Raster labels must be non-negative integers.")
    working_labels = np.unique(raster)
    indices = []
    for working, native in zip(raster.shape, native_shape):
        # floor((i + 1/2) * working / native) is the nearest working index.
        indices.append((2 * np.arange(native, dtype=np.int64) + 1) * working // (2 * native))
    native = raster[np.ix_(*indices)]
    labels, counts = np.unique(native, return_counts=True)
    lost = np.count_nonzero(working_labels) - np.count_nonzero(labels)
    if min_size > 0:
        _filter_small_labels(native, labels, counts, min_size)
    return native, lost


def _filter_small_labels(raster, labels, counts, min_size):
    """Remove positive IDs below the native site cutoff in place."""
    small = labels[(labels != 0) & (counts < min_size)]
    if len(small):
        raster[np.isin(raster, small)] = 0


def warn_spatial_loss(lost, time_index, mode):
    if lost:
        observation = "this observation" if time_index is None else f"observation {time_index} (zero-based)"
        warnings.warn(f"Spatial preprocessing dropped {lost} {mode} instance(s) at {observation} "
                      "with no samples on the native grid.", stacklevel=3)
