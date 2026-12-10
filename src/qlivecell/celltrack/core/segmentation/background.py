from numbers import Integral
from os import PathLike

import numpy as np

from ..tools.tools import check_channel_indices
from .illumination import _check_counts
from .temporal_background import _check_temporal_settings


_BACKGROUND_AXES = ("YX", "CYX", "ZYX", "ZCYX", "TYX", "TCYX", "TZYX", "TZCYX")


def check_background_args(args, spatial_shape, total_times, input_channels, channel_count, make_isotropic):
    """Validate background subtraction and map native targets to model inputs.

    Parameters
    ----------
    args : dict
        Background settings. The background is an array or .npy path.
        Background and optional weights have explicitly stated axes.
    spatial_shape : tuple of int or None
        Native ZYX shape when known.
    total_times : int or None
        Number of dense source observations when known.
    input_channels : sequence of int or None
        Native channel indices in model input order. Repetitions are
        retained. None uses the current image's channel indices.
    channel_count : int or None
        Native channel count when known.
    make_isotropic : bool
        Whether legacy Z resampling precedes preprocessing.

    Returns
    -------
    dict
        Validated settings. Arrays are viewed in TZCYX order with omitted
        axes expanded to length one. Supplied arrays are read only here.

    Raises
    ------
    ValueError
        If axes, units-related settings or the target mapping are invalid.
    """
    unknown = args.keys() - {"method", "scope", "target_channels", "background", "background_axes",
                             "weight", "weight_axes", "scale", "offset", "clip",
                             "source_channels", "percentile", "times", "tile_rows", "reference"}
    if unknown:
        raise ValueError(f"Unknown background_subtraction arguments: {unknown!r}.")
    scope = args.get("scope")
    if scope not in ("plane", "volume"):
        raise ValueError("background_subtraction requires scope='plane' or 'volume'.")
    if make_isotropic:
        raise ValueError("Native-grid background subtraction cannot be combined with make_isotropic.")
    targets = check_channel_indices(args.get("target_channels"),
                                    channel_count if channel_count is not None else np.iinfo(np.intp).max,
                                    "target_channels")
    if len(set(targets)) != len(targets):
        raise ValueError("target_channels must contain distinct native channels.")
    if input_channels is None:
        positions = [(channel, index) for index, channel in enumerate(targets)]
    else:
        if any(channel not in input_channels for channel in targets):
            raise ValueError("Every background target must be selected by input_channels.")
        positions = [(index, targets.index(channel)) for index, channel in enumerate(input_channels)
                     if channel in targets]

    background = args.get("background")
    background_axes = args.get("background_axes")
    source_channels = args.get("source_channels")
    temporal = {}
    reference = args.get("reference")
    if reference not in (None, "frame"):
        raise ValueError("Background reference must be 'frame' for a paired native channel.")
    if source_channels is None:
        if reference is not None or args.keys() & {"percentile", "times", "tile_rows"}:
            raise ValueError("A native background reference requires source_channels.")
        if isinstance(background, (str, PathLike)):
            if not str(background).lower().endswith(".npy"):
                raise ValueError("A background file must be a NumPy .npy array.")
            background = np.load(background, mmap_mode="r", allow_pickle=False)
        background = _background_array(background, background_axes, "background", spatial_shape,
                                       total_times, len(targets))
    else:
        if background is not None or background_axes is not None:
            raise ValueError("Choose supplied backgrounds or native source_channels.")
        source_channels = check_channel_indices(
            source_channels, channel_count if channel_count is not None else np.iinfo(np.intp).max,
            "source_channels",
        )
        if len(source_channels) not in (1, len(targets)):
            raise ValueError("Supply one source channel or one per target channel.")
        temporal = dict(source_channels=source_channels, reference=reference)
        if reference == "frame":
            if args.keys() & {"percentile", "times", "tile_rows"}:
                raise ValueError("The paired frame reference does not use temporal estimation settings.")
        else:
            percentile, times, tile_rows = _check_temporal_settings(
                args.get("percentile", 0), args.get("times"), args.get("tile_rows", 32), total_times,
            )
            temporal.update(percentile=percentile, times=times, tile_rows=tile_rows)

    weight = args.get("weight")
    weight_axes = args.get("weight_axes")
    if weight is not None or weight_axes is not None:
        weight = _background_array(weight, weight_axes, "weight", spatial_shape, total_times, len(targets))
        if weight.min() < 0 or weight.max() > 1:
            raise ValueError("Background weights must be in [0, 1].")

    scale = _background_coefficient(args.get("scale", 1.0), len(targets), "scale")
    offset = _background_coefficient(args.get("offset", 0.0), len(targets), "offset")
    clip = args.get("clip", False)
    if not isinstance(clip, (bool, np.bool_)):
        raise ValueError("background_subtraction clip must be boolean.")
    return dict(method="background_subtraction", scope=scope, positions=positions,
                background=background, background_axes=background_axes, weight=weight, weight_axes=weight_axes,
                scale=scale, offset=offset, clip=clip, **temporal)


def _background_array(array, axes, name, spatial_shape, total_times, target_count):
    if not isinstance(array, np.ndarray) or axes not in _BACKGROUND_AXES or array.ndim != len(axes):
        raise ValueError(f"{name} requires a numeric array and explicit axes from {_BACKGROUND_AXES}.")
    _check_counts(array)
    sizes = dict(zip(axes, array.shape))
    if "C" in sizes and sizes["C"] != target_count:
        raise ValueError(f"{name} C must have one entry per target channel.")
    if "T" in sizes and total_times is not None and sizes["T"] != total_times:
        raise ValueError(f"{name} T must have one entry per source observation.")
    if spatial_shape is not None and any(sizes[axis] != size for axis, size in zip("ZYX", spatial_shape)
                                         if axis in sizes and size is not None):
        raise ValueError(f"{name} does not match the native spatial shape.")
    return np.expand_dims(array, tuple(index for index, axis in enumerate("TZCYX") if axis not in axes))


def _background_coefficient(value, length, name):
    coefficient = np.asarray(value)
    _check_counts(coefficient)
    if coefficient.dtype.kind == "b" or coefficient.shape not in ((), (length,)):
        raise ValueError(f"Background {name} must be a finite scalar or one value per target channel.")
    return np.broadcast_to(coefficient, (length,)).astype(np.float64)


def _background_frame(array, axes, image, time_index, z_index):
    if "T" in axes:
        if (not isinstance(time_index, Integral) or isinstance(time_index, (bool, np.bool_))
                or not 0 <= time_index < array.shape[0]):
            raise ValueError("Background T requires a matching dense source time_index.")
        frame = array[time_index]
    else:
        frame = array[0]
    if frame.shape[-2:] != image.shape[-2:]:
        raise ValueError("Background YX does not match the image.")
    if image.ndim == 3:
        if "Z" in axes:
            if (not isinstance(z_index, Integral) or isinstance(z_index, (bool, np.bool_))
                    or not 0 <= z_index < frame.shape[0]):
                raise ValueError("A background with Z requires a matching plane z_index.")
            return frame[z_index]
        return frame[0]
    if "Z" in axes and image.shape[0] != frame.shape[0]:
        raise ValueError("Background Z does not match the image.")
    return frame


def background_subtraction(image, args, *, time_index=None, z_index=None, native_reference=None):
    """Subtract a calibrated additive background in the segmentation pipeline.

    Parameters
    ----------
    image : numpy.ndarray
        A CYX plane or ZCYX observation in the intensity units at this step.
    args : dict
        Resolved background settings. The correction at each target is
        `weight * (scale * background + offset)`. Scale converts reference
        values to target units and offset is in target units. Weight is
        dimensionless. An omitted weight equals one. With `clip=True`,
        negative residuals are set to zero on the target channels only.
    time_index : int, optional
        Dense zero-based observation index for an array with T.
    z_index : int, optional
        Native Z index when a CYX plane uses an array with Z.
    native_reference : numpy.ndarray or None, optional
        Corresponding unprocessed CYX plane or ZCYX observation in
        native channel order. Required for a paired frame reference.

    Returns
    -------
    numpy.ndarray
        Independent float64 image. Signed residuals are retained by
        default. Untargeted channels retain their numerical values.

    Notes
    -----
    An offset independent of the weight can be a separate subtraction
    step with an unweighted constant background. Supplied arrays and
    native source pixels are unchanged. Alignment and calibration are
    the caller's responsibility. Arithmetic uses float64 throughout.
    """
    if image.ndim not in (3, 4) or (args["scope"] == "volume" and image.ndim != 4):
        raise ValueError("Background subtraction requires CYX or ZCYX, with ZCYX for volume scope.")
    if any(position >= image.shape[-3] for position, _ in args["positions"]):
        raise ValueError("Background target mapping does not match the image channels.")
    _check_counts(image)
    paired_frame = args.get("reference") == "frame"
    if paired_frame:
        sources = args["source_channels"]
        if (native_reference is None or native_reference.ndim != image.ndim
                or native_reference.shape[:-3] != image.shape[:-3]
                or native_reference.shape[-2:] != image.shape[-2:]
                or max(sources) >= native_reference.shape[-3]):
            raise ValueError("Paired background subtraction requires the matching native reference channels and spatial grid.")
        background = native_reference
    else:
        if args["background"] is None:
            raise ValueError("Estimate the temporal background before applying the correction.")
        background_axes = args["background_axes"]
        background = _background_frame(args["background"], background_axes, image, time_index, z_index)
    weight_axes = args["weight_axes"]
    weight = None
    if weight_axes is not None:
        weight = _background_frame(args["weight"], weight_axes, image, time_index, z_index)

    output = image.astype(np.float64)
    correction = np.empty(output[..., 0, :, :].shape, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        for position, index in args["positions"]:
            channel = output[..., position, :, :]
            if paired_frame:
                reference = background[..., sources[index if len(sources) > 1 else 0], :, :]
                _check_counts(reference)
            else:
                reference = background[..., index if "C" in background_axes else 0, :, :]
            np.multiply(reference, args["scale"][index], out=correction, dtype=np.float64)
            correction += args["offset"][index]
            if weight is not None:
                correction *= weight[..., index if "C" in weight_axes else 0, :, :]
            np.subtract(channel, correction, out=channel)
            if args["clip"]:
                np.maximum(channel, 0, out=channel)
    return output
