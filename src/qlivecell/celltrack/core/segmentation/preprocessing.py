from functools import partial
from numbers import Real

import numpy as np

from .gaussian import check_gaussian_args, gaussian
from .gaussian_background import check_gaussian_background_args, gaussian_background
from .median import check_median_args, median
from .minmax import _apply_minmax, _minmax_bounds, minmax_normalizer
from .rolling_ball import check_rolling_ball_args, rolling_ball
from .white_tophat import check_white_tophat_args, white_tophat


def check_preprocessing_args(preprocessing_args, *, voxel_size=(None, None, None), spatial_shape=None,
                             make_isotropic=False):
    """Resolve the ordered preprocessing settings before model inference.

    Parameters
    ----------
    preprocessing_args : list of dict or None
        Ordered operation settings. None or an empty list selects the
        identity pipeline. Each dictionary specifies a `method` and an
        explicit `scope` of `"plane"` or `"volume"`. For
        `stardist_normalizer`, `pmin` and `pmax` default to 3 and 99.8
        with `0 <= pmin < pmax <= 100`. The boolean `clip` defaults to
        False. `minmax_normalizer` accepts only `method` and `scope`.
        Filter parameters are validated by `check_gaussian_args`
        and `check_median_args`. Background subtraction settings are validated
        by `check_rolling_ball_args`, `check_gaussian_background_args` and
        `check_white_tophat_args`.
    voxel_size : tuple of float or None, optional
        Resolved voxel sizes in micrometres in ZYX order. None marks unknown
        spacing on an axis. The default has unknown spacing on every axis.
    spatial_shape : tuple of int or None, optional
        Observation dimensions in ZYX order. When known, these dimensions
        allow singleton axes to be excluded from spatial filtering.
    make_isotropic : bool, optional
        Whether legacy Z resampling precedes preprocessing. Defaults to False.

    Returns
    -------
    list of dict
        Independent settings dictionaries in the specified order. Repeated
        operations are retained. Gaussian and median steps with no active
        axis are omitted as identities. Rolling ball and white top-hat
        require a neighbouring spatial sample. The caller's configuration is unchanged.

    Raises
    ------
    ValueError
        If the configuration or an operation's settings are invalid.
    """
    if preprocessing_args is None:
        return []
    if not isinstance(preprocessing_args, list):
        raise ValueError("preprocessing_args must be a list of operation dictionaries.")

    operations = []
    for args in preprocessing_args:
        if not isinstance(args, dict) or args.get("method") not in (
                "stardist_normalizer", "minmax_normalizer", "gaussian", "median", "rolling_ball",
                "gaussian_background", "white_tophat"):
            raise ValueError("Each preprocessing operation must specify a supported method.")
        if args["method"] == "gaussian":
            operation = check_gaussian_args(args, voxel_size, spatial_shape, make_isotropic)
            # An identity volume step would otherwise force materialization in 2D.
            if any(operation["sigma"]):
                operations.append(operation)
            continue
        if args["method"] == "median":
            operation = check_median_args(args, voxel_size, spatial_shape, make_isotropic)
            if any(operation["radius"]):
                operations.append(operation)
            continue
        if args["method"] == "rolling_ball":
            operations.append(check_rolling_ball_args(args, voxel_size, spatial_shape, make_isotropic))
            continue
        if args["method"] == "gaussian_background":
            operations.append(check_gaussian_background_args(args, voxel_size, spatial_shape, make_isotropic))
            continue
        if args["method"] == "white_tophat":
            operations.append(check_white_tophat_args(args, voxel_size, spatial_shape, make_isotropic))
            continue
        if args["method"] == "minmax_normalizer":
            unknown = args.keys() - {"method", "scope"}
            if unknown:
                raise ValueError(f"Unknown minmax_normalizer arguments: {unknown!r}.")
            if args.get("scope") not in ("plane", "volume"):
                raise ValueError("minmax_normalizer requires scope='plane' or scope='volume'.")
            operations.append(args.copy())
            continue

        unknown = args.keys() - {"method", "scope", "pmin", "pmax", "clip"}
        if unknown:
            raise ValueError(f"Unknown stardist_normalizer arguments: {unknown!r}.")

        scope = args.get("scope")
        if scope not in ("plane", "volume"):
            raise ValueError("stardist_normalizer requires scope='plane' or scope='volume'.")
        pmin, pmax = args.get("pmin", 3), args.get("pmax", 99.8)
        if (not isinstance(pmin, Real) or not isinstance(pmax, Real)
                or isinstance(pmin, bool) or isinstance(pmax, bool)
                or not 0 <= pmin < pmax <= 100):
            raise ValueError("stardist_normalizer requires 0 <= pmin < pmax <= 100.")
        clip = args.get("clip", False)
        if not isinstance(clip, bool):
            raise ValueError("stardist_normalizer clip must be True or False.")
        operations.append(dict(method=args["method"], scope=scope, pmin=float(pmin),
                               pmax=float(pmax), clip=clip))

    return operations


def stardist_normalizer(image, scope, pmin, pmax, clip):
    """Scale each selected fluorescence channel by spatial percentiles.

    Parameters
    ----------
    image : numpy.ndarray
        A CYX plane or ZCYX observation. Plane scope can also take a single
        YX image. Pass one time point at a time.
    scope : {"plane", "volume"}
        Compute bounds over YX independently for every Z slice and channel
        in plane scope. In volume scope, compute bounds over ZYX for each
        channel of a ZCYX observation.
    pmin, pmax : float
        Lower and upper percentiles in the range [0, 100], with pmin < pmax.
        The preprocessing configuration defaults are 3 and 99.8.
    clip : bool
        Clip values to [0, 1] if True. The configuration defaults to False.

    Returns
    -------
    numpy.ndarray
        Independent float32 array with the same shape. CSBDeep subtracts
        the lower percentile and divides by the percentile span plus
        1e-20 using float32 arithmetic. Values can exceed [0, 1] with
        clipping disabled.

    Notes
    -----
    Finite constant regions with identical representable bounds map to
    zero. Non-finite input can propagate through the percentile bounds
    and the output, following NumPy and CSBDeep. The input is unchanged.
    This operation is available independently of the segmentation backend.

    See Also
    --------
    csbdeep.utils.normalize : Percentile scaling used by this operation.
    """
    from csbdeep.utils import normalize

    axes = (-2, -1) if scope == "plane" else (0, 2, 3)
    return normalize(image, pmin, pmax, axis=axes, clip=clip)


def preprocess_image(image, operations, *, _kernels=None):
    """Run validated preprocessing operations on an already selected image.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane or ZCYX observation. Volume operations require ZCYX.
    operations : sequence of dict
        Settings returned by `check_preprocessing_args`. Each step consumes
        the output of the preceding step, including repeated operations.
    _kernels : dict or None, optional
        Temporary kernel and footprint workspace shared within an observation.

    Returns
    -------
    numpy.ndarray
        Same-shaped image after the ordered sequence. An empty sequence
        returns the input object and dtype. Otherwise the final operation
        determines the dtype. Each implemented operation leaves its own
        input intact.

    Raises
    ------
    ValueError
        If an operation is unsupported or filtering encounters invalid image
        values or padding.
    TypeError
        If filtering encounters an unsupported image dtype.
    FloatingPointError
        If background subtraction overflows its working dtype.
    """
    for args in operations:
        if args["method"] == "stardist_normalizer":
            image = stardist_normalizer(image, args["scope"], args["pmin"], args["pmax"], args["clip"])
        elif args["method"] == "minmax_normalizer":
            image = minmax_normalizer(image, args["scope"])
        elif args["method"] == "gaussian":
            image = gaussian(image, args["scope"], args["sigma"], args["truncate"], args["mode"], args["cval"])
        elif args["method"] == "gaussian_background":
            image = gaussian_background(image, args["scope"], args["sigma"], args["truncate"],
                                        args["mode"], args["cval"], args["clip"])
        elif args["method"] == "median":
            image = median(image, args["scope"], args["radius"], args["mode"], args["cval"])
        elif args["method"] == "rolling_ball":
            if _kernels is None:
                _kernels = {}
            image = rolling_ball(image, args["scope"], args["radius"], args["kernel_height"], _kernels)
        elif args["method"] == "white_tophat":
            if _kernels is None:
                _kernels = {}
            image = white_tophat(image, args["scope"], args["radius"], args["mode"], args["cval"], _kernels)
        else:
            raise ValueError(f"Unsupported preprocessing method {args['method']!r}.")
    return image


def preprocess_planes(stack, channels, operations):
    """Yield preprocessed CYX planes for independent 2D inference.

    Parameters
    ----------
    stack : numpy.ndarray
        ZCYX observation for one time point.
    channels : list of int or None
        Indices into C, in model input order. Repeats are preserved. None
        uses all channels of the supplied stack in their current order.
    operations : sequence of dict
        Validated settings in execution order.

    Yields
    ------
    numpy.ndarray
        A CYX array for each Z index. Its dtype follows the executed
        operations, or matches the input for an empty sequence. A plane
        can share reference memory if it comes directly from a view.

    Notes
    -----
    A plane-only pipeline processes one selected plane at a time. If the
    sequence has a volume step, first complete any required prefix on a
    selected observation. When the last volume step is percentile or min-max
    normalization, compute its bounds on that prefix once per channel
    and apply them to each plane. Otherwise materialize that volume
    step's output. Subsequent plane operations follow in order. The
    input stack is unchanged and each local plane reference is released
    when iteration advances. Rolling ball kernels and white top-hat
    footprints are reused within the observation.

    Raises
    ------
    ValueError
        If an operation is unsupported or filtering encounters
        invalid image values or padding.
    TypeError
        If filtering encounters an unsupported image dtype.
    FloatingPointError
        If background subtraction overflows its working dtype.

    See Also
    --------
    csbdeep.utils.normalize_mi_ma : Apply precomputed percentile bounds.
    """
    process = preprocess_image
    if any(args["method"] in ("rolling_ball", "white_tophat") for args in operations):
        process = partial(preprocess_image, _kernels={})

    last_volume = -1
    for index, args in enumerate(operations):
        if args["scope"] == "volume":
            last_volume = index

    stream_normalization = None
    if last_volume >= 0:
        args = operations[last_volume]
        if args["method"] in ("stardist_normalizer", "minmax_normalizer"):
            stream_normalization = args["method"]
        # Materialize through the last volume step unless its normalization can be streamed.
        end = last_volume if stream_normalization else last_volume + 1
        if end > 0:
            if channels is not None:
                stack = stack[:, channels]
                channels = None
            stack = process(stack, operations[:end])
        operations = operations[last_volume + 1:]

    if stream_normalization == "stardist_normalizer":
        from csbdeep.utils import normalize_mi_ma

        selected = range(stack.shape[1]) if channels is None else channels
        bounds = np.empty((2, len(selected), 1, 1), dtype=np.float32)
        for i, channel in enumerate(selected):
            bounds[:, i, 0, 0] = np.percentile(stack[:, channel], (args["pmin"], args["pmax"]))
        clip = args["clip"]
    elif stream_normalization == "minmax_normalizer":
        if channels is None:
            minimum, maximum = _minmax_bounds(stack, (0, 2, 3))
            minimum, maximum = minimum[0], maximum[0]
        else:
            bounds = {channel: _minmax_bounds(stack[:, channel], None) for channel in dict.fromkeys(channels)}
            minimum = np.array([bounds[channel][0].item() for channel in channels], dtype=stack.dtype)[:, None, None]
            maximum = np.array([bounds[channel][1].item() for channel in channels], dtype=stack.dtype)[:, None, None]

    for z in range(stack.shape[0]):
        plane = stack[z] if channels is None else stack[z, channels]
        if stream_normalization == "stardist_normalizer":
            plane = normalize_mi_ma(plane, bounds[0], bounds[1], clip=clip)
        elif stream_normalization == "minmax_normalizer":
            plane = _apply_minmax(plane, minimum, maximum)
        yield process(plane, operations)
        del plane
