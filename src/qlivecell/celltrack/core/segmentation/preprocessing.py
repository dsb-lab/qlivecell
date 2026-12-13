from functools import partial
from numbers import Real

import numpy as np

from .anscombe import anscombe_transform
from .background import background_subtraction, check_background_args
from .channel_transforms import (
    channel_combination, check_channel_combination_args, check_spectral_unmixing_args, spectral_unmixing,
)
from .clahe import check_clahe_args, clahe
from .deconvolution import check_deconvolution_args, deconvolution
from .difference_of_gaussians import check_difference_of_gaussians_args, difference_of_gaussians
from .gaussian import check_gaussian_args, gaussian
from .gaussian_background import check_gaussian_background_args, gaussian_background
from .histogram_matching import check_histogram_matching_args, histogram_matching
from .illumination import (
    check_depth_attenuation_args, check_flat_field_args, check_illumination_args,
    depth_attenuation, flat_field_correction, multiplicative_illumination,
)
from .intensity import (
    check_gamma_args, check_intensity_clip_args, check_intensity_gain_args, check_inversion_args, check_sigmoid_args,
    dtype_range_to_float32, gamma_correction, intensity_clip, intensity_gain, intensity_inversion, sigmoid_correction,
)
from .local_percentile import check_local_percentile_args, local_percentile_normalizer
from .median import check_median_args, median
from .minmax import _apply_minmax, _minmax_bounds, minmax_normalizer
from .photobleaching import check_photobleaching_args, photobleaching_correction
from .rolling_ball import check_rolling_ball_args, rolling_ball
from .robust_zscore import robust_zscore_normalizer
from .spatial_resampling import SPATIAL_METHODS, check_spatial_resampling_args
from .stripes import check_stripe_args, stripe_removal
from .total_variation import check_total_variation_args, total_variation
from .unsharp_mask import check_unsharp_mask_args, unsharp_mask
from .white_tophat import black_tophat, check_tophat_args, white_tophat
from .zscore import _apply_zscore, _zscore_channel_stats, zscore_normalizer


def check_preprocessing_args(preprocessing_args, *, voxel_size=(None, None, None), spatial_shape=None,
                             total_times=None, input_channels=None, channel_count=None,
                             segment3D=None):
    """Resolve the ordered preprocessing settings before model inference.

    Parameters
    ----------
    preprocessing_args : list of dict or None
        Ordered operation settings. None or an empty list selects the
        identity pipeline. Each dictionary specifies a `method` and an
        explicit `scope` of `"plane"` or `"volume"`. For
        `stardist_normalizer`, `pmin` and `pmax` default to 3 and 99.8
        with `0 <= pmin < pmax <= 100`. The boolean `clip` defaults to
        False. `minmax_normalizer`, `zscore_normalizer` and
        `robust_zscore_normalizer` accept only `method` and `scope`.
        `anscombe_transform` accepts the same keys with plane scope.
        Filter parameters are validated by `check_gaussian_args`
        and `check_median_args`. Background subtraction settings are validated
        by `check_rolling_ball_args`, `check_gaussian_background_args`,
        `check_tophat_args` and `check_background_args`. `check_total_variation_args`
        validates the Chambolle solver settings.
        CLAHE and pointwise contrast settings are validated by
        `check_clahe_args`, `check_gamma_args`, `check_sigmoid_args`
        and `check_inversion_args`. Fixed intensity conversion
        uses `method` and `scope` only. Gain and fixed clipping settings are
        validated by `check_intensity_gain_args` and `check_intensity_clip_args`.
        Histogram references are validated by `check_histogram_matching_args`. `check_unsharp_mask_args`
        validates Gaussian scale and sharpening strength.
        `check_difference_of_gaussians_args` validates the paired Gaussian scales.
        `check_local_percentile_args` validates local normalization settings.
        `check_illumination_args` validates supplied gain fields and
        `check_flat_field_args` validates measured uniform and dark exposures.
        `check_depth_attenuation_args` validates measured ZC transmission.
        `check_photobleaching_args` validates measured TC retention.
        `check_stripe_args` validates additive scan-offset settings.
        `check_channel_combination_args` validates weighted channel sums.
        `check_spectral_unmixing_args` validates measured mixing coefficients.
        `check_deconvolution_args` validates the supplied PSF and iteration count.
    voxel_size : tuple of float or None, optional
        Resolved voxel sizes in micrometres in ZYX order. None marks unknown
        spacing on an axis. The default has unknown spacing on every axis.
    spatial_shape : tuple of int or None, optional
        Observation dimensions in ZYX order. When known, these dimensions
        allow singleton axes to be excluded from spatial filtering.
    total_times : int or None, optional
        Number of dense source observations for a temporal calibration.
    input_channels : sequence of int or None, optional
        Native model input order for background target mapping.
    channel_count : int or None, optional
        Native channel count when known.
    segment3D : bool or None, optional
        Whether inference is direct 3D. A spatial operation, if present,
        must be the last step. Volume resampling requires direct 3D.

    Returns
    -------
    list of dict
        Independent settings dictionaries in the specified order. Repeated
        operations are retained. Gaussian and median steps with no active
        axis are omitted as identities. Rolling ball and both top-hat operations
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
    for index, args in enumerate(preprocessing_args):
        if isinstance(args, dict) and args.get("method") in SPATIAL_METHODS:
            if index != len(preprocessing_args) - 1:
                raise ValueError("A single spatial preprocessing operation must be last.")
            operations.append(check_spatial_resampling_args(args, voxel_size, spatial_shape, segment3D))
            continue
        if not isinstance(args, dict) or args.get("method") not in (
                "stardist_normalizer", "minmax_normalizer", "zscore_normalizer", "gaussian",
                "median", "rolling_ball",
                "gaussian_background", "white_tophat", "clahe", "gamma_correction", "sigmoid_correction",
                "intensity_inversion", "robust_zscore_normalizer", "histogram_matching", "unsharp_mask",
                "difference_of_gaussians", "black_tophat", "anscombe_transform", "local_percentile_normalizer",
                "multiplicative_illumination", "flat_field_correction", "depth_attenuation",
                "photobleaching_correction", "stripe_removal", "channel_combination", "spectral_unmixing",
                "deconvolution", "background_subtraction", "total_variation",
                "dtype_range_to_float32", "intensity_gain", "intensity_clip"):
            raise ValueError("Each preprocessing operation must specify a supported method.")
        if args["method"] == "background_subtraction":
            if any(step["method"] in ("channel_combination", "spectral_unmixing") for step in operations):
                raise ValueError("Subtract backgrounds from native targets before channel transforms.")
            operations.append(check_background_args(args, spatial_shape, total_times, input_channels,
                                                    channel_count))
            continue
        if args["method"] == "total_variation":
            operations.append(check_total_variation_args(args))
            continue
        if args["method"] == "clahe":
            operations.append(check_clahe_args(args))
            continue
        if args["method"] == "gamma_correction":
            operations.append(check_gamma_args(args))
            continue
        if args["method"] == "sigmoid_correction":
            operations.append(check_sigmoid_args(args))
            continue
        if args["method"] == "intensity_inversion":
            operations.append(check_inversion_args(args))
            continue
        if args["method"] == "intensity_gain":
            operations.append(check_intensity_gain_args(args))
            continue
        if args["method"] == "intensity_clip":
            operations.append(check_intensity_clip_args(args))
            continue
        if args["method"] == "histogram_matching":
            operations.append(check_histogram_matching_args(args))
            continue
        if args["method"] == "unsharp_mask":
            operations.append(check_unsharp_mask_args(args, voxel_size, spatial_shape))
            continue
        if args["method"] == "difference_of_gaussians":
            operations.append(check_difference_of_gaussians_args(args, voxel_size, spatial_shape))
            continue
        if args["method"] == "local_percentile_normalizer":
            operations.append(check_local_percentile_args(args))
            continue
        if args["method"] == "multiplicative_illumination":
            operations.append(check_illumination_args(args, spatial_shape))
            continue
        if args["method"] == "flat_field_correction":
            operations.append(check_flat_field_args(args, spatial_shape))
            continue
        if args["method"] == "depth_attenuation":
            operations.append(check_depth_attenuation_args(args, spatial_shape))
            continue
        if args["method"] == "photobleaching_correction":
            operations.append(check_photobleaching_args(args, total_times))
            continue
        if args["method"] == "stripe_removal":
            operations.append(check_stripe_args(args))
            continue
        if args["method"] == "channel_combination":
            operations.append(check_channel_combination_args(args))
            continue
        if args["method"] == "spectral_unmixing":
            operations.append(check_spectral_unmixing_args(args))
            continue
        if args["method"] == "deconvolution":
            operations.append(check_deconvolution_args(args, spatial_shape))
            continue
        if args["method"] == "gaussian":
            operation = check_gaussian_args(args, voxel_size, spatial_shape)
            # An identity volume step would otherwise force materialization in 2D.
            if any(operation["sigma"]):
                operations.append(operation)
            continue
        if args["method"] == "median":
            operation = check_median_args(args, voxel_size, spatial_shape)
            if any(operation["radius"]):
                operations.append(operation)
            continue
        if args["method"] == "rolling_ball":
            operations.append(check_rolling_ball_args(args, voxel_size, spatial_shape))
            continue
        if args["method"] == "gaussian_background":
            operations.append(check_gaussian_background_args(args, voxel_size, spatial_shape))
            continue
        if args["method"] in ("white_tophat", "black_tophat"):
            operations.append(check_tophat_args(args, voxel_size, spatial_shape))
            continue
        if args["method"] in ("minmax_normalizer", "zscore_normalizer", "robust_zscore_normalizer",
                              "anscombe_transform", "dtype_range_to_float32"):
            method = args["method"]
            unknown = args.keys() - {"method", "scope"}
            if unknown:
                raise ValueError(f"Unknown {method} arguments: {unknown!r}.")
            if args.get("scope") not in ("plane", "volume"):
                raise ValueError(f"{method} requires scope='plane' or scope='volume'.")
            if method == "anscombe_transform" and args["scope"] != "plane":
                raise ValueError("anscombe_transform requires scope='plane'.")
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
    return normalize(image, np.float64(pmin), np.float64(pmax), axis=axes, clip=clip)


def preprocess_image(image, operations, *, time_index=None, z_index=None, native_reference=None, _kernels=None):
    """Run validated preprocessing operations on an already selected image.

    Parameters
    ----------
    image : numpy.ndarray
        CYX plane or ZCYX observation. Volume operations require ZCYX.
    operations : sequence of dict
        Settings returned by `check_preprocessing_args`. Each step consumes
        the output of the preceding step, including repeated operations.
    time_index : int or None, optional
        Dense source observation index for time-dependent corrections.
    z_index : int or None, optional
        Native index of a CYX plane for Z-dependent backgrounds.
    native_reference : numpy.ndarray or None, optional
        Aligned native channels for paired frame background subtraction.
    _kernels : dict or None, optional
        Temporary kernel and footprint workspace shared within an observation.

    Returns
    -------
    numpy.ndarray
        Image after the ordered sequence, on the same spatial grid.
        Channel combination changes the number of model input channels.
        An empty sequence returns the input object and dtype. Otherwise
        the final operation determines the dtype. Each implemented
        operation leaves its own input intact.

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
        elif args["method"] == "zscore_normalizer":
            image = zscore_normalizer(image, args["scope"])
        elif args["method"] == "robust_zscore_normalizer":
            image = robust_zscore_normalizer(image, args["scope"])
        elif args["method"] == "anscombe_transform":
            image = anscombe_transform(image)
        elif args["method"] == "clahe":
            image = clahe(image, args["scope"], args["kernel_size"], args["clip_limit"], args["nbins"])
        elif args["method"] == "gamma_correction":
            image = gamma_correction(image, args["gamma"])
        elif args["method"] == "sigmoid_correction":
            image = sigmoid_correction(image, args["cutoff"], args["gain"])
        elif args["method"] == "intensity_inversion":
            image = intensity_inversion(image, args["low"], args["high"])
        elif args["method"] == "dtype_range_to_float32":
            image = dtype_range_to_float32(image)
        elif args["method"] == "intensity_gain":
            image = intensity_gain(image, args["gain"])
        elif args["method"] == "intensity_clip":
            image = intensity_clip(image, args["lower"], args["upper"])
        elif args["method"] == "histogram_matching":
            image = histogram_matching(image, args["scope"], args["reference"])
        elif args["method"] == "unsharp_mask":
            image = unsharp_mask(image, args["scope"], args["sigma"], args["truncate"], args["mode"],
                                 args["cval"], args["amount"])
        elif args["method"] == "difference_of_gaussians":
            image = difference_of_gaussians(image, args["scope"], args["low_sigma"], args["high_sigma"],
                                            args["truncate"], args["mode"], args["cval"])
        elif args["method"] == "local_percentile_normalizer":
            image = local_percentile_normalizer(image, args["scope"], args["radius"], args["pmin"],
                                                args["pmax"], args["min_span"])
        elif args["method"] == "multiplicative_illumination":
            image = multiplicative_illumination(image, args["scope"], args["gain"])
        elif args["method"] == "flat_field_correction":
            image = flat_field_correction(image, args["scope"], args["gain"], args["dark"])
        elif args["method"] == "depth_attenuation":
            image = depth_attenuation(image, args["transmission"])
        elif args["method"] == "photobleaching_correction":
            image = photobleaching_correction(image, args["retention"], time_index)
        elif args["method"] == "stripe_removal":
            image = stripe_removal(image, args["direction"], args["radius"])
        elif args["method"] == "channel_combination":
            image = channel_combination(image, args["weights"])
        elif args["method"] == "spectral_unmixing":
            image = spectral_unmixing(image, args["inverse"])
        elif args["method"] == "deconvolution":
            image = deconvolution(image, args["scope"], args["psf"], args["num_iter"])
        elif args["method"] == "total_variation":
            image = total_variation(image, args["scope"], args["weight"], args["eps"], args["max_num_iter"])
        elif args["method"] == "gaussian":
            image = gaussian(image, args["scope"], args["sigma"], args["truncate"], args["mode"], args["cval"])
        elif args["method"] == "background_subtraction":
            image = background_subtraction(image, args, time_index=time_index, z_index=z_index,
                                           native_reference=native_reference)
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
        elif args["method"] == "black_tophat":
            if _kernels is None:
                _kernels = {}
            image = black_tophat(image, args["scope"], args["radius"], args["mode"], args["cval"], _kernels)
        else:
            raise ValueError(f"Unsupported preprocessing method {args['method']!r}.")
    return image


def preprocess_planes(stack, channels, operations, *, time_index=None, native_reference=None):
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
    time_index : int or None, optional
        Dense source observation index for time-dependent corrections.
    native_reference : numpy.ndarray or None, optional
        Aligned ZCYX observation with the unprocessed native channels.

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
    selected observation. When the last volume step is percentile, min-max or Z-score
    normalization, compute its statistics on that prefix once per channel
    and apply them to each plane. Otherwise materialize that volume
    step's output. Subsequent plane operations follow in order. The
    input stack is unchanged and each local plane reference is released
    when iteration advances. Rolling ball kernels and top-hat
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
    if any(args["method"] in ("rolling_ball", "white_tophat", "black_tophat") for args in operations):
        process = partial(preprocess_image, _kernels={})
    has_background = any(args["method"] == "background_subtraction" for args in operations)
    paired_frame = any(args["method"] == "background_subtraction" and args.get("reference") == "frame"
                       for args in operations)
    if paired_frame and native_reference is None:
        raise ValueError("Paired background subtraction requires a native reference.")
    if has_background or any(args["method"] == "photobleaching_correction" for args in operations):
        process = partial(process, time_index=time_index)

    last_volume = -1
    for index, args in enumerate(operations):
        if args["scope"] == "volume":
            last_volume = index

    stream_normalization = None
    if last_volume >= 0:
        args = operations[last_volume]
        if args["method"] in ("stardist_normalizer", "minmax_normalizer", "zscore_normalizer"):
            stream_normalization = args["method"]
        # Materialize through the last volume step unless its normalization can be streamed.
        end = last_volume if stream_normalization else last_volume + 1
        if end > 0:
            if channels is not None:
                stack = stack[:, channels]
                channels = None
            if paired_frame:
                stack = process(stack, operations[:end], native_reference=native_reference)
            else:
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

    elif stream_normalization == "zscore_normalizer":
        selected = range(stack.shape[1]) if channels is None else channels
        stats = {channel: _zscore_channel_stats(stack[:, channel]) for channel in dict.fromkeys(selected)}

    for z in range(stack.shape[0]):
        plane = stack[z] if channels is None else stack[z, channels]
        if stream_normalization == "stardist_normalizer":
            plane = normalize_mi_ma(plane, bounds[0], bounds[1], clip=clip)
        elif stream_normalization == "minmax_normalizer":
            plane = _apply_minmax(plane, minimum, maximum)
        elif stream_normalization == "zscore_normalizer":
            output = np.empty(plane.shape, dtype=np.result_type(np.float32, plane.dtype))
            for i, channel in enumerate(selected):
                output[i] = _apply_zscore(plane[i], stats[channel])
            plane = output
            del output
        if paired_frame:
            yield process(plane, operations, z_index=z, native_reference=native_reference[z])
        elif has_background:
            yield process(plane, operations, z_index=z)
        else:
            yield process(plane, operations)
        del plane
