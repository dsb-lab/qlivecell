from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tifffile import TiffFile, memmap

from ..tools.input_tools import _as_tzcyx, _read_tiff_pixels, _resolve_tiff_series
from ..tools.tools import check_channel_indices
from .illumination import _check_counts


def _check_temporal_settings(percentile, times, tile_rows, total_times):
    if (not isinstance(percentile, Real) or isinstance(percentile, (bool, np.bool_))
            or not 0 <= percentile <= 100):
        raise ValueError("Background percentile must be between 0 and 100.")
    if not isinstance(tile_rows, Integral) or isinstance(tile_rows, (bool, np.bool_)) or tile_rows < 1:
        raise ValueError("Background tile_rows must be a positive integer.")
    if times is not None:
        if not isinstance(times, (list, tuple, range, np.ndarray)):
            raise ValueError("Background times must be a sequence of dense observation indices.")
        if isinstance(times, np.ndarray) and times.ndim != 1:
            raise ValueError("Background times must be one-dimensional.")
        if len(times) == 0 or any(not isinstance(t, Integral) or isinstance(t, (bool, np.bool_))
                                 or t < 0 or (total_times is not None and t >= total_times) for t in times):
            raise ValueError("Background times must select valid dense observation indices.")
        times = tuple(int(t) for t in times)
        if len(set(times)) != len(times):
            raise ValueError("Background times must contain distinct observations.")
    return float(percentile), times, int(tile_rows)


def estimate_temporal_background(movie, source_channels, percentile=0, times=None, tile_rows=32):
    """Estimate a static background from a native time-lapse array.

    Parameters
    ----------
    movie : numpy.ndarray
        A TZCYX array or memory map. Use an explicit length-one Z axis
        for 2D observations. The array can be read-only.
    source_channels : sequence of int
        Zero-based native C indices in the desired output order.
    percentile : float, optional
        Exact percentile in [0, 100]. The default 0 is an incremental
        minimum. A value of 50 is the median.
    times : sequence of int or None, optional
        Distinct zero-based dense observation positions. None uses
        all observations. Native file numbering can start elsewhere.
    tile_rows : int, optional
        Number of rows to reduce together for each Z and C. Defaults to 32.

    Returns
    -------
    numpy.ndarray
        Independent ZCYX background. Minimum preserves source dtype.
        Other percentiles use float64 and NumPy's linear interpolation.

    Notes
    -----
    Estimated values use original counts and pixel coordinates. Targets
    are selected separately by the subtraction operation. Minimum keeps
    one output observation. The percentile workspace holds one float64
    temporal row block per Z and C, in addition to the output. Long
    stationary foreground can enter a temporal estimate. This operation
    does not register images or determine whether features are cells.
    Integer samples must lie in [-2**53, 2**53].
    """
    if not isinstance(movie, np.ndarray) or movie.ndim != 5 or not movie.size:
        raise ValueError("Temporal background estimation requires a nonempty TZCYX array.")
    channels = check_channel_indices(source_channels, movie.shape[2], "source_channels")
    percentile, times, tile_rows = _check_temporal_settings(percentile, times, tile_rows, len(movie))
    times = range(len(movie)) if times is None else times
    if percentile == 0:
        return _temporal_minimum((movie[t] for t in times), channels)

    _, slices, _, height, width = movie.shape
    result = np.empty((slices, len(channels), height, width), dtype=np.float64)
    block = np.empty((len(times), min(height, tile_rows), width), dtype=np.float64)
    for z in range(slices):
        for index, channel in enumerate(channels):
            for start in range(0, height, tile_rows):
                stop = min(start + tile_rows, height)
                tile = block[:, :stop - start]
                for i, t in enumerate(times):
                    samples = movie[t, z, channel, start:stop]
                    _check_counts(samples)
                    tile[i] = samples
                with np.errstate(over="raise", invalid="raise"):
                    result[z, index, start:stop] = np.percentile(
                        tile, percentile, axis=0, method="linear", overwrite_input=True,
                    )
    return result


def _temporal_minimum(frames, channels):
    frame = next(frames)
    shape, dtype = frame.shape, frame.dtype
    result = frame[:, channels]
    del frame
    _check_counts(result)
    for frame in frames:
        if frame.shape != shape or frame.dtype != dtype:
            raise ValueError("Temporal background reference observations must have consistent shape and dtype.")
        for index, channel in enumerate(channels):
            _check_counts(frame[:, channel])
            np.minimum(result[:, index], frame[:, channel], out=result[:, index])
        del frame
    return result


def _estimate_tiff_background(path, axes, image_files, channels, times, percentile, tile_rows):
    """Read native TIFF pixels without holding a decoded movie in memory."""
    if image_files is None:
        with TiffFile(path) as tif:
            series, file_axes = _resolve_tiff_series(tif, path, axes)
            if series.dataoffset is not None:
                try:
                    pixels = memmap(path, series=0, mode="r")
                except ValueError:
                    pixels = None
                if pixels is not None:
                    return estimate_temporal_background(_as_tzcyx(pixels, file_axes),
                                                        channels, percentile, times, tile_rows)
            with TemporaryDirectory(prefix="qlivecell-background-") as directory:
                pixels = series.asarray(out=str(Path(directory) / "movie"))
                result = estimate_temporal_background(_as_tzcyx(pixels, file_axes),
                                                      channels, percentile, times, tile_rows)
                del pixels
                return result

    times = range(len(image_files)) if times is None else times
    frames = (_read_tiff_pixels(image_files[t], axes)[0] for t in times)
    if percentile == 0:
        return _temporal_minimum(frames, channels)
    frame = next(frames)
    frame_shape, dtype = frame.shape, frame.dtype
    shape = (len(times), frame_shape[0], len(channels), *frame_shape[-2:])
    with TemporaryDirectory(prefix="qlivecell-background-") as directory:
        selected = np.memmap(Path(directory) / "selected", dtype=dtype, mode="w+", shape=shape)
        for index, channel in enumerate(channels):
            selected[0, :, index] = frame[:, channel]
        del frame
        for i in range(1, len(times)):
            frame = next(frames)
            if frame.shape != frame_shape or frame.dtype != dtype:
                raise ValueError("Temporal background reference observations must have consistent shape and dtype.")
            for index, channel in enumerate(channels):
                selected[i, :, index] = frame[:, channel]
            del frame
        result = estimate_temporal_background(selected, range(len(channels)), percentile, tile_rows=tile_rows)
        del selected
    return result


def prepare_temporal_backgrounds(operations, path, axes, image_files):
    """Resolve each distinct temporal estimate once before segmentation."""
    estimates = {}
    prepared = []
    for args in operations:
        if args["method"] == "background_subtraction" and args.get("percentile") is not None:
            channels = args["source_channels"]
            key = (tuple(channels), args["times"], args["percentile"])
            if key not in estimates:
                estimates[key] = _estimate_tiff_background(path, axes, image_files, channels,
                                                           args["times"], args["percentile"], args["tile_rows"])
            args = dict(args, background=estimates[key][None],
                        background_axes="ZCYX" if len(channels) > 1 else "ZYX")
        prepared.append(args)
    return prepared
