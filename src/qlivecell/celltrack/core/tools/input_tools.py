from datetime import datetime, timedelta
import json
import os
import re
from string import Formatter
from xml.etree import ElementTree

import numpy as np
from numba import njit
from tifffile import TiffFile, TiffFileError

from .experiment_calibration import _DATASET_MANIFEST, _normalize_elapsed_times
from .tiff_calibration import _ome_spatial_metadata, extract_tiff_calibration


_TIFF_SUFFIXES = (".tif", ".tiff")
_TIFF_AXES = "TZCYX"
_OME_OUTPUT_DTYPES = ("uint8", "uint16", "uint32", "int8", "int16", "int32", "float32", "float64")


def _time_filename_pattern(name_format):
    pattern = ""
    number_fields = 0
    for literal, field, _, conversion in Formatter().parse(name_format):
        pattern += re.escape(literal)
        if field is not None:
            if field not in ("", "0") or conversion is not None:
                raise ValueError("name_format must contain one positional time-point field.")
            pattern += r"([0-9]+)"
            number_fields += 1
    if number_fields != 1:
        raise ValueError("name_format must contain one positional time-point field.")
    return re.compile(pattern)


def resolve_image_files(path_data, name_format="{}"):
    """Return directory TIFF paths and their numerical IDs in source order.

    Paths and IDs share the same dense index. A single TIFF returns
    (None, None), since its time points are positions within the file.
    """
    path_data = os.path.abspath(path_data)
    if os.path.isfile(path_data):
        if os.path.splitext(path_data)[1].lower() not in _TIFF_SUFFIXES:
            raise ValueError(f"{path_data}: expected a .tif or .tiff input file.")
        return None, None

    pattern = _time_filename_pattern(name_format)

    entries = []
    with os.scandir(path_data) as files:
        for file in files:
            stem, suffix = os.path.splitext(file.name)
            if suffix.lower() not in _TIFF_SUFFIXES:
                continue
            match = pattern.fullmatch(stem)
            # A supplied pattern can include a literal .ome suffix.
            if match is None and stem.lower().endswith(".ome"):
                match = pattern.fullmatch(stem[:-4])
            if match is not None and file.is_file():
                entries.append((int(match.group(1)), file.path))

    if not entries:
        raise ValueError(f"{path_data}: no TIFF files match name_format {name_format!r}.")
    entries.sort()
    for i in range(1, len(entries)):
        previous, previous_path = entries[i - 1]
        current, current_path = entries[i]
        if current == previous:
            raise ValueError(f"Duplicate TIFF identifier {current}: {previous_path} and {current_path}.")
        if current != previous + 1:
            raise ValueError(
                f"{path_data}: TIFF identifiers must be consecutive. "
                f"Found {previous} followed by {current}."
            )

    return [path for _, path in entries], [index for index, _ in entries]


def _resolve_segmentation_files(path, name_format, source_indices):
    """Return one segmentation path per acquisition index in source order.

    The format matches filenames without opening them. Its one decimal
    field accepts any digit width. A supported final extension restricts
    matches to that extension. A stem-only format can match NPY or TIFF.
    """
    path = os.fsdecode(path)
    if name_format is None:
        raise ValueError(f"{path}: supply name_format for a segmentation directory.")
    if not isinstance(name_format, str):
        raise TypeError("Segmentation name_format must be a string.")
    if os.path.basename(name_format) != name_format or "\0" in name_format:
        raise ValueError("Segmentation name_format must describe a filename in the directory.")
    for _, field, spec, _ in Formatter().parse(name_format):
        if field is not None and re.fullmatch(r"[0-9]*d?", spec) is None:
            raise ValueError("Segmentation name_format must use a decimal time-point field.")

    suffixes = (".npy", *_TIFF_SUFFIXES)
    stem_format, suffix = os.path.splitext(name_format)
    suffix = suffix.lower()
    explicit_suffix = suffix in suffixes
    pattern = _time_filename_pattern(stem_format if explicit_suffix else name_format)

    files = {}
    with os.scandir(path) as entries:
        for entry in entries:
            stem, extension = os.path.splitext(entry.name)
            extension = extension.lower()
            if extension not in suffixes or (explicit_suffix and extension != suffix):
                continue
            match = pattern.fullmatch(stem)
            if (match is None and not explicit_suffix and extension in _TIFF_SUFFIXES
                    and stem.lower().endswith(".ome")):
                match = pattern.fullmatch(stem[:-4])
            if match is None or not entry.is_file():
                continue
            index = int(match.group(1))
            if index in files:
                raise ValueError(f"{path}: duplicate segmentation index {index}: {files[index]} and {entry.path}.")
            files[index] = entry.path

    if not files:
        raise ValueError(f"{path}: no segmentation files match name_format {name_format!r}.")
    source_indices = list(source_indices)
    missing = [index for index in source_indices if index not in files]
    unexpected = sorted(files.keys() - set(source_indices))
    if missing or unexpected:
        raise ValueError(
            f"{path}: segmentation filenames do not match the acquisition source indices. "
            f"Missing indices: {missing}. Unexpected indices: {unexpected}."
        )
    return [files[index] for index in source_indices]


def get_file_names(path_data):
    files = os.listdir(path_data)
    return files


def get_file_name(
    path_data, f, allow_file_fragment=False, return_files=False, return_name=False
):
    """
    Parameters
    ----------
    path_data : str
        The path to the directory containing `f`
    f : int, str or list(str)
        if int returns the `f` element in path_data
        if str returns path_data/emb

    Returns
    -------
    file, name
        full file path and file name.
    """
    files = os.listdir(path_data)
    fid = -1

    if isinstance(f, str):
        for i, file in enumerate(files):
            if allow_file_fragment:
                if f in file:
                    fid = i
            else:
                if f == file:
                    fid = i

        if fid == -1:
            if allow_file_fragment:
                raise Exception(
                    "given file name extract is not present in any file name of the given directory"
                )
            else:
                raise Exception("given file name is not present in the given directory")
    else:
        if hasattr(f, "__iter__"):
            if not allow_file_fragment:
                raise Exception(
                    "using a list as a file name or fragment is only allowed under allow_file_fragment=True"
                )
            possible_files = []
            for sub_f in f:
                possible_files.append([])
                for i, file in enumerate(files):
                    if sub_f in file:
                        possible_files[-1].append(i)

            final_files = set(possible_files[0])
            for l in possible_files[1:]:
                final_files &= set(l)

            # Converting to list
            final_files = list(final_files)

            if len(final_files) == 0:
                raise Exception(
                    "given combination of file name extracts is not present in any file name of the given directory"
                )
            elif len(final_files) > 1:
                raise Exception(
                    "given combination of file name extracts is present in more than 1 file"
                )
            else:
                fid = final_files[0]
        else:
            fid = f

    if fid > len(files):
        raise Exception("given file index is greater than number of files")

    file = files[fid]
    if return_files:
        if return_name:
            fname = file.split(".")[0]
            return file, files, fname
        else:
            return file, files

    if return_name:
        fname = file.split(".")[0]
        return file, fname
    else:
        return file


def _check_ome_file_references(tif, path):
    try:
        root = ElementTree.fromstring(tif.ome_metadata)
    except ElementTree.ParseError as exc:
        raise ValueError(f"{path}: could not decode TIFF axis metadata.") from exc

    companion = root.find("{*}BinaryOnly")
    if companion is not None:
        filename = companion.get("MetadataFile")
        raise ValueError(f"{path}: external OME metadata ({filename!r}) is unsupported.")

    local_uuid = root.get("UUID")
    # Match the traversal and UUID identity used by tifffile during series discovery.
    for image in root:
        if not image.tag.endswith("Image"):
            continue
        for pixels in image:
            if not pixels.tag.endswith("Pixels"):
                continue
            for data in pixels:
                if not data.tag.endswith("TiffData"):
                    continue
                for reference in data:
                    if not reference.tag.endswith("UUID"):
                        continue
                    filename = reference.get("FileName", "")
                    if (local_uuid is None and reference.text is not None
                            and filename.lower() == tif.filename.lower()):
                        local_uuid = reference.text
                    if reference.text is None or reference.text != local_uuid:
                        dependency = filename or reference.text
                        raise ValueError(
                            f"{path}: linked multifile OME-TIFF is unsupported ({dependency!r}). "
                            "Use a self-contained TIFF or a directory of independent TIFF observations."
                        )
                    break


def _resolve_tiff_series(tif, path_to_file, axes):
    if tif.is_ome:
        _check_ome_file_references(tif, path_to_file)
    if len(tif.series) != 1:
        raise ValueError(f"{path_to_file}: expected one TIFF image series.")
    series = tif.series[0]
    series_axes = series.axes

    if series.kind in ("generic", "uniform") and (tif.is_imagej or tif.is_ome or tif.is_shaped):
        raise ValueError(f"{path_to_file}: could not decode TIFF axis metadata.")
    if series.kind == "shaped":
        declared_axes = tif.shaped_metadata[0].get("axes")
        if declared_axes is not None and declared_axes != series_axes:
            raise ValueError(f"{path_to_file}: declared axes do not match the TIFF series.")
    if series.kind == "imagej":
        order = tif.imagej_metadata.get("order", "czt").lower()
        if order != "default" and sorted(order) != ["c", "t", "z"]:
            raise ValueError(f"{path_to_file}: unsupported ImageJ axis order {order!r}.")

    # Tifffile uses I and Q for dimensions without an identified axis.
    if any(axis not in _TIFF_AXES + "IQ" for axis in series_axes):
        raise ValueError(f"{path_to_file}: unsupported TIFF axes {series_axes!r}.")
    if axes is None:
        if "I" in series_axes or "Q" in series_axes:
            raise ValueError(
                f"{path_to_file}: ambiguous TIFF axes {series_axes!r}. "
                "Specify axes for the decoded series, such as 'ZYX' or 'TYX'."
            )
        axes = series_axes
    if (not isinstance(axes, str) or len(axes) != len(series.shape)
            or len(set(axes)) != len(axes) or "Y" not in axes or "X" not in axes
            or any(axis not in _TIFF_AXES for axis in axes)):
        raise ValueError(f"{path_to_file}: invalid axes {axes!r} for shape {series.shape}.")
    if any(old not in "IQ" and old != new for old, new in zip(series_axes, axes)):
        raise ValueError(f"{path_to_file}: axes {axes!r} conflict with TIFF axes {series_axes!r}.")
    return series, axes


def _decode_tiff_5D(tif, series, axes, path):
    hyperstack = tif.asarray(series=series)
    if hyperstack.shape != series.shape:
        raise ValueError(f"{path}: decoded pixels do not match the TIFF series shape.")
    return _as_tzcyx(hyperstack, axes)


def _as_tzcyx(hyperstack, axes):
    """Reorder identified TIFF axes and insert absent singleton axes."""
    order = [axes.index(axis) for axis in _TIFF_AXES if axis in axes]
    missing = tuple(i for i, axis in enumerate(_TIFF_AXES) if axis not in axes)
    return np.expand_dims(hyperstack.transpose(order), axis=missing)


def _read_tiff_pixels(path, axes):
    with TiffFile(path) as tif:
        series, file_axes = _resolve_tiff_series(tif, path, axes)
        return _decode_tiff_5D(tif, series, file_axes, path)


def _read_segmentation_file(path, axes):
    """Return a native label array and its axes without pixel conversion.

    NPY arrays are memory-mapped read-only and use the supplied axes, if any.
    TIFF pixels are decoded from one series into memory. The supplied axes
    must agree with identified TIFF axes. Only native labels in YX, ZYX, TYX
    or TZYX order are supported.
    """
    path = os.fsdecode(path)
    if os.path.isdir(path):
        raise ValueError(f"{path}: pass an explicit segmentation file or an ordered iterable of files.")
    extension = os.path.splitext(path)[1].lower()
    if extension == ".npy":
        try:
            raster = np.load(path, mmap_mode="r", allow_pickle=False)
        except (ValueError, EOFError) as exc:
            raise ValueError(f"{path}: could not read NPY segmentation: {exc}") from exc
        if not isinstance(raster, np.ndarray):
            raster.close()
            raise ValueError(f"{path}: expected one NPY array.")
        return raster, axes
    if extension not in _TIFF_SUFFIXES:
        raise ValueError(f"{path}: expected a .npy, .tif or .tiff segmentation file.")

    try:
        with TiffFile(path) as tif:
            series, file_axes = _resolve_tiff_series(tif, path, axes)
            if file_axes not in ("YX", "ZYX", "TYX", "TZYX"):
                raise ValueError(f"{path}: segmentation TIFF axes must be YX, ZYX, TYX or TZYX, found {file_axes!r}.")
            if len(series.levels) != 1:
                raise ValueError(f"{path}: pyramidal segmentation TIFFs are unsupported.")
            if tif.is_ome and any(page is None for page in series):
                raise ValueError(f"{path}: segmentation TIFF has missing pages.")
            raster = tif.asarray(series=series)
            if raster.shape != series.shape:
                raise ValueError(f"{path}: decoded labels do not match the TIFF series shape.")
    except TiffFileError as exc:
        raise ValueError(f"{path}: could not read TIFF segmentation: {exc}") from exc
    return raster, file_axes


def tif_reader_5D(path_to_file, axes=None):
    """Return native TZCYX pixels and normalized calibration from one TIFF.

    When supplied, axes describes the decoded dimensions and must agree with
    identified TIFF axes. Unknown physical calibration is represented by None.
    """
    with TiffFile(path_to_file) as tif:
        series, file_axes = _resolve_tiff_series(tif, path_to_file, axes)
        shape = _normalized_tiff_shape(series.shape, file_axes)
        calibration = _read_tiff_calibration(tif, series.kind, shape, path_to_file)
        return _decode_tiff_5D(tif, series, file_axes, path_to_file), calibration


import tifffile


_TARGET_DTYPES = (np.uint8, np.uint16)


def _check_dtype_args(dtype, intensity_range):
    if dtype is not None:
        try:
            dtype = np.dtype(dtype)
        except (TypeError, ValueError):
            raise ValueError(f"Unsupported image dtype {dtype!r}.") from None
        if dtype not in _TARGET_DTYPES:
            raise ValueError(f"Unsupported image dtype {dtype}.")
    if intensity_range is None:
        return dtype, None
    if dtype is None:
        raise ValueError("intensity_range requires a target dtype.")
    try:
        if not isinstance(intensity_range, (tuple, list)):
            raise ValueError
        low, high = map(float, intensity_range)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("intensity_range must contain two finite increasing bounds.") from None
    if not low < high or not np.isfinite(high - low):
        raise ValueError("intensity_range must contain two finite increasing bounds.")
    return dtype, (low, high)


def _rescale_bounds(path, source_dtype, dtype, intensity_range):
    if dtype is None or (intensity_range is None and source_dtype == dtype):
        return None
    if source_dtype not in (np.float32, np.float64) and (
        source_dtype.kind not in "ui" or source_dtype.itemsize > 4
    ):
        raise ValueError(f"{path}: cannot rescale TIFF pixels of dtype {source_dtype}. "
                         "Use integers up to 32 bits, float32 or float64.")
    if intensity_range is None:
        if source_dtype.kind != "u":
            raise ValueError(f"{path}: set intensity_range to rescale TIFF pixels of dtype {source_dtype}.")
        return 0., float(np.iinfo(source_dtype).max)
    return intensity_range


def _check_directory_frame(path, shape, source_dtype, reference, dtype, intensity_range):
    if shape[0] != 1:
        raise ValueError(f"{path}: expected one time point per TIFF, found {shape[0]}.")

    if reference is None:
        reference = (shape, source_dtype)
    else:
        expected_shape, expected_dtype = reference
        if shape != expected_shape:
            for axis, expected, actual in zip(_TIFF_AXES, expected_shape, shape):
                if actual != expected:
                    raise ValueError(f"{path}: expected {axis}={expected}, found {axis}={actual}.")
        if intensity_range is None and source_dtype != expected_dtype:
            raise ValueError(f"{path}: expected dtype {expected_dtype}, found {source_dtype}.")

    bounds = _rescale_bounds(path, source_dtype, dtype, intensity_range)
    return reference, bounds


def _normalized_tiff_shape(shape, axes):
    return tuple(shape[axes.index(axis)] if axis in axes else 1 for axis in _TIFF_AXES)


def _read_tiff_calibration(tif, kind, shape, path, *, source_metadata=False):
    try:
        return extract_tiff_calibration(tif, kind, shape, source_metadata=source_metadata)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def inspect_tiff_source(path, axes):
    """Return normalized shape, native dtype, decoded axes and calibration."""
    try:
        with TiffFile(path) as tif:
            series, file_axes = _resolve_tiff_series(tif, path, axes)
            shape = _normalized_tiff_shape(series.shape, file_axes)
            source_dtype = series.dtype
            layout = "".join(axis for axis, length in zip(file_axes, series.shape) if length > 1)
            calibration = _read_tiff_calibration(tif, series.kind, shape, path)
    except TiffFileError as exc:
        raise ValueError(f"{path}: could not read TIFF header: {exc}") from exc
    if source_dtype is None:
        raise ValueError(f"{path}: could not determine dtype from the TIFF header.")
    return shape, source_dtype, layout, calibration


def validate_tiff_sequence(image_files, axes, dtype, intensity_range):
    """Check normalized shapes and dtypes from headers without decoding pixels."""
    reference = None
    layouts, dtypes, calibrations = [], [], []
    for path in image_files:
        shape, source_dtype, layout, calibration = inspect_tiff_source(path, axes)
        calibrations.append(calibration)
        reference, _ = _check_directory_frame(
            path, shape, source_dtype, reference, dtype, intensity_range,
        )
        layouts.append(layout)
        dtypes.append(source_dtype)
    return reference[0], layouts, dtypes, calibrations


@njit
def _rescale_image(image, output, low, high, maximum):
    width = high - low
    for index in np.ndindex(image.shape):
        value = np.float64(image[index])
        if not np.isfinite(value):
            raise ValueError("Cannot rescale non-finite TIFF pixels.")
        if value <= low:
            output[index] = 0
        elif value >= high:
            output[index] = maximum
        else:
            output[index] = np.rint(((value - low) / width) * maximum)


def _write_dtype_frame(frame, output, channels, bounds):
    if bounds is None:
        for i, channel in enumerate(channels):
            output[:, i] = frame[:, channel]
    else:
        maximum = float(np.iinfo(output.dtype).max)
        for i, channel in enumerate(channels):
            _rescale_image(frame[:, channel], output[:, i], *bounds, maximum)


def _split_acquisition_dates(calibration, times):
    source_date = calibration["acquisition_datetime"]
    elapsed = calibration["elapsed_times_s"]
    if source_date is None:
        return []
    if times == 1 or not calibration["planes_by_time"]:
        return [source_date]
    if elapsed is None or elapsed[0] != 0:
        return []

    # DeltaT=0 establishes the anchor. datetime cannot add to a submicrosecond date.
    if len(source_date.partition(".")[2].removesuffix("+00:00")) > 6:
        return [source_date]
    origin = datetime.fromisoformat(source_date)
    dates = []
    try:
        for time in elapsed:
            date = origin + timedelta(seconds=time)
            if (date - origin).total_seconds() != time:
                return [source_date]
            dates.append(date.isoformat())
    except OverflowError:
        return [source_date]
    return dates


def separate_times_hyperstack(
    path_data, file, name_format="{}", folder_name=None, axes=None,
    dtype=None, intensity_range=None,
):
    """Write one OME-TIFF per time point, preserving dtype and pixels by default.

    axes describes the decoded input TIFF, as in tif_reader_5D. Set dtype to
    rescale from the full unsigned source range or from explicit intensity_range.
    The destination defaults to the complete source stem and must contain no
    TIFFs or dataset manifest. Relative timelines are associated with the split
    filenames when TIFF headers alone cannot reconstruct the observation times.
    """
    dtype, intensity_range = _check_dtype_args(dtype, intensity_range)
    source = path_data + file
    pattern = _time_filename_pattern(name_format)
    if folder_name is None:
        folder_name = os.path.splitext(file)[0]
    path_data_file = "{}{}".format(path_data, folder_name)
    manifest_path = os.path.join(path_data_file, _DATASET_MANIFEST)

    if os.path.isdir(path_data_file):
        with os.scandir(path_data_file) as entries:
            for entry in entries:
                if entry.name == _DATASET_MANIFEST:
                    raise FileExistsError(f"{manifest_path}: split directory already contains a dataset manifest.")
                if os.path.splitext(entry.name)[1].lower() not in _TIFF_SUFFIXES:
                    continue
                if entry.is_file() and os.path.samefile(entry.path, source):
                    raise ValueError(f"{entry.path}: split output would overwrite the source TIFF.")
                raise FileExistsError(f"{path_data_file}: split directory already contains TIFF entry {entry.name!r}.")
    elif os.path.lexists(path_data_file):
        raise NotADirectoryError(path_data_file)

    with TiffFile(source) as tif:
        series, file_axes = _resolve_tiff_series(tif, source, axes)
        shape = _normalized_tiff_shape(series.shape, file_axes)
        names = []
        for t in range(shape[0]):
            stem = name_format.format(t)
            match = pattern.fullmatch(stem)
            if (os.path.basename(stem) != stem or "\0" in stem
                    or match is None or int(match.group(1)) != t):
                raise ValueError(f"name_format {name_format!r} produced an invalid name {stem!r} for time {t}.")
            names.append(stem + ".ome.tif")
        output_dtype = series.dtype if dtype is None else dtype
        if output_dtype.name not in _OME_OUTPUT_DTYPES:
            raise ValueError(f"{source}: unsupported OME-TIFF output dtype {output_dtype}.")
        bounds = _rescale_bounds(source, series.dtype, dtype, intensity_range)
        calibration = _read_tiff_calibration(tif, series.kind, shape, source, source_metadata=True)
        dates = _split_acquisition_dates(calibration, shape[0])
        elapsed = calibration["elapsed_times_s"]
        manifest = None
        if elapsed is not None and len(elapsed) > 1 and len(dates) != len(elapsed):
            manifest = {"image_files": names, "elapsed_times_s": _normalize_elapsed_times(elapsed)}
        hyperstack = _decode_tiff_5D(tif, series, file_axes, source)
    if bounds is not None:
        # Preserve early rejection of non-finite float pixels for rescaling.
        if hyperstack.dtype.kind == "f" and (
            not np.isfinite(hyperstack.min()) or not np.isfinite(hyperstack.max())
        ):
            raise ValueError("Cannot rescale non-finite TIFF pixels.")
        converted = np.empty(hyperstack.shape[1:], dtype=output_dtype)
        channels = range(hyperstack.shape[2])

    if not os.path.isdir(path_data_file):
        os.mkdir(path_data_file)

    metadata = {"axes": "ZCYX", **calibration["interval_metadata"]}
    metadata.update(_ome_spatial_metadata(calibration["voxel_size"]))
    if calibration["channel_names"]:
        metadata["Channel"] = [{"Name": name} if name is not None else {}
                               for name in calibration["channel_names"]]

    for t, name in enumerate(names):
        frame_metadata = metadata.copy()
        if t < len(dates):
            frame_metadata["AcquisitionDate"] = dates[t]
        recorded_planes = calibration["planes_by_time"].get(t)
        if recorded_planes:
            planes = [{}] * (shape[1] * shape[2])
            for index, fields in recorded_planes.items():
                planes[index] = fields
            frame_metadata["Plane"] = planes
        stack = hyperstack[t]
        if bounds is not None:
            _write_dtype_frame(stack, converted, channels, bounds)
            stack = converted
        with open(os.path.join(path_data_file, name), "xb") as output:
            tifffile.imwrite(
                output,
                stack,
                ome=True,
                photometric="minisblack",
                # Keep singleton-width grayscale pages in their native YX shape.
                planarconfig="contig",
                extrasamples=(),
                metadata=frame_metadata,
            )

    if manifest is not None:
        with open(manifest_path, "x", encoding="utf-8") as output:
            json.dump(manifest, output, indent=2)
            output.write("\n")
