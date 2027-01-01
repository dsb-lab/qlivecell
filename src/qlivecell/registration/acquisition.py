"""Frame-wise TIFF registration using qlivecell's native TZCYX contract."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
import json
from pathlib import Path
import shutil

import numpy as np
import tifffile

from ..celltrack.core.tools.experiment_calibration import (
    normalize_manual_calibration, read_dataset_elapsed_times, resolve_experiment_calibration,
)
from ..celltrack.core.tools.input_tools import (
    _as_tzcyx, _resolve_tiff_series, inspect_tiff_source, resolve_image_files, validate_tiff_sequence,
)
from ..celltrack.core.tools.save_tools import read_split_times
from .transforms import (
    _frame_registration, _integer, _new_registration, _scale, _validated_registration,
    apply_registration, load_registration, map_points, save_registration,
)
from .translation import _translation_options, register_translation_stack


def _fingerprints(paths, source_axes):
    records = []
    for path, axes in zip(paths, source_axes, strict=True):
        with path.open("rb") as stream:
            records.append(dict(name=path.name, axes=axes, bytes=path.stat().st_size,
                                sha256=file_digest(stream, "sha256").hexdigest()))
    return records


class TiffAcquisition:
    """Open one TIFF series or a qlivecell numbered directory using native data.

    Page-addressable YX TIFF pages can be compressed. Other multi-observation
    series must be memory-mappable for bounded-memory access. Fingerprinting
    reads source bytes without decoding images. Each fingerprint records the
    resolved source series axes used when decoding that file.
    """

    def __init__(self, source, *, axes=None, name_format="{}", calibration=None):
        self.source = Path(source).resolve(strict=True)
        self.axes = axes
        paths, indices = resolve_image_files(self.source, name_format)
        self.split = paths is not None
        self.files = tuple(map(Path, paths)) if self.split else (self.source,)
        self.source_indices = list(indices) if self.split else None
        manifest_elapsed = None
        if self.split:
            frame_shape, _, dtypes, headers = validate_tiff_sequence(self.files, axes, None, None)
            self.shape = (len(self.files), *frame_shape[1:])
            self.dtype = np.dtype(dtypes[0])
            manifest_elapsed = read_dataset_elapsed_times(self.source, [path.name for path in self.files])
        else:
            self.shape, self.dtype, _, header = inspect_tiff_source(self.source, axes)
            headers = [header]
        source_axes = []
        for path in self.files:
            with tifffile.TiffFile(path) as tif:
                _, resolved_axes = _resolve_tiff_series(tif, path, axes)
            source_axes.append(resolved_axes)
        self._source_axes = tuple(source_axes)
        self.sources = _fingerprints(self.files, self._source_axes)
        if self.source_indices is None:
            self.source_indices = list(range(len(self)))
        self.acquisition_dates = [header["acquisition_datetime"] for header in headers]
        manual = normalize_manual_calibration(calibration, len(self))
        manual_spacing = manual.get("voxel_size_um", (None, None, None))
        self._calibrated_axes = tuple(
            value is not None or any(header["voxel_size"][axis] is not None for header in headers)
            for axis, value in enumerate(manual_spacing)
        )
        self.calibration = resolve_experiment_calibration(
            self.files, headers, manual, manifest_elapsed=manifest_elapsed,
        )

    def __len__(self):
        return self.shape[0]

    @property
    def spatial_shape(self):
        return self.shape[-2:] if self.shape[1] == 1 else (self.shape[1], *self.shape[-2:])

    @property
    def scale(self):
        voxel_size = self.calibration["voxel_size_um"]
        if not all(self._calibrated_axes[-len(self.spatial_shape):]):
            raise ValueError("Registration requires independently measured or explicitly supplied spatial calibration.")
        return _scale(voxel_size[-len(self.spatial_shape):], len(self.spatial_shape))

    def verify_sources(self):
        if _fingerprints(self.files, self._source_axes) != self.sources:
            raise ValueError("Acquisition pixels or metadata changed after opening.")

    def read(self, index, *, channel=None):
        """Decode one ZCYX frame or one selected native YX/ZYX image."""
        index = _integer(index, "observation index", 0)
        if index >= len(self):
            raise IndexError("Observation index is outside the acquisition.")
        channels = range(self.shape[2])
        if channel is not None:
            channel = _integer(channel, "channel", 0)
            if channel >= self.shape[2]:
                raise IndexError("Registration channel is outside the acquisition.")
            channels = (channel,)
        if self.split or len(self) == 1:
            axes = self._source_axes[index if self.split else 0]
            pixels = read_split_times(self.source, [index], axes=axes, channels=list(channels),
                                      image_files=self.files if self.split else None)[0]
        else:
            pixels = self._read_series_frame(index, channels)
        if pixels.shape != (self.shape[1], len(channels), *self.shape[-2:]) or pixels.dtype != self.dtype:
            raise ValueError("Decoded observation differs from the opened acquisition geometry.")
        if channel is None:
            return pixels
        return pixels[0, 0] if self.shape[1] == 1 else pixels[:, 0]

    def _read_series_frame(self, index, channels):
        with tifffile.TiffFile(self.source) as tif:
            series, axes = _resolve_tiff_series(tif, self.source, self._source_axes[0])
            leading_shape = series.shape[:-2]
            if (axes.endswith("YX") and len(series.pages) == int(np.prod(leading_shape))
                    and series.pages[0].axes == "YX"):
                pixels = np.empty((self.shape[1], len(channels), *self.shape[-2:]), dtype=self.dtype)
                for z in range(pixels.shape[0]):
                    for output_channel, c in enumerate(channels):
                        indices = {"T": index, "Z": z, "C": c}
                        page_index = np.ravel_multi_index(tuple(indices[axis] for axis in axes[:-2]), leading_shape)
                        page = series.pages[int(page_index)]
                        if page is None or page.axes != "YX" or page.shape != self.shape[-2:]:
                            raise ValueError("Missing or incompatible native YX page.")
                        pixels[z, output_channel] = page.asarray()
                return pixels
        try:
            mapped = tifffile.memmap(self.source, series=0, mode="r")
        except ValueError as error:
            raise ValueError("This TIFF has no page-wise or memory-mapped frame access. Use a split TIFF directory.") from error
        return np.take(_as_tzcyx(mapped, axes)[index], channels, axis=1)


class _RegistrationChannel:
    def __init__(self, acquisition, channel):
        self.acquisition = acquisition
        self.channel = channel

    def __len__(self):
        return len(self.acquisition)

    def __getitem__(self, index):
        return self.acquisition.read(index, channel=self.channel)


_BACKEND_PACKAGES = {
    "translation": ("scikit-image",),
    "vt": ("registration_tools", "vt-python", "vt"),
    "sitk": ("registration_tools", "SimpleITK"),
    "tvl1": ("scikit-image",),
    "ilk": ("scikit-image",),
    "elastix": ("itk", "itk-elastix"),
}


def _provenance_value(value):
    if isinstance(value, np.ndarray):
        return _provenance_value(value.tolist())
    if isinstance(value, np.generic):
        return _provenance_value(value.item())
    if isinstance(value, np.dtype) or (isinstance(value, type) and issubclass(value, np.floating)):
        return np.dtype(value).name
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Backend option names must be strings.")
        return {key: _provenance_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_provenance_value(item) for item in value]
    return value


def _backend_versions(backend):
    packages = {}
    for package in _BACKEND_PACKAGES[backend]:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    if backend == "vt" and packages["vt-python"] is None:
        # Conda's VT builds record distribution versions outside dist-info.
        import sys
        for directory in {Path(sys.prefix), Path(sys.base_prefix), Path(sys.executable).resolve().parents[1]}:
            for package in ("vt", "vt-python"):
                for entry in (directory / "conda-meta").glob(f"{package}-*.json"):
                    details = json.loads(entry.read_text())
                    if details["name"] == package:
                        packages[package] = details["version"]
    return packages


def _check_backend_options(backend, scale, options):
    if backend in ("vt", "sitk"):
        from .registration_tools import _tools_parameters, register_with_tools

        bound = signature(register_with_tools).bind(None, None, scale=scale, backend=backend, **options)
        bound.apply_defaults()
        _tools_parameters(backend, bound.arguments["transformation"],
                          bound.arguments["pyramid_levels"], bound.arguments["grid_spacing"])
    elif backend == "elastix":
        from .deformable import _elastix_parameters, register_elastix

        bound = signature(register_elastix).bind(None, None, scale=scale, **options)
        bound.apply_defaults()
        _elastix_parameters(*(bound.arguments[key] for key in ("model", "resolutions", "iterations",
                                                               "spatial_samples", "seed")))
    else:
        from .deformable import _flow_estimator

        flow_options = dict(options)
        estimator = _flow_estimator(backend, flow_options.pop("normalization", None))
        signature(estimator).bind(None, None, **flow_options)


def _estimate_pair(reference, moving, scale, backend, options):
    if backend in ("vt", "sitk"):
        from .registration_tools import register_with_tools

        return register_with_tools(reference, moving, scale=scale, backend=backend, **options)
    from .deformable import register_elastix, register_optical_flow

    try:
        if backend == "elastix":
            result = register_elastix(reference, moving, scale=scale, **options)
        else:
            result = register_optical_flow(reference, moving, scale=scale, method=backend, **options)
    except RuntimeError as error:
        return None, dict(status="backend_error", message=str(error))
    return result, dict(status="estimated")


def _fit_pair_stack(images, *, scale, mode, anchor, backend, options):
    count = len(images)
    reference = images[anchor]
    diagnostics = [None] * count
    diagnostics[anchor] = dict(status="reference", observation_index=anchor, reference_index=anchor)
    data = None
    for indices in (range(anchor + 1, count), range(anchor - 1, -1, -1)):
        fixed, target = reference, anchor
        for index in indices:
            moving = images[index]
            pair, details = _estimate_pair(fixed, moving, scale, backend, options)
            diagnostics[index] = dict(details, observation_index=index, reference_index=target)
            if pair is None:
                return None, diagnostics
            key = "field" if pair["kind"] == "field" else "matrix"
            current = pair[key]
            if data is None:
                layout = key
                transformation, backend_name = pair["transformation"], pair["backend"]
                data = np.empty((count, *current.shape), dtype=current.dtype)
                data[anchor] = 0 if key == "field" else np.eye(len(scale) + 1)
            if (key != layout or current.shape != data.shape[1:] or current.dtype != data.dtype
                    or pair["transformation"] != transformation or pair["backend"] != backend_name):
                raise ValueError("Pair transforms must share one representation and grid throughout an acquisition.")
            data[index] = current
            if mode == "consecutive":
                fixed, target = moving, index
    if data is None:
        layout, transformation, backend_name = "matrix", "identity", backend
        data = np.eye(len(scale) + 1)[None]
    return _new_registration(reference.shape, scale, **{layout: data}, frames=count, mode=mode,
                             accumulate=(mode == "reference"), reference_index=anchor,
                             transformation=transformation, backend=backend_name), diagnostics


def fit_acquisition(acquisition, *, channel, reference="first", mode=None, backend="translation", **options):
    """Fit one channel using direct or adjacent pulls about a selected observation.

    The legacy reference="previous" spelling selects consecutive mode at
    observation zero. Use reference=<position>, mode="consecutive" to select
    another anchor. Adjacent v1 maps are retained individually for exact
    composition and acquired-support evaluation.
    """
    channel = _integer(channel, "channel", 0)
    if channel >= acquisition.shape[2]:
        raise IndexError("Registration channel is outside the acquisition.")
    if not isinstance(backend, str) or backend not in _BACKEND_PACKAGES:
        raise ValueError("Choose translation, vt, sitk, tvl1, ilk, or elastix.")
    if mode is not None and (not isinstance(mode, str) or mode not in ("reference", "consecutive")):
        raise ValueError("Use reference or consecutive mode.")
    if isinstance(reference, str):
        if reference not in ("first", "previous"):
            raise ValueError("Choose first, previous, or a reference observation index.")
        if reference == "previous":
            if mode == "reference":
                raise ValueError("reference='previous' requires consecutive mode.")
            mode = "consecutive"
        reference = 0
    anchor = _integer(reference, "reference_index", 0)
    if anchor >= len(acquisition):
        raise ValueError("reference_index is outside the acquisition.")
    mode = "reference" if mode is None else mode
    images = _RegistrationChannel(acquisition, channel)
    scale = acquisition.scale
    if backend == "translation":
        options = _translation_options(len(scale), **options)
    else:
        _check_backend_options(backend, scale, options)
    settings = _provenance_value(options)
    # Publication uses JSON and retains exactly the settings accepted here.
    json.dumps(settings, allow_nan=False)
    if backend == "translation":
        registration, diagnostics = register_translation_stack(
            images, scale=scale, mode=mode, reference_index=anchor, accumulate=(mode == "reference"), **options,
        )
    else:
        registration, diagnostics = _fit_pair_stack(
            images, scale=scale, mode=mode, anchor=anchor, backend=backend, options=options,
        )
    diagnostics[anchor]["origin"] = "explicit_identity"
    if registration is not None:
        acquisition.verify_sources()
        registration["acquisition"] = dict(_association(acquisition), channel=channel)
        registration["estimation"] = dict(method=backend, parameters=settings, software=_backend_versions(backend),
                                          diagnostics=diagnostics)
    return registration, diagnostics


def _association(acquisition):
    return deepcopy(dict(shape=list(acquisition.shape), axes="TZCYX", dtype=str(acquisition.dtype),
                         source_indices=acquisition.source_indices, sources=acquisition.sources,
                         calibration=acquisition.calibration, acquisition_dates=acquisition.acquisition_dates))


def _for_acquisition(acquisition, registration, *, channel=None):
    binding = registration.get("acquisition")
    estimation = registration.get("estimation")
    registration = _validated_registration(registration)
    if estimation is not None:
        registration["estimation"] = estimation
    if binding is not None:
        association = _association(acquisition)
        if any(binding.get(key) != value for key, value in association.items()):
            raise ValueError("The estimated transform belongs to a different source acquisition or calibration.")
        if channel is not None and channel != binding["channel"]:
            raise ValueError("The declared channel differs from the estimated registration channel.")
    if (registration["frames"] != len(acquisition) or registration["shape"] != acquisition.spatial_shape
            or registration["scale"] != acquisition.scale):
        raise ValueError("Registration frame count, shape and scale must match the acquisition.")
    if registration["reference_index"] is None or registration["mode"] not in ("reference", "consecutive"):
        raise ValueError("An acquisition fit requires its reference mode and observation index.")
    if registration["mode"] == "consecutive" and registration["accumulate"] is not False:
        raise ValueError("Consecutive acquisition registration requires the original adjacent maps.")
    anchor = _frame_registration(registration, registration["reference_index"])
    identity = (np.array_equal(anchor["matrix"], np.eye(len(acquisition.scale) + 1))
                if anchor["kind"] == "affine" else not np.any(anchor["field"]))
    if not identity:
        raise ValueError("The reference observation must have an explicit identity map.")
    return registration


def _observation_map(registration, index):
    anchor = registration["reference_index"]
    if registration["mode"] == "reference" or index == anchor:
        return _frame_registration(registration, index)
    step = 1 if index > anchor else -1
    return tuple(_frame_registration(registration, position) for position in range(anchor + step, index + step, step))


def map_acquisition_points(acquisition, registration, index, points):
    """Map registered YX/ZYX sample centers to a selected original observation.

    Returns original sample coordinates and acquired support with the same
    map and route used for intensity resampling. Use source_indices[index]
    for the corresponding source observation identifier.
    """
    registration = _for_acquisition(acquisition, registration)
    index = _integer(index, "observation index", 0)
    if index >= len(acquisition):
        raise IndexError("Observation index is outside the acquisition.")
    return map_points(_observation_map(registration, index), points)


def iter_registered(acquisition, registration, *, fill_value=0):
    """Yield (observation position, registered ZCYX intensity, ZYX support).

    Adjacent maps are composed pointwise before one interpolation from
    original pixels, with support checked at every acquired step.
    """
    registration = _for_acquisition(acquisition, registration)
    acquisition.verify_sources()
    for index in range(len(acquisition)):
        transform = _observation_map(registration, index)
        native = acquisition.read(index)
        if native.shape[0] == 1:
            output, support = apply_registration(native[0], transform, fill_value=fill_value)
            yield index, output[None], support[None]
        else:
            arranged = native.transpose(1, 0, 2, 3)
            output, support = apply_registration(arranged, transform, fill_value=fill_value)
            yield index, output.transpose(1, 0, 2, 3), support


@contextmanager
def _new_output(directory):
    directory = Path(directory)
    directory.mkdir()
    try:
        yield directory
    except BaseException:
        shutil.rmtree(directory)
        raise


def _manifest(acquisition, registration, channel, diagnostics):
    channel = _integer(channel, "channel", 0)
    if channel >= acquisition.shape[2]:
        raise IndexError("Registration channel is outside the acquisition.")
    estimation = registration.get("estimation")
    if diagnostics is None and estimation is not None:
        diagnostics = estimation.get("diagnostics")
    return dict(_association(acquisition), format="qlivecell.registration_acquisition", version=1,
                original_source=str(acquisition.source), channel=channel, mode=registration["mode"],
                reference_index=registration["reference_index"], diagnostics=diagnostics,
                estimation=None if estimation is None else {
                    key: value for key, value in estimation.items() if key != "diagnostics"
                },
                direction="reference_to_moving", coordinate_order="YX" if len(acquisition.scale) == 2 else "ZYX",
                transformation_file="transforms.npz")


def save_acquisition_registration(directory, acquisition, registration, *, channel, diagnostics=None):
    """Save transform data and source association in a new directory."""
    registration = _for_acquisition(acquisition, registration, channel=channel)
    acquisition.verify_sources()
    metadata = _manifest(acquisition, registration, channel, diagnostics)
    with _new_output(directory) as output:
        return _publish_metadata(output, registration, metadata)


def _publish_metadata(output, registration, metadata):
    transform_path = save_registration(registration, output / "transforms.npz")
    with transform_path.open("rb") as stream:
        metadata["transformation_sha256"] = file_digest(stream, "sha256").hexdigest()
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps(metadata, allow_nan=False, indent=2) + "\n")
    return manifest


def load_acquisition_registration(directory, acquisition):
    """Reopen a transform bundle after validating source bytes, axes and calibration."""
    directory = Path(directory)
    metadata = json.loads((directory / "manifest.json").read_text())
    acquisition.verify_sources()
    association = _association(acquisition)
    if (metadata.get("format") != "qlivecell.registration_acquisition" or metadata.get("version") != 1
            or any(metadata.get(key) != value for key, value in association.items())):
        raise ValueError("Registration bundle does not describe this source acquisition.")
    channel = _integer(metadata.get("channel"), "channel", 0)
    if channel >= acquisition.shape[2]:
        raise ValueError("The recorded registration channel is outside the acquisition.")
    path = directory / "transforms.npz"
    with path.open("rb") as stream:
        if metadata.get("transformation_sha256") != file_digest(stream, "sha256").hexdigest():
            raise ValueError("Transform data differ from the registration manifest.")
    registration = _for_acquisition(acquisition, load_registration(path))
    if any(metadata.get(key) != registration[key] for key in ("mode", "reference_index")):
        raise ValueError("Transform and manifest reference policies differ.")
    for key, expected in (("direction", "reference_to_moving"),
                          ("coordinate_order", "YX" if len(acquisition.scale) == 2 else "ZYX")):
        if metadata.get(key, expected) != expected:
            raise ValueError("Transform and manifest coordinate conventions differ.")
    registration["acquisition"] = dict(association, channel=channel)
    if metadata.get("estimation") is not None:
        registration["estimation"] = dict(metadata["estimation"], diagnostics=metadata.get("diagnostics"))
    return registration, metadata


def _ome_metadata(acquisition):
    calibration = acquisition.calibration
    metadata = {"axes": "TZCYX"}
    if acquisition.acquisition_dates[0] is not None:
        metadata["AcquisitionDate"] = acquisition.acquisition_dates[0]
    for axis, scale in zip("ZYX", calibration["voxel_size_um"]):
        if scale is not None:
            metadata[f"PhysicalSize{axis}"] = scale
            metadata[f"PhysicalSize{axis}Unit"] = "µm"
    if calibration["elapsed_times_s"] is not None:
        elapsed = np.repeat(calibration["elapsed_times_s"], acquisition.shape[1] * acquisition.shape[2]).tolist()
        metadata["Plane"] = {"DeltaT": elapsed, "DeltaTUnit": ["s"] * len(elapsed)}
    elif calibration["time_interval_s"] is not None:
        metadata.update(TimeIncrement=calibration["time_interval_s"], TimeIncrementUnit="s")
    return metadata


def export_registered(directory, acquisition, registration, *, channel, diagnostics=None):
    """Stream a derived OME-TIFF and acquired support into a new result directory."""
    registration = _for_acquisition(acquisition, registration, channel=channel)
    metadata = _manifest(acquisition, registration, channel, diagnostics)
    dtype = np.float32 if acquisition.dtype.itemsize <= 2 or acquisition.dtype == np.float32 else np.float64
    shape = acquisition.shape
    with _new_output(directory) as output:
        support = np.lib.format.open_memmap(output / "support.npy", mode="w+", dtype=bool,
                                           shape=(shape[0], shape[1], *shape[-2:]))
        try:
            def pages():
                for index, frame, valid in iter_registered(acquisition, registration):
                    support[index] = valid
                    for plane in frame.reshape(-1, *shape[-2:]):
                        yield np.ascontiguousarray(plane, dtype=dtype)

            with tifffile.TiffWriter(output / "registered.ome.tif", ome=True,
                                     bigtiff=int(np.prod(shape)) * np.dtype(dtype).itemsize >= 2**32 - 2**25) as writer:
                writer.write(pages(), shape=shape, dtype=dtype, photometric="minisblack",
                             metadata=_ome_metadata(acquisition))
            support.flush()
        finally:
            del support
        metadata.update(image_file="registered.ome.tif", support_file="support.npy", support_axes="TZYX",
                        derived_intensity_dtype=np.dtype(dtype).name, interpolation="linear", fill_value=0)
        acquisition.verify_sources()
        return _publish_metadata(output, registration, metadata)
