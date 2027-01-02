"""Optional Trackastra associations with authoritative native qlivecell rasters.

Trackastra provides association hypotheses (Gallusser and Weigert, ECCV
2024, doi:10.1007/978-3-031-73116-7_27). qlivecell assigns track identities
to the full native detection inventory and exposes predicted divisions
for review. Trackastra's filtered masks are separate from that inventory.
"""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral
from pathlib import Path

import numpy as np

from ..dataclasses import LABEL_DTYPE, _check_cell_label
from ..tools.ct_tools import _as_label_raster


_MODES = ("greedy_nodiv", "greedy", "ilp")
_CHECKPOINTS = ("general_2d", "ctc")
_TRACKASTRA_VERSION = "0.5.6"


@dataclass(frozen=True)
class TrackastraModel:
    """An optional runtime object with checkpoint provenance for saved settings."""

    backend: object
    checkpoint: str
    checkpoint_sha256: str
    software_version: str
    device: str
    model_config_sha256: str
    train_config_sha256: str

    def provenance(self):
        return dict(checkpoint=self.checkpoint, checkpoint_sha256=self.checkpoint_sha256,
                    software_version=self.software_version, device=self.device,
                    model_config_sha256=self.model_config_sha256, train_config_sha256=self.train_config_sha256)


@dataclass(frozen=True)
class TrackastraPlan:
    """Tracked stored values keyed by each observation's native stored values."""

    label_maps: tuple
    edges: tuple
    division_proposals: tuple
    omitted_detections: int
    unlinked_detections: int
    asynchronous_splits: int

    def logical_label_changes(self):
        return [[(source - 1, target - 1) for source, target in frame.items() if source != target]
                for frame in self.label_maps]


def load_trackastra_model(name, *, device="cpu", model_dir=None, download_dir=None):
    """Load a verified Trackastra 0.5.6 checkpoint, optionally from a local model directory."""
    if not isinstance(name, str) or name not in _CHECKPOINTS:
        raise ValueError(f"Choose a reviewed Trackastra checkpoint from {_CHECKPOINTS}.")
    if model_dir is not None and download_dir is not None:
        raise ValueError("Choose either a local model directory or a checkpoint download directory.")
    try:
        software_version = version("trackastra")
    except PackageNotFoundError as error:
        raise ImportError("Trackastra tracking requires the optional trackastra==0.5.6 runtime.") from error
    if software_version != _TRACKASTRA_VERSION:
        raise ValueError(f"This adapter was validated with Trackastra {_TRACKASTRA_VERSION}.")
    from trackastra.model.model_api import Trackastra, download_pretrained

    if model_dir is None:
        folder = download_pretrained(name, None if download_dir is None else Path(download_dir))
    else:
        folder = Path(model_dir).expanduser()
    fingerprints = {}
    for key, filename in (
        ("checkpoint_sha256", "model.pt"),
        ("model_config_sha256", "config.yaml"),
        ("train_config_sha256", "train_config.yaml"),
    ):
        with (folder / filename).open("rb") as stream:
            fingerprints[key] = file_digest(stream, "sha256").hexdigest()
    backend = Trackastra.from_folder(folder, device=device)
    dimensions = 2 if name == "general_2d" else 3
    if backend.transformer.config["coord_dim"] != dimensions:
        raise ValueError(f"The supplied Trackastra folder has the wrong coordinate dimension for {name}.")
    return TrackastraModel(backend, name, software_version=software_version, device=str(backend.device),
                           **fingerprints)


def _positive_integer(value, name):
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_, np.timedelta64)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def trackastra_arguments(arguments):
    """Resolve serializable tracking settings independently of a loaded model."""
    unknown = arguments.keys() - {"method", "model", "mode", "batch_size", "delta_t", "model_provenance"}
    if unknown:
        raise ValueError(f"Unknown Trackastra tracking arguments {sorted(unknown)}.")
    mode = arguments.get("mode", "greedy")
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"Choose Trackastra mode from {_MODES}.")
    resolved = dict(method="trackastra", mode=mode,
                    batch_size=_positive_integer(arguments.get("batch_size", 1), "batch_size"),
                    delta_t=_positive_integer(arguments.get("delta_t", 1), "delta_t"))
    model = arguments.get("model")
    if model is not None:
        if not isinstance(model, TrackastraModel):
            raise TypeError("Pass a runtime model from load_trackastra_model.")
        resolved["model_provenance"] = model.provenance()
    elif "model_provenance" in arguments:
        provenance = arguments["model_provenance"]
        weight_fields = {"checkpoint", "checkpoint_sha256", "software_version", "device"}
        full_fields = weight_fields | {"model_config_sha256", "train_config_sha256"}
        if not isinstance(provenance, dict) or provenance.keys() not in (weight_fields, full_fields) or not all(
            isinstance(value, str) for value in provenance.values()
        ):
            raise ValueError("Trackastra model provenance must contain the recorded string fields.")
        resolved["model_provenance"] = provenance.copy()
    return resolved


def _native_acquisition(masks):
    if np.ma.isMaskedArray(masks):
        raise ValueError("Native Trackastra labels must be an unmasked integer acquisition.")
    masks = np.asarray(masks)
    if masks.ndim not in (3, 4) or any(length == 0 for length in masks.shape[1:]) or masks.dtype.kind not in "iu":
        raise ValueError("Native Trackastra labels require integer TYX or TZYX axes.")
    return _as_label_raster(masks)


def plan_trackastra_graph(native_masks, graph):
    """Assign identities to every detection using a directed Trackastra solution graph.

    A node's time is a zero-based observation index and its label is the
    positive stored value in that original observation. A missing or
    isolated detection gets a distinct identity. At a binary split both
    daughters start distinct identities. Only co-observed daughters yield
    a shared division proposal, with references in the relabeled rasters.
    """
    masks = _native_acquisition(native_masks)
    detections = tuple([int(value) for value in np.unique(frame) if value] for frame in masks)
    frame_values = tuple(set(values) for values in detections)
    locators, seen = {}, set()
    parents, children = {}, defaultdict(list)
    if graph is not None:
        if not graph.is_directed() or graph.is_multigraph():
            raise ValueError("Trackastra requires a simple directed solution graph.")
        for node, attributes in graph.nodes(data=True):
            time, label = attributes.get("time"), attributes.get("label")
            if (not isinstance(time, Integral) or isinstance(time, (bool, np.bool_, np.timedelta64))
                    or not 0 <= time < len(detections)):
                raise ValueError("Trackastra node time must index an acquisition observation.")
            label = _positive_integer(label, "Trackastra node label")
            endpoint = int(time), label
            if label not in frame_values[time] or endpoint in seen:
                raise ValueError("Trackastra graph nodes must refer uniquely to existing native detections.")
            locators[node] = endpoint
            seen.add(endpoint)
        for source, target in graph.edges:
            left, right = locators[source], locators[target]
            if left[0] >= right[0]:
                raise ValueError("Trackastra edges must advance in acquisition order.")
            if right in parents or len(children[left]) == 2:
                raise ValueError("Trackastra graphs allow one parent and at most two daughters per detection.")
            parents[right] = left
            children[left].append(right)

    label_maps = []
    next_label = 0
    for time, labels in enumerate(detections):
        current = {}
        for label in labels:
            parent = parents.get((time, label))
            if parent is not None and len(children[parent]) == 1:
                current[label] = label_maps[parent[0]][parent[1]]
            else:
                _check_cell_label(next_label)
                next_label += 1
                current[label] = next_label
        label_maps.append(current)

    proposals = []
    asynchronous_splits = 0
    for mother, daughters in sorted(children.items()):
        if len(daughters) != 2:
            continue
        daughter_a, daughter_b = sorted(daughters)
        if daughter_a[0] != daughter_b[0]:
            asynchronous_splits += 1
            continue
        mother_time, mother_label = mother
        proposals.append(dict(
            mother_detection=(mother_time, label_maps[mother_time][mother_label]),
            daughter_detections=tuple((time, label_maps[time][label]) for time, label in (daughter_a, daughter_b)),
            status="predicted",
            measurements=dict(input_mother_detection=mother, input_daughter_detections=(daughter_a, daughter_b)),
        ))
    detection_count = sum(map(len, detections))
    linked = parents.keys() | children.keys()
    return TrackastraPlan(tuple(label_maps), tuple(sorted((left, right) for right, left in parents.items())),
                          tuple(proposals), detection_count - len(locators), detection_count - len(linked),
                          asynchronous_splits)


def apply_trackastra_graph(native_masks, graph):
    """Return a relabeled native acquisition and the read-only association plan."""
    masks = _native_acquisition(native_masks)
    plan = plan_trackastra_graph(masks, graph)
    tracked = np.empty_like(masks)
    for index, (frame, labels) in enumerate(zip(masks, plan.label_maps, strict=True)):
        mapping = np.zeros(max(labels, default=0) + 1, dtype=LABEL_DTYPE)
        for source, target in labels.items():
            mapping[source] = target
        tracked[index] = mapping[frame]
    return tracked, plan


def _check_trackastra_dimensions(model, spatial_shape):
    """Check a native YX or ZYX input against the loaded checkpoint."""
    dimensions = model.backend.transformer.config["coord_dim"]
    if dimensions == 2 and len(spatial_shape) == 3:
        raise ValueError(
            f"The 2D Trackastra checkpoint {model.checkpoint!r} requires a native 2D acquisition. "
            f"The acquisition's Z plane count is {spatial_shape[0]}."
        )
    return dimensions


def trackastra_solution_graph(images, native_masks, model, *, mode="greedy", batch_size=1, delta_t=1):
    """Call the supported upstream model API and return its association graph."""
    masks = _native_acquisition(native_masks)
    if np.ma.isMaskedArray(images):
        raise ValueError("Trackastra requires unmasked input intensities.")
    images = np.asarray(images)
    if (images.shape != masks.shape or images.dtype.kind not in "iuf"
            or images.dtype.kind == "f" and not np.isfinite(images).all()):
        raise ValueError("Trackastra requires aligned finite real-valued images and native masks.")
    settings = trackastra_arguments(dict(model=model, mode=mode, batch_size=batch_size, delta_t=delta_t))
    if model is None:
        raise ValueError("Supply a model from load_trackastra_model to run Trackastra.")
    dimensions = _check_trackastra_dimensions(model, masks.shape[1:])
    if dimensions == 3 and masks.ndim == 3:
        images, masks = images[:, None], masks[:, None]
    if sum(bool(np.any(frame)) for frame in masks) < 2:
        return None
    # Upstream's output-mask mapping requires a writable buffer on the
    # omissions path. Keep that buffer separate from the native rasters.
    images = images.view()
    images.flags.writeable = False
    graph, _ = model.backend.track(images, masks.copy(), mode=settings["mode"],
                                   batch_size=settings["batch_size"], delta_t=settings["delta_t"])
    return graph
