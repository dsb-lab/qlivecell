from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, load_trackastra_model
from qlivecell.celltrack.core.tools.save_tools import load_metadata, save_metadata
from qlivecell.celltrack.core.tracking.trackastra import (
    TrackastraModel, apply_trackastra_graph, plan_trackastra_graph, trackastra_arguments,
    trackastra_solution_graph,
)
from qlivecell.tracking_review import division_suggestions


class Graph:
    def __init__(self, nodes=None, edges=(), *, directed=True):
        self.attributes = {} if nodes is None else nodes
        self.edges = edges
        self.directed = directed

    def is_directed(self):
        return self.directed

    def is_multigraph(self):
        return False

    def nodes(self, *, data):
        assert data
        return self.attributes.items()


def graph_from_endpoints(edges, isolated=()):
    endpoints = set(isolated)
    for left, right in edges:
        endpoints.update((left, right))
    return Graph({node: dict(time=node[0], label=node[1]) for node in endpoints}, edges)


def assert_native_instances(native, tracked, mapping):
    assert tracked.shape == native.shape and tracked.dtype == np.uint16
    for original, result, values in zip(native, tracked, mapping, strict=True):
        assert set(values) == set(np.unique(original)) - {0}
        assert set(values.values()) == set(np.unique(result)) - {0}
        assert len(values) == len(set(values.values()))
        assert np.array_equal(original == 0, result == 0)
        for label, identity in values.items():
            np.testing.assert_array_equal(original == label, result == identity)


def masks_with_omissions():
    labels = np.zeros((4, 8, 9), dtype=np.uint16)
    labels[0, 0:2, 0:3] = 4
    labels[0, 1, 1] = 0
    labels[0, 2:4, 4:6] = 65535
    labels[0, 6, 8] = 65535
    labels[1, 1:3, 0:3] = 2
    labels[1, 4:6, 5:8] = 11
    labels[3, 2:4, 0:2] = 3
    labels[3, 4:6, 0:2] = 8
    return labels


@pytest.mark.parametrize("volume", [False, True])
def test_every_original_instance_survives_graph_and_division(volume):
    labels = masks_with_omissions()
    if volume:
        labels = np.stack((labels, np.roll(labels, 1, axis=-1)), axis=1)
    labels.flags.writeable = False
    original = labels.copy()
    graph = graph_from_endpoints((((0, 4), (1, 2)), ((1, 2), (3, 3)), ((1, 2), (3, 8))),
                                 isolated=((1, 11),))
    tracked, plan = apply_trackastra_graph(labels, graph)
    assert_native_instances(original, tracked, plan.label_maps)
    np.testing.assert_array_equal(original, labels)
    first, second, empty, fourth = plan.label_maps
    assert empty == {}
    assert plan.omitted_detections == 1 and plan.unlinked_detections == 2
    assert first[4] == second[2]
    assert len({second[2], fourth[3], fourth[8], first[65535], second[11]}) == 5
    assert len(plan.division_proposals) == 1
    assert plan.division_proposals[0]["status"] == "predicted"
    suggestions = division_suggestions(plan.division_proposals, source="trackastra")
    assert suggestions[0]["endpoints"] == ((1, second[2]-1), (3, fourth[3]-1), (3, fourth[8]-1))


def test_empty_graph_and_empty_input_give_independent_identities():
    original = masks_with_omissions()
    result, plan = apply_trackastra_graph(original, Graph())
    assert_native_instances(original, result, plan.label_maps)
    assert plan.omitted_detections == plan.unlinked_detections == 6
    assert len({identity for row in plan.label_maps for identity in row.values()}) == 6
    assert not plan.edges
    empty, empty_plan = apply_trackastra_graph(original[:0], None)
    assert empty.shape == (0, 8, 9) and not empty_plan.label_maps


def test_adjacent_identity_conflicts_and_invalid_graph_references_are_rejected():
    masks = masks_with_omissions()
    candidates = [
        (graph_from_endpoints((((1, 2), (0, 4)),)), "advance"),
        (graph_from_endpoints((((0, 4), (0, 65535)),)), "advance"),
        (graph_from_endpoints((((0, 4), (1, 2)), ((0, 65535), (1, 2)))), "one parent"),
        (graph_from_endpoints((((0, 4), (1, 2)), ((0, 4), (3, 3)), ((0, 4), (3, 8)))), "two daughters"),
        (graph_from_endpoints((), ((2, 1),)), "existing"),
        (Graph({1: dict(time=0, label=4), 2: dict(time=0, label=4)}), "uniquely"),
        (Graph({1: dict(time=True, label=4)}), "time"),
        (Graph({1: dict(time=0, label=True)}), "positive integer"),
        (Graph(directed=False), "directed"),
    ]
    baseline = masks.copy()
    for graph, error in candidates:
        with pytest.raises(ValueError, match=error):
            apply_trackastra_graph(masks, graph)
        np.testing.assert_array_equal(baseline, masks)


def test_asynchronous_branch_is_preserved_without_a_shared_division_proposal():
    original = masks_with_omissions()
    graph = graph_from_endpoints((((0, 4), (1, 2)), ((0, 4), (3, 3))))
    result, plan = apply_trackastra_graph(original, graph)
    assert_native_instances(original, result, plan.label_maps)
    assert len({plan.label_maps[t][label] for t, label in ((0, 4), (1, 2), (3, 3))}) == 3
    assert not plan.division_proposals
    assert plan.asynchronous_splits == 1


def test_native_identity_capacity_is_validated_before_application():
    labels = np.zeros((2, 256, 256), dtype=np.uint16)
    labels[0] = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    labels[1, 0, 0] = 9
    with pytest.raises(OverflowError, match="capacity"):
        apply_trackastra_graph(labels, None)
    result, plan = apply_trackastra_graph(labels[:1], None)
    np.testing.assert_array_equal(result, labels[:1])
    assert len(plan.label_maps[0]) == 65535
    with pytest.raises(OverflowError, match="capacity"):
        plan_trackastra_graph(np.full((1, 1, 1), 65536, dtype=np.int64), None)


class Backend:
    def __init__(self, dimensions, graph):
        self.transformer = SimpleNamespace(config={"coord_dim": dimensions})
        self.graph = graph
        self.calls = []

    def track(self, images, masks, **options):
        assert not images.flags.writeable and masks.flags.writeable
        self.calls.append((images.copy(), masks.copy(), options))
        masks[:] = 0
        return self.graph, np.zeros_like(masks)


def runtime_model(backend, *, checkpoint="ctc"):
    return TrackastraModel(
        backend, checkpoint, "a" * 64, "0.5.6", "cpu",
        model_config_sha256="b" * 64, train_config_sha256="c" * 64,
    )


@pytest.fixture
def run_movie(tmp_path):
    labels = np.zeros((2, 1, 10, 14), dtype=np.uint16)
    labels[0, 0, 2:5, 2:5] = 4
    labels[1, 0, 2:5, 3:6] = 7
    labels[1, 0, 6:9, 8:11] = 9
    images = np.where(labels > 0, 1000, 10).astype(np.uint16)
    source = tmp_path / "movie.tif"
    tifffile.imwrite(source, images, photometric="minisblack", metadata={"axes": "TZYX"})
    segmented = []

    def segment(volume):
        time = len(segmented)
        np.testing.assert_array_equal(volume[:, 0], images[time])
        segmented.append(time)
        return labels[time]

    return source, labels, dict(method="custom3D", model=segment), segmented


@pytest.mark.parametrize("entry_point", ["run", "track"])
@pytest.mark.parametrize("destination", ["curated", "uncurated", "fresh"])
def test_trackastra_preflight_leaves_result_bytes_unchanged(tmp_path, run_movie, entry_point, destination):
    source, labels, segmentation, segmented = run_movie
    results = tmp_path / "results"
    curated = destination == "curated"
    if destination != "fresh":
        initial = cellSegTrack(source, str(results))
        initial.import_segmentation(labels, axes="TZYX", label_scope="stack")
        if curated:
            metadata = load_metadata(str(results))
            mother, = np.unique(np.load(results / "0.npy"))[1:] - 1
            first, second = np.unique(np.load(results / "1.npy"))[1:] - 1
            metadata.mito_cells = [[[int(mother), 0], [int(first), 1], [int(second), 1]]]
            save_metadata(metadata, str(results))
    before = {path.relative_to(results): path.read_bytes() for path in results.rglob("*") if path.is_file()}
    source_bytes = source.read_bytes()
    backend = Backend(3, Graph())
    tracking = {"method": "trackastra"}
    if curated:
        tracking["model"] = runtime_model(backend)
    experiment = cellSegTrack(source, str(results), segmentation_args=segmentation, tracking_args=tracking)
    assert not experiment.mitotic_events
    if curated:
        experiment.mitotic_events = metadata.mito_cells
    error = "without saved or active curator annotations" if curated else "Supply a model"
    with pytest.raises(ValueError, match=error):
        getattr(experiment, entry_point)()
    after = {path.relative_to(results): path.read_bytes() for path in results.rglob("*") if path.is_file()}
    assert after == before
    assert source.read_bytes() == source_bytes
    assert segmented == backend.calls == []


@pytest.fixture
def volumetric_movie(tmp_path, run_movie):
    _, labels, _, _ = run_movie
    labels = np.repeat(labels, 2, axis=1)
    images = np.where(labels > 0, 1000, 10).astype(np.uint16)
    source = tmp_path / "volume.ome.tif"
    tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "TZYX"})
    return source, labels


@pytest.mark.parametrize("entry_point", ["run", "track"])
@pytest.mark.parametrize("existing", [False, True])
def test_trackastra_dimension_preflight(tmp_path, volumetric_movie, monkeypatch, entry_point, existing):
    source, labels = volumetric_movie
    results = tmp_path / "results"
    if existing:
        cellSegTrack(source, str(results)).import_segmentation(labels, axes="TZYX", label_scope="stack")
    backend = Backend(2, Graph())
    model = runtime_model(backend, checkpoint="general_2d")
    experiment = cellSegTrack(source, str(results), tracking_args=dict(method="trackastra", model=model))
    assert experiment.slices == 2
    source_bytes = source.read_bytes()
    before = {path.relative_to(results): (path.read_bytes(), path.stat().st_mtime_ns)
              for path in results.rglob("*") if path.is_file()}

    def unexpected_call(*args, **kwargs):
        pytest.fail("The dimensionality check must precede segmentation, full input reads and tracking.")

    monkeypatch.setattr(experiment, "segment", unexpected_call)
    monkeypatch.setattr("qlivecell.celltrack.celltrack.read_split_times", unexpected_call)
    monkeypatch.setattr(backend, "track", unexpected_call)
    with pytest.raises(ValueError, match=r"2D Trackastra checkpoint 'general_2d'.*Z plane count is 2"):
        getattr(experiment, entry_point)()

    after = {path.relative_to(results): (path.read_bytes(), path.stat().st_mtime_ns)
             for path in results.rglob("*") if path.is_file()}
    assert after == before
    assert source.read_bytes() == source_bytes


@pytest.mark.parametrize("slices", [1, 2])
def test_trackastra_array_adapter_rejects_zyx_for_2d_checkpoint(slices):
    masks = np.ones((2, slices, 3, 4), dtype=np.uint16)
    backend = Backend(2, Graph())
    model = runtime_model(backend, checkpoint="general_2d")
    with pytest.raises(ValueError, match=rf"2D Trackastra checkpoint 'general_2d'.*Z plane count is {slices}"):
        trackastra_solution_graph(masks, masks, model)
    assert not backend.calls


def test_trackastra_run_completes_on_a_fresh_destination_and_reopens(tmp_path, run_movie):
    source, labels, segmentation, segmented = run_movie
    original = source.read_bytes()
    results = tmp_path / "results"
    graph = graph_from_endpoints((((0, 4), (1, 7)),))
    backend = Backend(3, graph)
    runtime = runtime_model(backend)
    experiment = cellSegTrack(
        source, str(results), segmentation_args=segmentation, tracking_args=dict(method="trackastra", model=runtime),
    )
    experiment.run()
    actual = np.stack([np.load(results / f"{index}.npy") for index in range(len(labels))])
    expected, plan = apply_trackastra_graph(labels, graph)
    np.testing.assert_array_equal(actual, expected)
    assert_native_instances(labels, actual, plan.label_maps)
    assert segmented == [0, 1] and len(backend.calls) == 1
    assert source.read_bytes() == original
    stored = load_metadata(str(results)).args["track_args"]
    assert "model" not in stored
    assert stored["model_provenance"] == {
        "checkpoint": "ctc", "checkpoint_sha256": "a" * 64, "software_version": "0.5.6", "device": "cpu",
        "model_config_sha256": "b" * 64, "train_config_sha256": "c" * 64,
    }
    reopened = cellSegTrack(source, str(results), tracking_args=stored)
    reopened.load()
    assert reopened._trackastra_model is None and len(backend.calls) == 1
    assert reopened.metadata.args["track_args"] == stored
    np.testing.assert_array_equal(
        np.stack([np.load(results / f"{index}.npy") for index in range(len(labels))]), actual,
    )


def test_single_observation_run_skips_trackastra_dimension_check(tmp_path, volumetric_movie):
    movie, labels = volumetric_movie
    source = tmp_path / "single-volume.ome.tif"
    tifffile.imwrite(source, tifffile.imread(movie)[0], ome=True, photometric="minisblack",
                     metadata={"axes": "ZYX"})
    backend = Backend(2, Graph())
    model = runtime_model(backend, checkpoint="general_2d")
    results = tmp_path / "single-volume-results"
    experiment = cellSegTrack(
        source, str(results),
        segmentation_args=dict(method="custom3D", model=lambda volume: labels[0]),
        tracking_args=dict(method="trackastra", model=model),
    )
    assert experiment.total_times == 1 and experiment.slices == 2
    experiment.run()
    assert not backend.calls
    np.testing.assert_array_equal(np.load(results / "0.npy") > 0, labels[0] > 0)


def test_single_observation_trackastra_run_does_not_require_a_model(tmp_path, run_movie):
    movie, labels, segmentation, segmented = run_movie
    source = tmp_path / "single.tif"
    tifffile.imwrite(source, tifffile.imread(movie)[0:1], photometric="minisblack", metadata={"axes": "TZYX"})
    results = tmp_path / "single-results"
    experiment = cellSegTrack(source, str(results), segmentation_args=segmentation,
                              tracking_args={"method": "trackastra"})
    experiment.run()
    assert segmented == [0]
    np.testing.assert_array_equal(np.load(results / "0.npy") > 0, labels[0] > 0)


@pytest.mark.parametrize("slices", [1, 3])
def test_public_workflow_ignores_filtered_masks_and_reopens_without_model(tmp_path, slices):
    native = np.repeat(masks_with_omissions()[:, None], slices, axis=1)
    images = np.zeros((4, slices, 2, 8, 9), dtype=np.uint16)
    images[:, :, 1] = 1000 + np.arange(native.size, dtype=np.uint16).reshape(native.shape)
    source = tmp_path / "multichannel.ome.tif"
    tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    original_bytes = source.read_bytes()
    target = tmp_path / "results"
    graph = graph_from_endpoints((((0, 4), (1, 2)), ((1, 2), (3, 3)), ((1, 2), (3, 8))))
    backend = Backend(3, graph)
    runtime = runtime_model(backend)
    tracking = dict(method="trackastra", model=runtime, mode="greedy", delta_t=2)
    experiment = cellSegTrack(source, str(target), analysis_channel=1, tracking_args=tracking,
                              calibration=dict(voxel_size_um=(2., .45, .6), elapsed_times_s=[0., 1., 3., 7.]))
    experiment.import_segmentation(native, axes="TZYX", label_scope="stack")
    observations = np.stack([np.load(target / f"{index}.npy") for index in range(len(native))])
    # Stack-scoped import may compact IDs. Supply the actual saved references.
    before, after = observations[0, 0], native[0, 0]
    by_frame = [{int(label): int(np.unique(saved[actual == label])[0])
                 for label in np.unique(actual) if label}
                for saved, actual in zip(observations, native, strict=True)]
    assert np.array_equal(before > 0, after > 0)
    backend.graph = graph_from_endpoints(tuple(
        ((left[0], by_frame[left[0]][left[1]]), (right[0], by_frame[right[0]][right[1]]))
        for left, right in graph.edges
    ))
    valid_graph = backend.graph
    backend.graph = graph_from_endpoints((), ((2, 1),))
    before_invalid = {path.name: path.read_bytes() for path in target.iterdir() if path.is_file()}
    with pytest.raises(ValueError, match="existing native detections"):
        experiment.track()
    assert {path.name: path.read_bytes() for path in target.iterdir() if path.is_file()} == before_invalid
    backend.calls.clear()
    backend.graph = valid_graph
    experiment.track()
    target = Path(experiment.path_to_save)
    seen_images, seen_masks, passed_options = backend.calls[0]
    np.testing.assert_array_equal(seen_images, images[:, :, 1])
    np.testing.assert_array_equal(seen_masks, observations)
    assert passed_options == {"mode": "greedy", "batch_size": 1, "delta_t": 2}
    expected, plan = apply_trackastra_graph(observations, backend.graph)
    actual = np.stack([np.load(target / f"{index}.npy") for index in range(len(native))])
    np.testing.assert_array_equal(actual, expected)
    assert_native_instances(observations, actual, plan.label_maps)
    assert experiment.trackastra_division_proposals == plan.division_proposals
    assert len(experiment.mitotic_events) == 0
    assert source.read_bytes() == original_bytes
    saved = experiment.metadata.args["track_args"]
    assert "model" not in saved and saved["model_provenance"] == runtime.provenance()
    reopened = cellSegTrack(source, str(target), analysis_channel=1, tracking_args=saved)
    reopened.load()
    assert reopened.metadata.args["track_args"] == saved and len(backend.calls) == 1
    assert reopened.calibration["elapsed_times_s"] == [0., 1., 3., 7.]
    assert len(reopened.mitotic_events) == 0
    fresh = cellSegTrack(source, str(target), analysis_channel=1, tracking_args=saved)
    with pytest.raises(ValueError, match="Supply a model"):
        fresh.track()


def test_rejects_nonserializable_settings_and_does_not_import_optional_backend():
    assert trackastra_arguments({"method": "trackastra"}) == {
        "method": "trackastra", "mode": "greedy", "batch_size": 1, "delta_t": 1,
    }
    for settings in (dict(mode=np.array(["greedy"])), dict(batch_size=True), dict(delta_t=0),
                     dict(model_provenance={"checkpoint": object()})):
        with pytest.raises(ValueError):
            trackastra_arguments(settings)


def test_weight_only_provenance_remains_readable():
    legacy = dict(checkpoint="ctc", checkpoint_sha256="a" * 64, software_version="0.5.6", device="cpu")
    assert trackastra_arguments({"method": "trackastra", "model_provenance": legacy})["model_provenance"] == legacy
    incomplete = dict(legacy, model_config_sha256="b" * 64)
    with pytest.raises(ValueError, match="provenance"):
        trackastra_arguments({"method": "trackastra", "model_provenance": incomplete})


@pytest.mark.parametrize("name,volume", [("general_2d", False), ("ctc", True)])
def test_optional_real_checkpoint_links_native_detections(name, volume):
    models = os.environ.get("QLIVECELL_TRACKASTRA_MODELS")
    if models is None:
        pytest.skip("Set QLIVECELL_TRACKASTRA_MODELS to the two reviewed model folders.")
    import torch
    torch.set_num_threads(2)
    folder = Path(models) / name
    model = load_trackastra_model(name, model_dir=folder)
    provenance = model.provenance()
    for key, filename in (
        ("checkpoint_sha256", "model.pt"),
        ("model_config_sha256", "config.yaml"),
        ("train_config_sha256", "train_config.yaml"),
    ):
        assert provenance[key] == sha256((folder / filename).read_bytes()).hexdigest()
    masks = np.zeros((6, 48, 48), dtype=np.uint16)
    for frame in range(6):
        masks[frame, 12:18, 12+frame:18+frame] = 4
        masks[frame, 30:35, 29:35] = 65535
    if volume:
        masks = np.stack((masks, np.roll(masks, 1, axis=-1)), axis=1)
    images = np.where(masks > 0, 1700, 100).astype(np.uint16)
    masks.flags.writeable = images.flags.writeable = False
    graph = trackastra_solution_graph(images, masks, model, mode="greedy")
    output, plan = apply_trackastra_graph(masks, graph)
    assert_native_instances(masks, output, plan.label_maps)
    assert plan.edges
