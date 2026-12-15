import json
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from test_cell_discontinuities import check_caches


BATCH = {"batch_size": 3, "batch_overlap": 1}


@pytest.fixture
def center_movie(tmp_path):
    source = tmp_path / "source.ome.tif"
    images = np.ones((5, 2, 2, 10, 14), dtype=np.uint16)
    labels = np.zeros((5, 2, 10, 14), dtype=np.uint16)
    labels[:, 0, 3, 3:6] = 1
    images[:, 0, 0, 3, 3:6] = [1, 1, 7]
    labels[:, 0, 6, 3:6] = labels[:, 1, 6, 4:6] = 2
    images[:, 0, 0, 6, 3:6] = [1, 1, 7]
    images[:, 1, 0, 6, 4:6] = [2, 20]
    labels[:2, 0, 7, 9:11] = 3
    labels[2:, 0, 6, 8:10] = 4
    labels[2:, 0, 8, 10:12] = 5
    images[:, 0, 0, 2:4, 8:11] = [1, 1, 7]
    tifffile.imwrite(source, images, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    return source, tmp_path / "results", images, labels


def segment_movie(center_movie, convention):
    source, results, _, labels = center_movie
    rasters = iter(labels)
    args = {"method": "custom3D", "model": lambda volume: next(rasters), "input_channels": [1]}
    if convention is not None:
        args["compute_center_method"] = convention
    tracker = cellSegTrack(source, str(results), segmentation_args=args, analysis_channel=0,
                           batch_args=BATCH)
    tracker.segment()
    return tracker


def assert_reference_centers(cells, images, convention):
    check_caches(cells, images, convention)
    by_label = {cell.label: cell for cell in cells}
    if convention == "centroid":
        first, volume = [0, 4, 3], [0, 4, 6]
    else:
        first, volume = [0, 42/9, 3], [1, 108/22, 6]
    for label, expected in ((0, first), (1, volume)):
        cell = by_label[label]
        np.testing.assert_allclose(np.asarray(list(cell.centers)),
                                   np.tile(expected, (len(cell.times), 1)), rtol=1e-7)


@pytest.fixture
def saved_experiment(center_movie):
    source, results, images, labels = center_movie
    segment_movie(center_movie, "centroid")
    metadata_path = results / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["apo_cells"] = [[0, 4]]
    metadata["blocked_cells"] = [1]
    metadata["mito_cells"] = [[[2, 1], [3, 2], [4, 2]]]
    metadata_path.write_text(json.dumps(metadata))
    for t, raster in enumerate(labels):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), raster)
    return source, results, images, labels, metadata


@pytest.mark.parametrize("convention", ["centroid", "weighted_centroid"])
def test_initial_segmentation_uses_and_saves_center_method(center_movie, convention):
    _, results, images, labels = center_movie
    tracker = segment_movie(center_movie, convention)
    assert_reference_centers(tracker.jitcells, images[-1:, :, 0], convention)
    for t, raster in enumerate(labels):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), raster)
    metadata = json.loads((results / "metadata.json").read_text())
    assert metadata["args"]["seg_args"]["compute_center_method"] == convention


@pytest.mark.parametrize("saved,explicit,method", [
    ("centroid", None, None),
    ("weighted_centroid", None, None),
    ("centroid", "weighted_centroid", None),
    ("weighted_centroid", "centroid", None),
    ("centroid", None, "custom3D"),
    ("weighted_centroid", None, "cellpose3D"),
    ("centroid", "weighted_centroid", "cellpose3D"),
    ("weighted_centroid", "centroid", "custom3D"),
])
def test_reopening_resolves_and_persists_center_method(saved_experiment, saved, explicit, method):
    source, results, images, labels, metadata = saved_experiment
    metadata_path = results / "metadata.json"
    metadata["args"]["seg_args"]["compute_center_method"] = saved
    metadata_path.write_text(json.dumps(metadata))
    model = Mock(side_effect=AssertionError("ran inference during load")) if method == "custom3D" else None
    args = {"method": method, "model": model}
    if explicit is not None:
        args["compute_center_method"] = explicit
    tracker = cellSegTrack(source, str(results), segmentation_args=args, batch_args=BATCH)
    expected = explicit or saved

    with patch.object(cellSegTrack, "track", side_effect=AssertionError("retracked during load")), \
            patch.object(cellSegTrack, "segment", side_effect=AssertionError("segmented during load")):
        tracker.load()
        assert tracker._seg_args["method"] == method
        assert tracker._seg_args["model"] is model
        assert tracker._seg_args["input_channels"] is None
        assert tracker._seg_args["compute_center_method"] == expected
        assert tracker.batch_all_rounds_times == [[0, 1, 2], [2, 3, 4], [4]]
        assert [list(event) for event in tracker.apoptotic_events] == metadata["apo_cells"]
        assert list(tracker.blocked_cells) == metadata["blocked_cells"]
        assert [[list(cell) for cell in event] for event in tracker.mitotic_events] == metadata["mito_cells"]

        for batch in (0, 1, 2, 0, 1):
            tracker.set_batch(batch_number=batch, force=True, plotting=False)
            times = tracker.batch_times_list_global
            assert_reference_centers(tracker.jitcells, images[times, :, 0], expected)
            found = set()
            for cell in tracker.jitcells:
                for tid, t in enumerate(cell.times):
                    for z, mask in zip(cell.zs[tid], cell.masks[tid]):
                        frame = labels[times[t], z]
                        np.testing.assert_array_equal(mask, np.argwhere(frame == cell.label + 1)[:, ::-1])
                        found.add((t, z, cell.label + 1))
            assert found == {
                (t, z, int(label))
                for t, frame in enumerate(labels[times])
                for z, plane in enumerate(frame)
                for label in np.unique(plane)
                if label
            }

        metadata["args"]["seg_args"]["compute_center_method"] = expected
        assert json.loads(metadata_path.read_text()) == metadata
        for t, raster in enumerate(labels):
            np.testing.assert_array_equal(np.load(results / f"{t}.npy"), raster)

        reopened = cellSegTrack(source, str(results), batch_args=BATCH)
        reopened.load()
        assert reopened._seg_args["compute_center_method"] == expected
        times = reopened.batch_times_list_global
        assert_reference_centers(reopened.jitcells, images[times, :, 0], expected)


@pytest.mark.parametrize("explicit", [None, "centroid"])
@pytest.mark.parametrize("missing", ["compute_center_method", "seg_args"])
def test_older_metadata_without_center_method_uses_explicit_or_default(saved_experiment, explicit, missing):
    source, results, images, _, metadata = saved_experiment
    metadata_path = results / "metadata.json"
    if missing == "seg_args":
        del metadata["args"]["seg_args"]
    else:
        del metadata["args"]["seg_args"]["compute_center_method"]
    metadata_path.write_text(json.dumps(metadata))
    args = {"compute_center_method": explicit} if explicit is not None else None
    tracker = cellSegTrack(source, str(results), segmentation_args=args, batch_args=BATCH)
    tracker.load()
    expected = explicit or "weighted_centroid"
    assert_reference_centers(tracker.jitcells, images[tracker.batch_times_list_global, :, 0], expected)
    assert json.loads(metadata_path.read_text())["args"]["seg_args"]["compute_center_method"] == expected


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("invalid", ["median", None, True])
def test_invalid_explicit_center_method_is_rejected(center_movie, active, invalid):
    source, results, _, _ = center_movie
    args = {"method": "cellpose3D" if active else None, "model": None,
            "compute_center_method": invalid}
    with pytest.raises(ValueError, match="compute_center_method"):
        cellSegTrack(source, str(results), segmentation_args=args)
    assert not results.exists()


def test_invalid_saved_center_method_requires_explicit_override(saved_experiment):
    source, results, _, _, metadata = saved_experiment
    metadata_path = results / "metadata.json"
    metadata["args"]["seg_args"]["compute_center_method"] = "median"
    metadata_path.write_text(json.dumps(metadata))
    before = {path: path.read_bytes() for path in results.iterdir() if path.is_file()}
    tracker = cellSegTrack(source, str(results), batch_args=BATCH)
    with pytest.raises(ValueError, match="compute_center_method"):
        tracker.load()
    assert {path: path.read_bytes() for path in results.iterdir() if path.is_file()} == before

    tracker = cellSegTrack(source, str(results), segmentation_args={"compute_center_method": "centroid"},
                           batch_args=BATCH)
    tracker.load()
    assert json.loads(metadata_path.read_text())["args"]["seg_args"]["compute_center_method"] == "centroid"


def test_initializing_new_results_keeps_the_current_center_method(center_movie):
    _, results, images, _ = center_movie
    tracker = segment_movie(center_movie, None)
    metadata_path = results / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["args"]["seg_args"]["compute_center_method"] = "centroid"
    metadata["blocked_cells"] = [1]
    metadata_path.write_text(json.dumps(metadata))
    tracker.load(restore_metadata=False)
    assert tracker._seg_args["compute_center_method"] == "weighted_centroid"
    assert list(tracker.blocked_cells) == []
    assert_reference_centers(tracker.jitcells, images[tracker.batch_times_list_global, :, 0],
                             "weighted_centroid")
    assert json.loads(metadata_path.read_text())["args"]["seg_args"]["compute_center_method"] == "weighted_centroid"


@pytest.mark.parametrize("convention", ["centroid", "weighted_centroid"])
def test_manual_mask_edit_uses_restored_center_method(saved_experiment, convention):
    source, results, images, labels, metadata = saved_experiment
    metadata_path = results / "metadata.json"
    metadata["args"]["seg_args"]["compute_center_method"] = convention
    metadata_path.write_text(json.dumps(metadata))
    tracker = cellSegTrack(source, str(results), batch_args=BATCH)
    tracker.load()
    tracker.set_batch(batch_number=1, plotting=False)
    polygon = np.array([[8, 2], [10, 2], [10, 3], [8, 3]], dtype=np.uint16)
    tracker.append_cell_from_outlines_t([polygon], [0], 1)
    drawn = tracker.jitcells[-1]
    expected_x = 9 if convention == "centroid" else 87/9
    np.testing.assert_allclose(drawn.centers[0], [0, expected_x, 2.5], rtol=1e-7)
    tracker.update_labels(backup=False)

    reopened = cellSegTrack(source, str(results), batch_args=BATCH)
    reopened.load()
    reopened.set_batch(batch_number=1, plotting=False)
    times = reopened.batch_times_list_global
    assert_reference_centers(reopened.jitcells, images[times, :, 0], convention)
    drawn, = [cell for cell in reopened.jitcells if cell.label == 5]
    assert list(drawn.times) == [1]
    np.testing.assert_allclose(drawn.centers[0], [0, expected_x, 2.5], rtol=1e-7)
    expected_labels = labels.copy()
    expected_labels[3, 0, 2:4, 8:11] = 6
    for t, raster in enumerate(expected_labels):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), raster)
    for key in ("apo_cells", "blocked_cells", "mito_cells"):
        assert json.loads(metadata_path.read_text())[key] == metadata[key]
