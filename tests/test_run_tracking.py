import json
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack


@pytest.mark.parametrize("units", ["px", "um"])
@pytest.mark.parametrize("method", ["greedy", "hungarian"])
@pytest.mark.parametrize("local_labels", [
    pytest.param([(1, 2)], id="one-observation"),
    pytest.param([(1, 2), (1, 2)], id="two-observations"),
    pytest.param([(1, 2), (2, 1), (1, 2)], id="three-observations"),
    pytest.param([(1, 2), (0, 0)], id="two-with-empty-final"),
    pytest.param([(1, 2), (2, 1)], id="two-with-label-swap"),
])
def test_run_tracks_adjacent_observations(tmp_path, capsys, units, method, local_labels):
    total_times = len(local_labels)
    regions = np.zeros((total_times, 1, 8, 16), dtype=np.uint16)
    for t, frame in enumerate(regions):
        frame[0, 1:4, 1 + t:4 + t] = 1
        frame[0, 2, 2 + t] = 0
        frame[0, 4:7, 9 + t:12 + t] = 2

    segmented = np.array([np.array([0, *labels], dtype=np.uint16)[frame]
                          for labels, frame in zip(local_labels, regions)])
    expected = np.where(segmented > 0, regions, 0)
    images = np.where(segmented > 0, 20 + 20 * regions, 5).astype(np.uint16)
    source = tmp_path / "movie.tif"
    tifffile.imwrite(source, images, photometric="minisblack", metadata={"axes": "TZYX"})
    original_bytes = source.read_bytes()

    seen = []

    def segment(volume):
        t = len(seen)
        np.testing.assert_array_equal(volume[:, 0], images[t])
        seen.append(t)
        return segmented[t]

    results = tmp_path / "results"
    args = {"method": method}
    if method == "greedy":
        args.update(distance_th=4 if units == "px" else .8, distance_th_units=units)
    else:
        args["distance_units"] = units
    calibration = {"voxel_size_um": [1.5, .30, .20]} if units == "um" else None
    tracker = cellSegTrack(str(source), str(results), tracking_args=args, calibration=calibration,
                           segmentation_args={"method": "custom3D", "model": segment},
                           batch_args={"batch_size": 1, "batch_overlap": 0})

    calls = Mock()
    with (patch.object(tracker, "cell_segmentation", wraps=tracker.cell_segmentation) as segmentation,
          patch.object(tracker, "cell_tracking", wraps=tracker.cell_tracking) as tracking,
          patch.object(tracker, "load", wraps=tracker.load) as load):
        calls.attach_mock(segmentation, "segmentation")
        calls.attach_mock(tracking, "tracking")
        calls.attach_mock(load, "load")
        tracker.run()

    assert seen == list(range(total_times))
    assert tracker.total_times == total_times and tracker.times == 1
    np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(total_times)],
                                  expected)
    expected_calls = ["segmentation", "tracking", "load"]
    if total_times == 1:
        expected_calls = ["segmentation", "load"]
    assert [entry[0] for entry in calls.mock_calls] == expected_calls
    assert ("TRACKING FINISHED" in capsys.readouterr().out) == (total_times > 1)

    reopened = cellSegTrack(str(source), str(results),
                           batch_args={"batch_size": total_times, "batch_overlap": 0})
    reopened.load()
    assert reopened._seg_args["model"] is None
    assert {cell.label for cell in reopened.jitcells} == {0, 1}
    for cell in reopened.jitcells:
        occupied = expected == cell.label + 1
        assert list(cell.times) == np.flatnonzero(occupied.any(axis=(1, 2, 3))).tolist()
        for tid, t in enumerate(cell.times):
            assert list(cell.zs[tid]) == [0]
            np.testing.assert_array_equal(cell.masks[tid][0][:, ::-1],
                                          np.argwhere(occupied[t, 0]))
    assert source.read_bytes() == original_bytes


@pytest.mark.parametrize("method", ["greedy", "hungarian"])
def test_run_preserves_segmentation_when_tracking_calibration_is_missing(tmp_path, capsys, method):
    labels = np.zeros((2, 1, 8, 12), dtype=np.uint16)
    labels[0, 0, 2:5, 2:5] = 4
    labels[1, 0, 2:5, 3:6] = 7
    source = tmp_path / "uncalibrated.tif"
    tifffile.imwrite(source, (labels > 0).astype(np.uint16), photometric="minisblack",
                     metadata={"axes": "TZYX"})
    original_bytes = source.read_bytes()
    predictions = iter(labels)

    def segment(volume):
        return next(predictions)

    results = tmp_path / "results"
    tracker = cellSegTrack(str(source), str(results), tracking_args={"method": method},
                           segmentation_args={"method": "custom3D", "model": segment})
    with patch.object(tracker, "_track_sequence", wraps=tracker._track_sequence) as tracking:
        with pytest.raises(ValueError, match="requires X and Y pixel sizes"):
            tracker.run()
        tracking.assert_not_called()

    np.testing.assert_array_equal([np.load(results / f"{t}.npy") for t in range(2)], labels)
    info = json.loads((results / "info.json").read_text())
    assert info["times"] == 2 and info["source"]["files"] == [source.name]
    assert info["calibration"]["voxel_size_um"] == [None, None, None]
    assert info["args"]["seg_args"]["model"] is None
    assert "TRACKING FINISHED" not in capsys.readouterr().out
    assert source.read_bytes() == original_bytes
