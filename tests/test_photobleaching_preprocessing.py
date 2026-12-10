from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_photobleaching_streams_using_the_requested_dense_time_index():
    signal = np.arange(48, dtype=np.float64).reshape(2, 2, 3, 4)
    retention = np.array([[1., 1.], [.5, .25], [.25, .125]])
    degraded = signal * retention[2, :, None, None]
    native = degraded.copy()
    settings = dict(method="photobleaching_correction", scope="plane",
                    retention=retention[:, [1, 0]], min_retention=.1)
    ops = check_preprocessing_args([settings], total_times=3)
    output = np.stack(list(preprocess_planes(degraded, [1, 0], ops, time_index=2)))
    np.testing.assert_array_equal(output, signal[:, [1, 0]])
    np.testing.assert_array_equal(output, preprocess_image(degraded[:, [1, 0]], ops, time_index=2))
    np.testing.assert_array_equal(degraded, native)


@pytest.mark.parametrize("method", ["cellpose2D", "cellpose3D"])
def test_photobleaching_uses_dense_time_with_nonzero_source_indices(tmp_path, method):
    source = tmp_path / "source"
    source.mkdir()
    retention = np.array([[1.], [.5], [.25]])
    for t, factor in enumerate(retention[:, 0]):
        data = np.full((2, 8, 11), int(factor * (100 + 4*t)), dtype=np.uint16)
        tifffile.imwrite(source / f"t{5+t:03d}.ome.tif", data, ome=True, photometric="minisblack",
                         metadata={"axes": "ZYX"})
    inputs = []

    def infer(image, **kwargs):
        inputs.append(float(image.mean()))
        assert not np.shares_memory(image, tracker.hyperstack)
        if method == "cellpose3D":
            return (np.ones((2, 8, 11), dtype=np.uint16),)
        return (np.ones((8, 11), dtype=np.uint16),)

    settings = dict(method="photobleaching_correction", scope="plane",
                    retention=retention, min_retention=.2)
    tracker = cellSegTrack(
        source, str(tmp_path / "results"), preprocessing_args=[settings],
        segmentation_args=dict(method=method, model=SimpleNamespace(eval=infer)),
        batch_args=dict(name_format="t{:03d}", batch_size=2, batch_overlap=1),
        concatenation3D_args=dict(do_3Dconcatenation=False),
    )
    tracker.cell_segmentation()
    assert tracker.source_indices == [5, 6, 7]
    assert inputs == ([100, 104, 108] if method == "cellpose3D" else [100, 100, 104, 104, 108, 108])
    np.testing.assert_array_equal(tracker.hyperstack, 27)


def test_photobleaching_validates_profile_and_time_index():
    settings = dict(method="photobleaching_correction", scope="plane",
                    retention=np.array([[1.], [.5]]), min_retention=.3)
    with pytest.raises(ValueError, match="source observation"):
        check_preprocessing_args([settings], total_times=3)
    with pytest.raises(ValueError, match="min_retention"):
        check_preprocessing_args([dict(settings, min_retention=.6)])
    ops = check_preprocessing_args([settings])
    with pytest.raises(ValueError, match="dense source time_index"):
        preprocess_image(np.ones((1, 2, 3)), ops)
