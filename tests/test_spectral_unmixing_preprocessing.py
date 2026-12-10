import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_spectral_unmixing_recovers_signed_components_and_streams():
    actual = np.arange(60, dtype=np.int16).reshape(2, 2, 3, 5) - 5
    signal_a, signal_b = actual[:, 0], actual[:, 1]
    measured = np.stack((signal_b + .25*signal_a, signal_a + .5*signal_b), axis=1)
    native = measured.copy()
    settings = dict(method="spectral_unmixing", scope="plane",
                    mixing_matrix=[[1, .5], [.25, 1]], max_condition=4)
    ops = check_preprocessing_args([settings])
    output = np.stack(list(preprocess_planes(measured, [1, 0], ops)))
    np.testing.assert_allclose(output, actual, atol=1e-14)
    np.testing.assert_array_equal(output, preprocess_image(measured[:, [1, 0]], ops))
    np.testing.assert_array_equal(measured, native)


def test_unmixing_then_channel_combination_uses_fluorophore_order():
    measured = np.array([[[3., 1.5]], [[2., 3.]]])
    settings = [dict(method="spectral_unmixing", scope="plane",
                     mixing_matrix=[[1, .5], [0, 1]], max_condition=4),
                dict(method="channel_combination", scope="plane", weights=[1, 0])]
    np.testing.assert_array_equal(preprocess_image(measured, check_preprocessing_args(settings)), [[[2, 0]]])


@pytest.mark.parametrize("matrix", [[[1, 1], [1, 1]], [[1, 1], [1, 1.00001]], [[1, -1], [0, 1]]])
def test_spectral_unmixing_rejects_bad_calibration(matrix):
    settings = dict(method="spectral_unmixing", scope="plane", mixing_matrix=matrix, max_condition=100)
    with pytest.raises(ValueError):
        check_preprocessing_args([settings])
