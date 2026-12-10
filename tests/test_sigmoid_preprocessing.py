import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_sigmoid_matches_logistic_formula_and_streams():
    stack = np.linspace(0, 1, 48, dtype=np.float32).reshape(2, 2, 3, 4)
    native = stack.copy()
    settings = dict(method="sigmoid_correction", scope="plane", cutoff=.375, gain=8)
    ops = check_preprocessing_args([settings])
    output = np.stack(list(preprocess_planes(stack, [1, 0], ops)))
    expected = 1 / (1 + np.exp(-8 * (stack[:, [1, 0]] - .375)))
    np.testing.assert_allclose(output, expected, rtol=2e-7)
    np.testing.assert_array_equal(output, preprocess_image(stack[:, [1, 0]], ops))
    np.testing.assert_array_equal(stack, native)
    assert output.dtype == np.float32


def test_sigmoid_midpoint_after_explicit_scaling():
    image = np.array([[-20, 0, 20]], dtype=np.int16)
    settings = [dict(method="minmax_normalizer", scope="plane"),
                dict(method="sigmoid_correction", scope="plane", gain=1e300)]
    output = preprocess_image(image, check_preprocessing_args(settings))
    np.testing.assert_array_equal(output, [[0, .5, 1]])


@pytest.mark.parametrize("overrides", [
    dict(scope="volume"), dict(cutoff=-.1), dict(cutoff=np.nan), dict(gain=0),
    dict(gain=np.inf), dict(gain=True),
])
def test_invalid_sigmoid_settings(overrides):
    settings = dict(method="sigmoid_correction", scope="plane")
    settings.update(overrides)
    with pytest.raises(ValueError):
        check_preprocessing_args([settings])


def test_sigmoid_rejects_signed_and_nonfinite_input():
    ops = check_preprocessing_args([dict(method="sigmoid_correction", scope="plane")])
    for value in (np.nan, np.inf, -.1, 1.1):
        with pytest.raises(ValueError, match="finite"):
            preprocess_image(np.array([[0, value]]), ops)
