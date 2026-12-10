import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_anscombe_uses_poisson_formula_and_streams():
    stack = np.array([[[[0, 1, 4]], [[9, 60, 120]]],
                      [[[10, 11, 12]], [[250, 400, 900]]]], dtype=np.uint16)
    native = stack.copy()
    ops = check_preprocessing_args([dict(method="anscombe_transform", scope="plane")])
    output = np.stack(list(preprocess_planes(stack, [1, 0], ops)))
    np.testing.assert_array_equal(output, preprocess_image(stack[:, [1, 0]], ops))
    np.testing.assert_allclose(output, np.sqrt(4 * stack[:, [1, 0]].astype(np.float64) + 1.5))
    np.testing.assert_array_equal(stack, native)
    assert output.dtype == np.float64


def test_anscombe_stabilizes_poisson_variance_at_moderate_rates():
    rng = np.random.default_rng(42)
    counts = rng.poisson([8, 80], (60_000, 2))
    ops = check_preprocessing_args([dict(method="anscombe_transform", scope="plane")])
    variance = preprocess_image(counts, ops).var(axis=0)
    np.testing.assert_allclose(variance, [1, 1], atol=.05)
    assert counts[:, 1].var() / counts[:, 0].var() > 8


def test_anscombe_rejects_negative_or_nonfinite_counts():
    ops = check_preprocessing_args([dict(method="anscombe_transform", scope="plane")])
    for value in (np.nan, np.inf, -.5):
        with pytest.raises(ValueError, match="nonnegative"):
            preprocess_image(np.array([[0, value]]), ops)
    with pytest.raises(ValueError, match="scope"):
        check_preprocessing_args([dict(method="anscombe_transform", scope="volume")])
