import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args, preprocess_image, preprocess_planes,
)


@pytest.mark.parametrize("scope", ["plane", "volume"])
def test_total_variation_converges_to_analytic_step_with_no_channel_mixing(scope):
    # For 1/2 ||u-f||² + 2 TV(u), a separated step on two length-eight
    # plateaus moves each plateau toward the other by 2/8 counts.
    step = np.repeat([-3, 7], 8)
    image = np.empty((3, 2, 5, 16), dtype=np.int16)
    image[:, 0] = -12
    image[:, 1] = step
    original = image.copy()
    expected = image.astype(float)
    expected[:, 1] = np.repeat([-2.75, 6.75], 8)
    opts = dict(method="total_variation", scope=scope, weight=2., eps=1e-10, max_num_iter=10000)
    ops = check_preprocessing_args([opts])
    result = preprocess_image(image, ops)
    assert result.dtype == np.float64 and not np.shares_memory(result, image)
    np.testing.assert_array_equal(result[:, 0], -12)
    np.testing.assert_allclose(result, expected, rtol=0, atol=3e-7)
    np.testing.assert_allclose(np.stack(list(preprocess_planes(image, [1, 0, 1], ops))),
                               expected[:, [1, 0, 1]], rtol=0, atol=3e-7)
    np.testing.assert_array_equal(image, original)


def test_volume_regularizes_between_planes_while_plane_scope_preserves_constants():
    image = np.zeros((8, 1, 5, 7), dtype=np.uint16)
    image[4:] = 10
    opts = dict(method="total_variation", scope="volume", weight=2., eps=1e-10, max_num_iter=10000)
    operation = check_preprocessing_args([opts])
    expected = np.broadcast_to(np.repeat([.5, 9.5], 4)[:, None, None, None], image.shape)
    np.testing.assert_allclose(preprocess_image(image, operation), expected, rtol=0, atol=3e-7)
    ops = check_preprocessing_args([dict(opts, scope="plane")])
    np.testing.assert_array_equal(preprocess_image(image, ops), image)


@pytest.mark.parametrize("change", [{"weight": 0.0}, {"weight": True}, {"weight": np.inf},
                                   {"eps": 1.0}, {"max_num_iter": .5}])
def test_total_variation_rejects_bad_solver_settings(change):
    settings = dict(method="total_variation", scope="plane", weight=1.)
    with pytest.raises(ValueError, match="total_variation"):
        check_preprocessing_args([dict(settings, **change)])


def test_total_variation_rejects_invalid_counts_and_legacy_z():
    settings = dict(method="total_variation", scope="volume", weight=1.)
    with pytest.raises(ValueError, match="make_isotropic"):
        check_preprocessing_args([settings], make_isotropic=True)
    ops = check_preprocessing_args([dict(settings, scope="plane")])
    with pytest.raises(ValueError, match="finite"):
        preprocess_image(np.full((1, 3, 5), np.inf), ops)
