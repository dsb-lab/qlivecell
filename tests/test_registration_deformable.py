import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from qlivecell.registration import map_points
from qlivecell.registration.deformable import register_elastix, register_optical_flow


def translated(shape):
    reference = gaussian_filter(np.random.default_rng(16).normal(size=shape), 1.1).astype(np.float32)
    motion = (1., -2.) if len(shape) == 2 else (1., 1., -2.)
    return reference, shift(reference, motion, order=1), motion


@pytest.mark.parametrize("shape,scale", [((40, 45), (.42, .69)), ((15, 30, 36), (1.45, .55, .72))])
@pytest.mark.parametrize("method", ["tvl1", "ilk"])
def test_flow_is_native_pull_not_physical_component_order(method, shape, scale):
    reference, moving, motion = translated(shape)
    result = register_optical_flow(reference, moving, scale=scale, method=method, normalization="joint01")
    points = np.argwhere(np.ones(shape))[::11]
    points = points[np.all((points >= 5) & (points < np.asarray(shape)-5), axis=1)]
    moved, supported = map_points(result, points)
    assert supported.all() and result["scale"] == scale
    np.testing.assert_allclose(np.median(moved - points, axis=0), motion, atol=.35)


def test_elastix_pull_and_workspace_isolation(tmp_path, monkeypatch):
    itk = pytest.importorskip("itk")
    if not hasattr(itk, "elastix_registration_method"):
        pytest.skip("itk-elastix is unavailable")
    monkeypatch.chdir(tmp_path)
    coordinates = np.moveaxis(np.indices((56, 60), dtype=np.float32), 0, -1)
    reference = np.zeros((56, 60), dtype=np.float32)
    for index, center in enumerate(((18, 19), (38, 27), (24, 43))):
        reference += (index + 1) * np.exp(-np.sum((coordinates - center)**2, axis=-1) / (10.*(index + 2)))
    motion = (1., -2.)
    moving = shift(reference, motion, order=1)
    result = register_elastix(reference, moving, scale=(.42, .69), model="translation",
                             resolutions=2, iterations=180, spatial_samples=4096)
    moved, supported = map_points(result, [[28., 30.]])
    assert supported[0]
    np.testing.assert_allclose(moved[0] - [28, 30], motion, atol=.6)
    assert not list(tmp_path.iterdir())


def test_optical_flow_checks_dense_grid_and_normalizes_extreme_finite_values(monkeypatch):
    from skimage import registration

    image = np.array([[-1.e308, 1.e308], [0., 1.e308]])

    def estimate(reference, moving, **options):
        for pixels in (reference, moving):
            assert np.isfinite(pixels).all() and pixels.min() == 0. and pixels.max() == 1.
        return np.zeros((2, 1, 2), dtype=np.float32)

    monkeypatch.setattr(registration, "optical_flow_tvl1", estimate)
    with pytest.raises(ValueError, match="dense component"):
        register_optical_flow(image, image, scale=(1., 1.), method="tvl1", normalization="joint01")
