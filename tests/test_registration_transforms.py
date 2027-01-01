import numpy as np
import pytest

from qlivecell.registration import (
    apply_registration, compose_registrations, load_registration, map_points, save_registration,
)


def affine(shape, offset, scale=None):
    matrix = np.eye(len(shape) + 1)
    matrix[:-1, -1] = offset
    return dict(kind="affine", shape=shape, moving_shape=shape,
                scale=(1,) * len(shape) if scale is None else scale, matrix=matrix)


@pytest.mark.parametrize("shape,offset", [((8, 11), (.5, -2.)), ((5, 8, 11), (1., .5, -2.))])
def test_pull_and_interpolation_preserve_native_axis_order(shape, offset):
    registration = affine(shape, offset)
    image = np.sum(np.indices(shape) * np.arange(2, 2+len(shape)).reshape((-1,) + (1,) * len(shape)), axis=0)
    points = np.asarray([[2.] * len(shape), [0.] * len(shape)])
    actual, valid = map_points(registration, points)
    np.testing.assert_array_equal(actual, points + offset)
    np.testing.assert_array_equal(valid, [True, False])
    registered, support = apply_registration(image, registration, fill_value=np.nan, chunk_size=17)
    assert registered.dtype.kind == "f"
    assert registered[(2,) * len(shape)] == actual[0] @ np.arange(2, 2+len(shape))
    assert np.array_equal(np.isnan(registered), ~support)


def test_label_sampling_preserves_full_uint64_range():
    huge = np.iinfo(np.uint64).max
    labels = np.array([[0, huge, huge - 7, 0]], dtype=np.uint64)
    registration = affine(labels.shape, (0, .5))
    warped, valid = apply_registration(labels, registration, order=0)
    np.testing.assert_array_equal(warped, [[huge, huge - 7, 0, 0]])
    np.testing.assert_array_equal(valid, [[True, True, True, False]])
    assert warped.dtype == np.uint64


def test_composition_tracks_intermediate_support_separately(tmp_path):
    shape = (4, 6)
    first, second = affine(shape, (0, -3)), affine(shape, (0, 3))
    combined = compose_registrations(first, second)
    np.testing.assert_array_equal(combined["matrix"], np.eye(3))
    points = np.array([[1., 1.], [1., 4.]])
    mapped, endpoint = map_points(combined, points)
    _, route = map_points(combined, points, support_chain=(second, first))
    np.testing.assert_array_equal(mapped, points)
    np.testing.assert_array_equal(endpoint, [True, True])
    np.testing.assert_array_equal(route, [True, False])
    image = np.full(shape, 9)
    warped, support = apply_registration(image, combined, support_chain=(second, first))
    assert np.all(warped[:, :3] == 9) and np.all(warped[:, 3:] == 0)
    assert support.sum() == 12
    reopened = load_registration(save_registration(combined, tmp_path / "combined"))
    _, reopened_endpoint = map_points(reopened, points)
    _, reopened_route = map_points(reopened, points, support_chain=(second, first))
    np.testing.assert_array_equal(reopened_endpoint, endpoint)
    np.testing.assert_array_equal(reopened_route, route)


@pytest.mark.parametrize("order", ["field_then_affine", "affine_then_field", "field_then_field"])
def test_composition_preserves_float64_field_precision(order, tmp_path):
    shape = (4, 6)
    identity = affine(shape, (0., 0.))
    scale = identity["scale"]
    field = np.zeros(shape + (2,), dtype=np.float64)
    field[..., 0] = .125 + 2.**-33
    precise = dict(kind="field", shape=shape, moving_shape=shape, field=field, scale=scale)
    zero_field = dict(precise, field=np.zeros_like(field, dtype=np.float32))
    first, second = {
        "field_then_affine": (precise, identity),
        "affine_then_field": (identity, precise),
        "field_then_field": (zero_field, precise),
    }[order]

    combined = compose_registrations(first, second, chunk_size=3)
    assert combined["field"].dtype == np.float64
    np.testing.assert_array_equal(combined["field"], field)
    reopened = load_registration(save_registration(combined, tmp_path / "precise"))
    assert reopened["field"].dtype == np.float64
    np.testing.assert_array_equal(reopened["field"], field)


def test_coarse_field_interpolation_and_nonlinear_composition():
    shape = (9, 13)
    # Displacement is (x/12, 0) on a coarse grid spanning the endpoints.
    field = np.zeros((2, 3, 2), dtype=np.float32)
    field[..., 0] = [0., .5, 1.]
    registration = dict(kind="field", shape=shape, moving_shape=shape, field=field, scale=(.3, .7))
    shift = affine(shape, (0., 2.), scale=registration["scale"])
    points = np.array([[2., 2.], [3., 6.]])
    shifted, _ = map_points(shift, points)
    expected, _ = map_points(registration, shifted)
    combined = compose_registrations(registration, shift, grid_spacing=1)
    computed, valid = map_points(combined, points)
    np.testing.assert_allclose(computed, expected, atol=1e-6)
    assert valid.all()
    assert combined["field"].shape == shape + (2,)
    assert combined["field"].dtype == np.float32


def test_affine_composition_order_on_noncommuting_maps():
    shape = (12, 12)
    first = affine(shape, (1., 2.))
    second = affine(shape, (0., 0.))
    second["matrix"][0, 0] = 2.
    combined = compose_registrations(first, second)
    mapped, _ = map_points(combined, [[2, 1]])
    np.testing.assert_array_equal(mapped, [[5., 3.]])


def test_temporal_map_with_leading_channels(tmp_path):
    shape = (4, 8)
    base = affine(shape, (0., 1.))
    stack = dict(base, matrix=np.stack((np.eye(3), base["matrix"])), frames=2,
                 mode="reference", reference_index=0, accumulate=True)
    pixels = np.arange(2*3*4*8, dtype=np.uint16).reshape(2, 3, 4, 8)
    path = save_registration(stack, tmp_path / "stack")
    reopened = load_registration(tmp_path / "stack")
    moved, support = apply_registration(pixels, reopened)
    np.testing.assert_array_equal(moved[1, ..., :-1], pixels[1, ..., 1:])
    assert support.shape == (2, 4, 8)
    assert support[0].all() and not support[1, :, -1].any()
    assert map_points(reopened, [[1, 1]], frame=1)[0].tolist() == [[1, 2]]
    with pytest.raises(FileExistsError):
        save_registration(stack, path)
    assert save_registration(stack, path, overwrite=True) == path


@pytest.mark.parametrize("extra,match", [
    ({"shape": (4, 0)}, "grid size"), ({"shape": (4., 8)}, "grid size"),
    ({"moving_shape": (5, 8)}, "equal spatial grids"), ({"scale": (1, np.inf)}, "finite"),
    ({"scale": (True, 1)}, "finite"), ({"scale": (1, 0)}, "positive"),
    ({"frames": True}, "frames"), ({"direction": "moving_to_reference"}, "direction"),
    ({"coordinate_order": "XY"}, "ordering"), ({"matrix": np.eye(2)}, "matrix dimensions"),
    ({"matrix": np.zeros((3, 3))}, "nonsingular"), ({"matrix": np.full((3, 3), np.inf)}, "finite"),
    ({"matrix": np.eye(3, dtype=complex)}, "real numeric"),
])
def test_rejects_malformed_transform(extra, match):
    with pytest.raises(ValueError, match=match):
        map_points(dict(affine((4, 8), (0, 0)), **extra), [[1, 2]])


def test_rejects_nonfinite_field_and_invalid_archive(tmp_path):
    bad = dict(kind="field", shape=(3, 5), moving_shape=(3, 5), scale=(1, 1),
               field=np.full((2, 2, 2), np.nan))
    with pytest.raises(ValueError, match="Displacements"):
        save_registration(bad, tmp_path / "bad")
    assert not list(tmp_path.iterdir())
    np.savez(tmp_path / "bad.npz", meta=np.array({"unsafe": "pickle"}))
    with pytest.raises(ValueError, match="allow_pickle"):
        load_registration(tmp_path / "bad.npz")


def test_registration_uses_only_spatial_points_and_handles_empty():
    registration = affine((5, 8), (1., 0.))
    points, support = map_points(registration, np.empty((0, 2)))
    assert points.shape == (0, 2) and support.shape == (0,)
    with pytest.raises(ValueError, match="finite"):
        map_points(registration, [[np.nan, 3]])
    with pytest.raises(ValueError, match="moving grid"):
        apply_registration(np.zeros((8, 5)), registration)
    with pytest.raises(ValueError, match="shape and scale"):
        compose_registrations(registration, dict(registration, scale=(3, 4)))


def test_exclusive_save_allows_one_concurrent_writer(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    def write(offset):
        try:
            save_registration(affine((4, 8), (0, offset)), tmp_path / "shared.npz")
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcome = list(pool.map(write, (1, 2)))
    assert outcome.count(True) == 1
    assert len(list(tmp_path.iterdir())) == 1
    assert load_registration(tmp_path / "shared.npz")["matrix"][1, -1] == outcome.index(True) + 1
