import numpy as np
import pytest

from qlivecell.registration import apply_registration, compose_registrations, load_registration, save_registration


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kind", ["affine", "field"])
def test_bidirectional_v1_save_load_compose_apply(dim, kind, tmp_path):
    tools = pytest.importorskip("registration_tools")
    shape = (9, 13) if dim == 2 else (5, 9, 13)
    scale = (.42, .69) if dim == 2 else (1.45, .55, .72)
    matrix = np.eye(dim + 1)
    matrix[-2, -1] = .25
    metadata = dict(shape=shape, moving_shape=shape, scale=scale, frames=None,
                    mode=None, reference_index=None, accumulate=None, transformation="control", backend="synthetic")
    affine = dict(metadata, kind="affine", matrix=matrix)
    gradient = np.linspace(0, .6, 3, dtype=np.float32)
    field = np.zeros((3,) * dim + (dim,), dtype=np.float32)
    field[..., -1] = gradient
    first = affine if kind == "affine" else dict(metadata, kind="field", field=field)
    before = tools.save_registration(first, tmp_path / "external")
    imported = load_registration(before)
    composed = compose_registrations(imported, affine)
    external = tools.compose_registrations(first, affine)
    path = save_registration(composed, tmp_path / "qlivecell")
    read_external = tools.load_registration(path)
    pixels = np.random.default_rng(dim).random(shape).astype(np.float32)
    local, support = apply_registration(pixels, composed)
    np.testing.assert_allclose(local[support], tools.apply_registration(pixels, read_external)[support], atol=2e-6)
    np.testing.assert_allclose(local, tools.apply_registration(pixels, external), atol=2e-6)


def test_external_v1_temporal_application_with_leading_channels(tmp_path):
    tools = pytest.importorskip("registration_tools")
    shape = (4, 8, 9)
    matrix = np.repeat(np.eye(4)[None], 3, axis=0)
    matrix[:, 2, -1] = [0, 1, 2]
    fixture = dict(kind="affine", shape=shape, moving_shape=shape, scale=(1.4, .55, .72), frames=3,
                   mode="reference", reference_index=0, accumulate=True, matrix=matrix,
                   transformation="translation", backend="synthetic")
    path = tools.save_registration(fixture, tmp_path / "external-stack")
    data = np.arange(3*2*np.prod(shape), dtype=np.float32).reshape((3, 2, *shape))
    reopened = load_registration(path)
    output, mask = apply_registration(data, reopened)
    external = tools.load_registration(save_registration(reopened, tmp_path / "internal-stack"))
    np.testing.assert_array_equal(output, tools.apply_registration(data, external))
    assert mask.shape == (3, *shape)
