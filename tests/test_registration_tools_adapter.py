import sys
import types

import numpy as np
import pytest

from qlivecell.registration import apply_registration
from qlivecell.registration.registration_tools import apply_registration_tools, register_with_tools


def scene(shape):
    coordinates = np.indices(shape, dtype=np.float32)
    center = (np.asarray(shape) / 2).reshape((-1,) + (1,) * len(shape))
    return np.exp(-np.sum((coordinates - center)**2, axis=0) / 22)


def test_reports_unverified_identity_and_malformed_backend_output(monkeypatch):
    metadata = dict(shape=(20, 24), moving_shape=(20, 24), scale=(1, 1),
                    backend="vt", transformation="translation", kind="affine", matrix=np.eye(3))
    monkeypatch.setitem(sys.modules, "registration_tools",
                        types.SimpleNamespace(register_pair=lambda *args, **kwargs: metadata))
    reference = scene(metadata["shape"])
    options = dict(backend="vt", transformation="translation", scale=(1, 1))
    assert register_with_tools(reference, reference, **options)[1]["status"] == "identity_unverified"
    metadata["matrix"][1, 1] = np.nan
    assert register_with_tools(reference, reference, **options)[1]["status"] == "invalid_backend_result"


def test_vt_actual_exhausted_retries_are_rejected(monkeypatch):
    pytest.importorskip("registration_tools")
    vt = pytest.importorskip("vt")
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(None)
        return None

    monkeypatch.setattr(vt, "blockmatching", fail)
    reference = scene((24, 28))
    result, info = register_with_tools(reference, np.roll(reference, 2, axis=-1),
                                       scale=(.65, .71), backend="vt", transformation="translation")
    assert result is None and info["status"] == "identity_unverified"
    assert len(attempts) == 10


@pytest.mark.parametrize("backend,pkg", [("vt", "vt"), ("sitk", "SimpleITK")])
def test_native_application_reuses_external_sampler(backend, pkg):
    pytest.importorskip("registration_tools")
    pytest.importorskip(pkg)
    reference = scene((12, 32, 36))
    moving = np.roll(reference, 2, axis=-1)
    result, info = register_with_tools(reference, moving, scale=(1.4, .6, .7), backend=backend,
                                       transformation="translation", pyramid_levels=0)
    assert info["status"] == "estimated"
    assert result["shape"] == moving.shape
    actual, mask = apply_registration_tools(moving, result)
    expected, valid = apply_registration(moving, result)
    np.testing.assert_array_equal(mask, valid)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_adapter_module_import_does_not_load_upstream(monkeypatch, tmp_path):
    import subprocess

    code = "import sys; import qlivecell.registration.registration_tools; assert 'registration_tools' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)


def test_backend_exception_identity_and_nonidentity_have_distinct_outcomes(monkeypatch):
    metadata = dict(shape=(20, 24), moving_shape=(20, 24), scale=(1, 1),
                    backend="sitk", transformation="translation", kind="affine", matrix=np.eye(3))
    reference = scene(metadata["shape"])
    options = dict(backend="sitk", transformation="translation", scale=(1, 1))

    def fail(*args, **kwargs):
        raise RuntimeError("Optimizer stopped with an exception.")

    tools = types.SimpleNamespace(register_pair=fail)
    monkeypatch.setitem(sys.modules, "registration_tools", tools)
    result, info = register_with_tools(reference, reference, **options)
    assert result is None and info["status"] == "backend_error"
    assert info["optimizer_status"] is None
    assert "Optimizer stopped" in info["message"]

    tools.register_pair = lambda *args, **kwargs: metadata
    result, info = register_with_tools(reference, reference, **options)
    assert result is None and info["status"] == "identity_unverified"
    pixels, support = apply_registration(reference, metadata)
    np.testing.assert_array_equal(pixels, reference)
    assert support.all()

    metadata["matrix"][1, -1] = 2.
    result, info = register_with_tools(reference, reference, **options)
    assert result is not None and info["status"] == "estimated"
    assert info["optimizer_status"] is None and not info["convergence_reported"]
