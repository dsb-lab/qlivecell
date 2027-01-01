import numpy as np
import pytest
from scipy.ndimage import fourier_shift, gaussian_filter, shift

from qlivecell.registration import apply_registration, register_translation, register_translation_stack


@pytest.mark.parametrize("shape,motion,scale", [
    ((31, 33), (2.35, -3.70), (.42, .69)),
    ((19, 25, 29), (1.15, 2.35, -3.70), (1.45, .55, .72)),
])
@pytest.mark.parametrize("normalization", ["phase", None])
def test_subpixel_pull_sign_and_physical_order(shape, motion, scale, normalization):
    reference = gaussian_filter(np.random.default_rng(42).normal(size=shape), .85, mode="wrap")
    moving = np.fft.ifftn(fourier_shift(np.fft.fftn(reference), motion)).real
    result, info = register_translation(reference, moving, scale=scale, normalization=normalization,
                                        upsample_factor=50)
    assert info["status"] == "estimated"
    np.testing.assert_allclose(result["matrix"][:-1, -1], motion, atol=.02)
    np.testing.assert_allclose(info["pull_physical"], np.asarray(motion) * scale, atol=.03)
    warped, support = apply_registration(moving, result)
    assert support.mean() == pytest.approx(info["overlap_fraction"])
    assert np.corrcoef(reference[support], warped[support])[0, 1] > .96


def test_nonperiodic_padding_and_large_shift_acceptance_limits():
    reference = np.zeros((33, 75), dtype=np.float32)
    reference[9:20, 6:20] = np.random.default_rng(4).uniform(size=(11, 14))
    moving = shift(reference, (3, 44), order=0)
    circular, _ = register_translation(reference, moving, scale=(.4, .7), normalization=None)
    assert circular["matrix"][1, -1] == pytest.approx(-31.)
    options = dict(scale=(.4, .7), normalization=None, boundary="linear")
    linear, detail = register_translation(reference, moving, **options)
    np.testing.assert_allclose(linear["matrix"][:-1, -1], (3, 44))
    assert detail["overlap_fraction"] == pytest.approx(30*31/(33*75))
    result, detail = register_translation(reference, moving, max_shift=(2, 20), **options)
    assert result is None and detail["status"] == "outside_shift_limit"
    result, detail = register_translation(reference, moving, min_overlap=.8, **options)
    assert result is None and detail["status"] == "insufficient_overlap"


def test_constant_pair_is_structured_rejection():
    result, detail = register_translation(np.ones((4, 7)), np.arange(28).reshape(4, 7), scale=(1, 1))
    assert result is None and detail["status"] == "constant_image"


@pytest.mark.parametrize("mode,accumulate", [("reference", True), ("consecutive", True), ("consecutive", False)])
def test_temporal_anchor_and_frame_access(mode, accumulate):
    reference = np.random.default_rng(14).normal(size=(14, 17))
    frames = [np.roll(reference, movement, axis=1) for movement in (0, 1, 3, 4)]
    accessed = []

    class Reader:
        def __len__(self):
            return len(frames)

        def __getitem__(self, index):
            accessed.append(index)
            return frames[index]

    result, diagnostics = register_translation_stack(Reader(), scale=(1, .6), mode=mode,
                                                     reference_index=1, accumulate=accumulate)
    target = [-1., 0., 2., 3.] if mode == "reference" or accumulate else [-1., 0., 2., 1.]
    np.testing.assert_allclose(result["matrix"][:, 1, -1], target)
    assert accessed == [1, 2, 3, 0]
    assert diagnostics[1]["status"] == "reference"


@pytest.mark.parametrize("options,match", [
    ({"upsample_factor": True}, "upsample"), ({"normalization": "power"}, "normalization"),
    ({"min_overlap": np.nan}, "finite"), ({"max_shift": [1]}, "limits"),
    ({"boundary": "linear", "disambiguate": True}, "periodic"),
])
def test_invalid_options(options, match):
    reference = np.arange(42).reshape(6, 7)
    with pytest.raises(ValueError, match=match):
        register_translation(reference, reference, scale=(1, 1), **options)


def test_real_space_disambiguation_warning_is_reported_as_rejection(monkeypatch):
    import warnings
    from qlivecell.registration import translation

    def degenerate(*args, **kwargs):
        warnings.warn("Requested shift could not be determined (disambiguation is degenerate).")
        return (0., 0.), 0., 0.

    monkeypatch.setattr(translation, "phase_cross_correlation", degenerate)
    reference = np.arange(42).reshape(6, 7)
    result, info = register_translation(reference, reference, scale=(1, 1), disambiguate=True)
    assert result is None and info["status"] == "ambiguous_periodic_shift"
    assert len(info["estimator_warnings"]) == 1


@pytest.mark.parametrize("options,error,match", [
    ({"normalization": "power"}, ValueError, "normalization"),
    ({"upsample_factor": True}, ValueError, "upsample_factor"),
    ({"boundary": np.array(["periodic"])}, ValueError, "boundary"),
    ({"disambiguate": "yes"}, ValueError, "disambiguate"),
    ({"boundary": "linear", "disambiguate": True}, ValueError, "periodic"),
    ({"min_overlap": np.nan}, ValueError, "min_overlap"),
    ({"min_overlap": 1.1}, ValueError, "min_overlap"),
    ({"max_shift": [1]}, ValueError, "max_shift"),
    ({"max_shift": [-1, 2]}, ValueError, "max_shift"),
    ({"max_shift": True}, ValueError, "max_shift"),
    ({"mode": "first"}, ValueError, "mode"),
    ({"reference_index": 1}, ValueError, "reference_index"),
    ({"accumulate": "yes"}, ValueError, "accumulate"),
    ({"scale": (1,)}, ValueError, "scale"),
    ({"scale": (0, 1)}, ValueError, "scale"),
    ({"unknown_option": 1}, TypeError, "unknown_option"),
])
def test_single_observation_validates_configuration_before_reading(options, error, match):
    class SingletonReader:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            pytest.fail(f"Pixels read before validating configuration at observation {index}.")

    with pytest.raises(error, match=match):
        register_translation_stack(SingletonReader(), **dict({"scale": (1, 1)}, **options))


@pytest.mark.parametrize("shape,scale", [((5, 6), (.4, .3)), ((3, 5, 6), (2., .4, .3))])
def test_valid_single_observation_returns_identity(shape, scale):
    registration, diagnostics = register_translation_stack(
        [np.ones(shape)], scale=scale, mode="consecutive", upsample_factor=4,
        normalization=None, boundary="linear", max_shift=scale, min_overlap=.8,
    )
    assert registration["frames"] == 1
    assert registration["scale"] == scale
    np.testing.assert_array_equal(registration["matrix"], np.eye(len(shape) + 1)[None])
    assert diagnostics == [dict(status="reference", observation_index=0, reference_index=0)]
