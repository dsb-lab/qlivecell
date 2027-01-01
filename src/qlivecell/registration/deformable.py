"""Experimental native-grid adapters for optical flow and ITK-Elastix.

TV-L1: Zach, Pock and Bischof (2007), doi:10.1007/978-3-540-74936-3_22.
Lucas–Kanade: Lucas and Kanade (1981); scikit-image uses Le Besnerais and
Champagnat (2005), doi:10.1109/ICIP.2005.1529706.
Elastix: Klein et al. (2010), doi:10.1109/TMI.2009.2035616.
"""
from tempfile import TemporaryDirectory

import numpy as np

from .transforms import _integer, _new_registration
from .translation import _image_pair


def _flow_estimator(method, normalization):
    if not isinstance(method, str) or method not in ("tvl1", "ilk"):
        raise ValueError("method must be 'tvl1' or 'ilk'.")
    if normalization is not None and (not isinstance(normalization, str) or normalization != "joint01"):
        raise ValueError("normalization must be None or 'joint01'.")

    from skimage.registration import optical_flow_ilk, optical_flow_tvl1

    return optical_flow_tvl1 if method == "tvl1" else optical_flow_ilk


def register_optical_flow(reference, moving, *, scale, method, normalization=None, **options):
    """Estimate a pull field with scikit-image on the array sample grid.

    The regularization operates in index coordinates. Physical spacing is
    retained for interpretation and is not supplied to the optical flow solver.
    """
    estimator = _flow_estimator(method, normalization)
    reference, moving, scale = _image_pair(reference, moving, scale)
    if any(image.min() == image.max() for image in (reference, moving)):
        raise ValueError("Optical flow requires nonconstant images.")
    if normalization == "joint01":
        low = min(reference.min(), moving.min())
        high = max(reference.max(), moving.max())
        with np.errstate(over="ignore"):
            span = high - low
        if not np.isfinite(span):
            amplitude = max(abs(low), abs(high))
            reference, moving = reference / amplitude, moving / amplitude
            low, span = low / amplitude, high / amplitude - low / amplitude
        reference, moving = (reference - low) / span, (moving - low) / span

    components = np.asarray(estimator(reference, moving, **options))
    if components.shape != (reference.ndim, *reference.shape):
        raise ValueError("Optical flow did not return one dense component per spatial axis.")
    return _new_registration(reference.shape, scale, field=np.moveaxis(components, 0, -1),
                             backend=f"scikit-image:{method}", transformation="vectorfield")


def _elastix_parameters(model, resolutions, iterations, spatial_samples, seed):
    if not isinstance(model, str) or model not in ("translation", "rigid", "affine", "bspline"):
        raise ValueError("Unsupported Elastix model.")
    resolutions = _integer(resolutions, "resolutions", 1)
    iterations = _integer(iterations, "iterations", 1)
    spatial_samples = _integer(spatial_samples, "spatial_samples", 1)
    seed = _integer(seed, "seed", 0)
    return resolutions, iterations, spatial_samples, seed


def register_elastix(reference, moving, *, scale, model="bspline", resolutions=3, iterations=180,
                     spatial_samples=4096, seed=741):
    """Estimate a physical registration and convert Transformix's XYZ field to v1 indices."""
    resolutions, iterations, spatial_samples, seed = _elastix_parameters(model, resolutions, iterations, spatial_samples, seed)
    reference, moving, scale = _image_pair(reference, moving, scale)
    if any(image.min() == image.max() for image in (reference, moving)):
        raise ValueError("Elastix requires nonconstant images.")

    import itk

    fixed, floating = (itk.image_from_array(image.astype(np.float32, copy=False)) for image in (reference, moving))
    for image in (fixed, floating):
        image.SetSpacing(scale[::-1])
    parameters = itk.ParameterObject.New()
    settings = parameters.GetDefaultParameterMap(model, resolutions)
    settings["MaximumNumberOfIterations"] = (str(iterations),)
    settings["NumberOfSpatialSamples"] = (str(spatial_samples),)
    settings["RandomSeed"] = (str(seed),)
    settings["WriteResultImage"] = ("false",)
    parameters.AddParameterMap(settings)
    # Both Elastix and Transformix can emit files during a call.
    with TemporaryDirectory(prefix="qlivecell-elastix-") as work:
        _, fitted = itk.elastix_registration_method(fixed, floating, parameter_object=parameters,
                                                     log_to_console=False, output_directory=work)
        result = itk.transformix_deformation_field(floating, fitted, log_to_console=False, output_directory=work)
        field = itk.array_from_image(result)
    if (field.shape != reference.shape + (reference.ndim,)
            or not np.allclose(tuple(result.GetSpacing()), scale[::-1], rtol=1e-6, atol=0)
            or not np.allclose(tuple(result.GetOrigin()), 0)
            or not np.allclose(np.asarray(result.GetDirection()), np.eye(reference.ndim))):
        raise ValueError("Transformix did not return the expected fixed physical grid.")
    displacement = (field[..., ::-1] / scale).astype(field.dtype, copy=False)
    return _new_registration(reference.shape, scale, field=displacement,
                             backend=f"ITK-Elastix:{model}", transformation="vectorfield")
