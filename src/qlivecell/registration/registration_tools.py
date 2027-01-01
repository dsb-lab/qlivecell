"""Optional adapter for upstream gatocor/registration_tools v1.

Tested at 458be625c2b14f1aa0f38f76d281d467c5c873a3. The wrapper is
MIT-declared. VT-Python and VT have separate Inria license terms.

The original Guignard Lab registration-tools (3D-registration) wraps Inria
block matching developed by Ourselin, Malandain and colleagues. See Ourselin
et al. (2001), doi:10.1016/S0262-8856(00)00052-4, and the original software
manual's associated method reference, Guignard et al. (2014),
doi:10.1109/ISBI.2014.6867986. Guignard et al. (2020),
doi:10.1126/science.aar5663, and Fiuza et al. (2025),
doi:10.1016/j.cdev.2025.204043, are biological applications.
See examples/registration/README.md for the full lineage and references.
"""
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from .transforms import _integer, _validated_registration
from .translation import _image_pair


def _tools_parameters(backend, transformation, pyramid_levels, grid_spacing):
    if not isinstance(backend, str) or backend not in ("vt", "sitk"):
        raise ValueError("backend must be 'vt' or 'sitk'.")
    if not isinstance(transformation, str) or transformation not in ("translation", "rigid", "affine", "vectorfield"):
        raise ValueError("Unsupported registration_tools transformation.")
    return _integer(pyramid_levels, "pyramid_levels", 0), _integer(grid_spacing, "grid_spacing", 1)


def register_with_tools(reference, moving, *, scale, backend, transformation="rigid",
                        pyramid_levels=2, grid_spacing=1, **backend_options):
    """Return a validated pair map and status, or None and the rejection reason.

    The pinned upstream API exposes neither VT retry exhaustion nor a
    SimpleITK stop condition. A raised exception is a backend error.
    Returned identity is unverified, including VT's silent fallback.
    A non-identity estimate passes map validation and still needs scientific
    accuracy assessment. An explicitly supplied identity can be used
    directly with the common transform API.
    """
    pyramid_levels, grid_spacing = _tools_parameters(backend, transformation, pyramid_levels, grid_spacing)
    reference, moving, scale = _image_pair(reference, moving, scale)
    diagnostics = dict(backend=backend, transformation=transformation, pyramid_levels=pyramid_levels,
                       grid_spacing=grid_spacing, convergence_reported=False, optimizer_status=None)
    if any(image.min() == image.max() for image in (reference, moving)):
        return None, dict(diagnostics, status="constant_image")

    import registration_tools as tools

    try:
        diagnostics["package_version"] = version("registration_tools")
    except PackageNotFoundError:
        diagnostics["package_version"] = None
    try:
        raw = tools.register_pair(reference, moving, scale=scale, backend=backend,
                                  transformation=transformation, pyramid_levels=pyramid_levels,
                                  grid_spacing=grid_spacing, **backend_options)
    except (RuntimeError, ValueError) as error:
        return None, dict(diagnostics, status="backend_error", message=str(error))
    try:
        result = _validated_registration(raw)
        expected_kind = "field" if transformation == "vectorfield" else "affine"
        if (result["shape"] != reference.shape or result["scale"] != scale or result["frames"] is not None
                or result["kind"] != expected_kind or result["backend"] != backend
                or result["transformation"] != transformation):
            raise ValueError("Backend result does not match the requested pair geometry or model.")
    except (TypeError, ValueError) as error:
        return None, dict(diagnostics, status="invalid_backend_result", message=str(error))

    if result["kind"] == "affine":
        matrix = result["matrix"]
        # Bound component excursions over the reference grid, including a
        # tiny linear coefficient acting over a large field of view.
        magnitude = np.max(np.abs(matrix[:-1, -1]) +
                           np.abs(matrix[:-1, :-1] - np.eye(reference.ndim)) @ (np.asarray(reference.shape) - 1))
    else:
        field = result["field"]
        magnitude = max(float(field.max()), -float(field.min()))
    diagnostics["max_excursion_bound_samples"] = float(magnitude)
    if magnitude <= 1.e-6:
        return None, dict(diagnostics, status="identity_unverified")
    return result, dict(diagnostics, status="estimated")


def apply_registration_tools(image, registration):
    """Use the original backend wrapper for verified finite intensity pairs.

    The returned support is final sampling support. Use the independent
    qlivecell sampler when integer label exactness or route support is needed.
    """
    registration = _validated_registration(registration)
    image = np.asarray(image)
    if (registration["frames"] is not None or image.shape != registration["moving_shape"]
            or image.dtype.kind not in "iuf" or not np.isfinite(image).all()):
        raise ValueError("Supply one finite real moving image on the registration grid.")

    import registration_tools as tools

    dtype = np.float32 if image.dtype.itemsize <= 2 or image.dtype == np.float32 else np.float64
    pixels = tools.apply_registration(image.astype(dtype, copy=False), registration,
                                      order=1, boundary="constant", fill_value=0)
    mask = tools.apply_registration(np.ones(image.shape, dtype=bool), registration,
                                    order=0, boundary="constant", fill_value=0)
    return pixels, mask
