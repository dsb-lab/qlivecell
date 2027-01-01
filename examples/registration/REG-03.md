# Optional registration_tools adapter

Use the [pinned upstream revision](https://github.com/gatocor/registration_tools/tree/458be625c2b14f1aa0f38f76d281d467c5c873a3) in a separate environment. The SimpleITK backend needs SimpleITK. The VT backend needs the licensed VT-Python and libVT runtime from its own distribution. The upstream README declares MIT for the Python wrapper. The pinned source has no dedicated license text. The VT distributions have separate Inria terms, including restrictions on commercial use, exploitation and distribution. [VT-Python source and distribution information](https://gitlab.inria.fr/morpheme/vt-python)

```python
from qlivecell.registration import apply_registration
from qlivecell.registration.registration_tools import register_with_tools

for backend, model in (("vt", "rigid"), ("sitk", "affine")):
    transform, details = register_with_tools(
        reference_yx, moving_yx, scale=(.42, .69),
        backend=backend, transformation=model, pyramid_levels=1,
    )
    if transform is not None:
        registered, support = apply_registration(moving_yx, transform)
    print(backend, details["status"])
```

The example uses spacing in micrometres in YX order. Use ZYX spacing for a native volume. Both backends accept `translation`, `rigid`, `affine` and `vectorfield`. For a field, `grid_spacing=1` stores a dense grid. Larger values store a coarser displacement grid. VT uses Inria's block matching as developed by Ourselin, Malandain and colleagues. Guignard Lab's original registration-tools wrapped this method for 3D microscopy. Its manual cites Guignard et al. (2014) on spatiotemporal embryo registration. This adapter calls the later gatocor implementation. Fiuza et al. (2025) uses the related VT-Python implementation for gastruloid motion analysis. [Original Guignard Lab software](https://github.com/GuignardLab/registration-tools) · [Guignard et al. (2014)](https://doi.org/10.1109/ISBI.2014.6867986) · [Fiuza et al. (2025)](https://doi.org/10.1016/j.cdev.2025.204043) The SimpleITK optimizer and metric are chosen by the upstream wrapper. [VT block matching](https://doi.org/10.1016/S0262-8856(00)00052-4) · [SimpleITK registration overview](https://simpleitk.readthedocs.io/en/master/registrationOverview.html)

Raised backend errors, malformed returned maps and unverified identity estimates have distinct outcomes. `estimated` means a non-identity map passed format and geometry validation. Optimizer status and independently verified accuracy require separate evidence. A known identity can be supplied directly to the common transform API. [Executed translation, rigid and affine examples](REG-03.ipynb)

[Full lineage and BibTeX](README.md#scientific-and-software-lineage)
