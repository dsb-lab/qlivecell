# Standalone registration

`qlivecell.registration` estimates subpixel translations on equal native
YX images and ZYX stacks on the CPU. The same toolbox can apply and compose
affine and displacement-field pull maps and register calibrated TIFF
acquisitions on a selected channel. It uses NumPy, SciPy and scikit-image
from the base installation.

- [Pull maps, interpolation and acquired support](REG-01.ipynb)
- [Subpixel translation and singleton sequence validation](REG-02.ipynb)
- [Optional VT and SimpleITK guide](REG-03.md) · [Translation, rigid and affine notebook](REG-03.ipynb)
- [Experimental deformable backend guide](REG-04.md) · [Nonlinear registration notebook](REG-04.ipynb)
- [TIFF acquisition guide](REG-05.md) · [Central reference and multichannel notebook](REG-05.ipynb)

The optional VT and SimpleITK adapters use the pinned original gatocor
implementation. VT has separate unresolved licensing conditions. TV-L1,
iterative Lucas–Kanade and ITK-Elastix are experimental choices. Use
`fit_acquisition` for direct or consecutive registration of a calibrated
TIFF series or numbered TIFF directory, including transform-only saving and
optional registered TIFF export.

## Estimate from one channel and apply to all channels

For a qlivecell acquisition arranged as TZCYX, select the registration
channel and specify the native voxel spacing in ZYX order. The example uses
micrometres. For a 2D image select its Z plane and pass only YX spacing.

```python
import numpy as np

from qlivecell.registration import apply_registration, register_translation, save_registration

reference_channel = 0
scale_zyx = (2.0, 0.35, 0.35)
registration, details = register_translation(
    acquisition[0, :, reference_channel],
    acquisition[1, :, reference_channel],
    scale=scale_zyx,
    min_overlap=0.6,
)
if registration is None:
    raise ValueError(details["status"])

moving_czyx = np.moveaxis(acquisition[1], 1, 0)
registered_czyx, acquired_zyx = apply_registration(moving_czyx, registration)
save_registration(registration, "reference-0-pull-from-observation-1")
```

`register_translation_stack` accepts indexed TYX or TZYX images and reads
one observation at a time. In `mode="reference"` it fits each observation
against `reference_index`. In `mode="consecutive"` it fits adjacent pairs
outward from the anchor. With `accumulate=True`, it composes those fits
into maps that share the anchor grid. The estimator validates settings
before reading observations, including for a one-observation sequence.
A rejected estimate returns diagnostics for the attempted fits.

## Coordinate and support conventions

- Each map takes a reference sample-center coordinate and returns its
  coordinate in the moving image. Both coordinates and field components use
  native sample indices in YX or ZYX order. `scale` gives the physical
  size of each sample step. Translation's `max_shift` uses those physical
  units.
- Use `order=1` for linearly resampled intensities and `order=0` for
  nearest-sampled integer labels. The returned Boolean support distinguishes
  acquired samples from the specified fill. Keep the original data and
  use native intensities for native fluorescence measurements.
- `compose_registrations(first, second)` produces `first(second(x))`.
  Compose maps before resampling to sample the original image once.
  Composition with a float64 input field preserves float64 precision.
- V1 NPZ stores the composed map and its standard metadata. Reopening restores
  endpoint support only. To recover intermediate acquired support, retain the component maps
  separately and pass them to `map_points` or `apply_registration` as a
  pair `support_chain` in reference-to-moving traversal order.
- Keep original observation identities and acquisition times with the source
  data. Standalone acquisition export writes a separate derived TIFF and
  support raster. Registration-guided tracking has its own research scope.

## Scientific and software lineage

- **VT and block matching.** Sébastien Ourselin and colleagues developed the
  robust multiscale registration methods. Grégoire Malandain and colleagues
  continued development and maintenance of the Inria VT block-matching
  implementation. Sébastien Ourselin, Alexis Roche, Gérard Subsol, Xavier
  Pennec and Nicholas Ayache (2001), *Reconstructing a 3D structure from
  serial histological sections*, *Image and Vision Computing* 19(1–2),
  25–31. [2001 paper](https://doi.org/10.1016/S0262-8856(00)00052-4) ·
  [2000 block-matching framework](https://doi.org/10.1007/978-3-540-40899-4_57) ·
  [Inria VT-Python](https://gitlab.inria.fr/morpheme/vt-python)
- **Original microscopy software and associated method.** Léo Guignard's
  Guignard Lab `registration-tools` wraps block matching for spatial and
  temporal registration of 3D microscopy. Its manual cites Léo Guignard,
  Christophe Godin, Ulla-Maj Fiuza, Lars Hufnagel, Patrick Lemaire and
  Grégoire Malandain (2014), *Spatio-temporal registration of embryo images*,
  *2014 IEEE 11th International Symposium on Biomedical Imaging (ISBI)*,
  pp. 778–781. The paper describes alignment of embryo time series using
  spatiotemporal landmarks. Cite the repository for the software itself.
  [Original repository](https://github.com/GuignardLab/registration-tools) ·
  [Manual and its citations](https://github.com/GuignardLab/registration-tools/blob/fe49bcf/User-manual/usage/user-manual.tex#L31) ·
  [2014 paper](https://doi.org/10.1109/ISBI.2014.6867986)
- **Subsequent implementation and qlivecell.** `gatocor/registration_tools`
  is the intended optional dependency for the external adapter. It provides
  the v1 interchange format that qlivecell implements independently.
  qlivecell's standalone translation estimator directly uses scikit-image
  phase cross-correlation, based on Guizar-Sicairos, Thurman and Fienup
  (2008). [Pinned gatocor implementation](https://github.com/gatocor/registration_tools/tree/458be625c2b14f1aa0f38f76d281d467c5c873a3) ·
  [Subpixel registration paper](https://doi.org/10.1364/OL.33.000156)
- **Biological applications.** Fiuza et al. (2025), *Morphogenetic
  constraints in the development of gastruloids: Implications for mouse
  gastrulation*, *Cells & Development* 183, 204043. The study's public
  methods describe rigid and nonlinear VT-Python block matching for
  analysis of gastruloid motion and deformation. The original software
  manual also cites Guignard et al. (2020) on ascidian embryogenesis and
  McDole et al. (2018) on post-implantation mouse development.
  [Fiuza et al. (2025)](https://doi.org/10.1016/j.cdev.2025.204043) ·
  [Gastruloid image-analysis methods](https://www.biorxiv.org/content/10.1101/2024.12.12.628151v2.full) ·
  [Guignard et al. (2020)](https://doi.org/10.1126/science.aar5663) ·
  [McDole et al. (2018)](https://doi.org/10.1016/j.cell.2018.09.031)

[Downloadable BibTeX](references.bib) · [Experiment-specific citation proposal](../../docs/experiment-citations.md)
