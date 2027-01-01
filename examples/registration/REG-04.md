# Experimental deformable registration

TV-L1 and iterative Lucas–Kanade use the scikit-image array-grid solvers. Their regularization and neighborhoods use sample coordinates, so equal smoothing in different axes spans different physical distances in anisotropic data. Use the same explicit scale in all comparisons. `normalization="joint01"` jointly sets both images to a common intensity range. This choice can substantially change the estimate. [Optical flow APIs](https://scikit-image.org/docs/stable/api/skimage.registration.html) · [TV-L1](https://doi.org/10.1007/978-3-540-74936-3_22) · [Dense iLK](https://doi.org/10.1109/ICIP.2005.1529706)

ITK-Elastix requires the separate `itk-elastix` runtime. It fits on the physical grid and returns the fixed-grid Transformix field. Its B-spline model can take substantially more CPU time and RAM. Texture, optimizer choices and true biological motion can affect both error and acquired support. [Elastix methods](https://doi.org/10.1109/TMI.2009.2035616) · [ITK-Elastix licensing](https://github.com/InsightSoftwareConsortium/ITKElastix/blob/main/LICENSE)

```python
from qlivecell.registration import apply_registration
from qlivecell.registration.deformable import register_elastix, register_optical_flow

scale_zyx = (1.45, .55, .72)
settings = {"scale": scale_zyx}

tvl1 = register_optical_flow(reference_zyx, moving_zyx, method="tvl1", normalization="joint01", **settings)
ilk = register_optical_flow(reference_zyx, moving_zyx, method="ilk", **settings)
bspline = register_elastix(reference_zyx, moving_zyx, model="bspline", **settings)
registered, acquired_support = apply_registration(moving_zyx, bspline)
```

Compare landmark residuals and support on the same native coordinates. The example uses known synthetic deformation and reports median and tail errors. [Executed nonlinear example](REG-04.ipynb)

[Registration lineage and BibTeX](README.md#scientific-and-software-lineage)
