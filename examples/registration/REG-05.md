# Register a TIFF acquisition on one channel

`TiffAcquisition` reads native arrays in TZCYX convention using the existing TIFF readers. It opens compressed addressable plane pages or a memory-mappable series and supports qlivecell's numbered split TIFF convention. Spatial calibration must come from the TIFF or an explicit calibration. Registration uses the selected channel and applies the same pull map to all channels sharing the grid.

```python
from qlivecell.registration.acquisition import (
    TiffAcquisition, export_registered, fit_acquisition, iter_registered,
    load_acquisition_registration, map_acquisition_points, save_acquisition_registration,
)

source = TiffAcquisition("original.ome.tif")
registration, diagnostics = fit_acquisition(
    source, channel=1, reference=50, mode="consecutive", backend="translation",
    upsample_factor=20,
)
if registration is None:
    raise ValueError(diagnostics)

save_acquisition_registration("transforms-only", source, registration, channel=1)
registration, metadata = load_acquisition_registration("transforms-only", source)
for observation, registered_zcyx, acquired_zyx in iter_registered(source, registration):
    # Process or display one derived observation.
    pass

# Coordinates use native YX for one Z plane and ZYX for volumes.
original_zyx, support = map_acquisition_points(source, registration, 99, [[1., 40., 60.]])
native_zcyx = source.read(99)
export_registered("derived", source, registration, channel=1)
```

The example assumes at least 100 observations, two channels and a Z stack. Positions are zero-based. Use `source.source_indices[observation]` when looking up a numbered input observation. For direct registration select `mode="reference"`. The historical convenience settings `reference="first"` and `reference="previous"` select observation zero with direct and consecutive fitting respectively.

The `backend` values are `translation`, `vt`, `sitk`, `tvl1`, `ilk` and `elastix`. Pass backend-specific settings such as `transformation="rigid"` for VT or SimpleITK, `normalization="joint01"` for flow, or `model="bspline"` for Elastix. Optional adapter libraries and licensing follow their standalone instructions. [VT and SimpleITK](REG-03.md) · [Optical flow and Elastix](REG-04.md)

Consecutive mode stores adjacent v1 maps in both directions away from the anchor. Maps are evaluated in anchor-to-observation order at each chunk of coordinates. Each output intensity samples its original channel once. The Boolean support requires every intermediate sample to be acquired. A transform-only bundle keeps the adjacent maps so support can be evaluated after reopening. An optional derived TIFF export also writes the support as a separate TZYX array.

The manifest records each source filename, checksum and resolved TIFF axis layout before normalization to TZCYX. It also records source indices, timing, spacing, registration channel, anchor and coordinate convention, backend settings and available package versions. Reopen using the same resolved layout for each file. For example, an ambiguous TIFF originally opened with `axes="ZCYX"` must reopen with that interpretation even when swapping Z and C gives the same shape. Preview bundles without per-file layouts must be recreated from the original acquisitions with the intended axes.

Acquired support uses strict bounds at native sample centers on every intermediate map. In a synthetic nonlinear route with the same analytic field, the coarse representation disagreed with analytical support at 6 exact-boundary voxels over 8 observations and 37 over 24 observations. The latter run had approximately 4.64 million analytically acquired voxels. All disagreements occurred at analytically exact sample-center boundaries. The support rule uses the same strict comparisons for dense and coarse grids.

The original TIFF remains the quantitative source. Use `map_acquisition_points` to obtain original-grid coordinates and `TiffAcquisition.read` for original intensities. Measurement over transformed regions belongs to future quantification work. [Executed central reference example](REG-05.ipynb)

[Registration lineage and BibTeX](README.md#scientific-and-software-lineage) · [Experiment-specific citation proposal](../../docs/experiment-citations.md)
