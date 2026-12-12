# Microscopy preprocessing in qlivecell

Preprocessing changes the image supplied to segmentation. It can reduce a camera
offset, uneven illumination, background fluorescence or noise that hides cell
boundaries. It can also suppress real structures or introduce false boundaries.
Identify the likely artifact first. A useful approximation to image formation is
$Y=g(\mathbf{x},t)[h*S]+B(\mathbf{x},t)+\eta$, where $S$ is the specimen,
$h$ the optical point spread function, $g$ a gain field, $B$ an additive
background and $\eta$ noise. Different terms require different corrections.
For example, subtracting a background leaves a foreground gain gradient in
place. Local contrast changes also leave PSF blur unresolved.

Pass a list of dictionaries as `preprocessing_args` to `cellSegTrack`. Omit
it or pass `[]` to leave the selected segmentation inputs unchanged. Steps
run in the listed order. Background subtraction followed by normalization
uses the residual to compute the normalization statistics. Changing the
order changes both the statistics and the units of any intensity-dependent
parameter. Model-native normalization is configured separately. Keep the
native reference for visualization, manual correction and biological
intensity measurements. Intensity-only operations preserve the pixel grid.
Spatial preprocessing can change the temporary model grid. Returned
labels are reconstructed on the native image grid before mask extraction.

For operations applied independently to each selected fluorescence
channel and observation, `scope="plane"`
reduces or filters YX separately for each Z. `scope="volume"` processes ZYX
per channel. Both scopes can prepare independent 2D or direct 3D inference.
The pipeline works with CYX planes or ZCYX observations. Direct 3D uses a
full prepared observation. Spatial transformations operate only as the
last step and have their own scope requirements. The independent 2D executor streams plane-only
operations and can stream a final volume-dependent percentile, min-max or
Z-score operation. Earlier steps in that path can materialize a selected
intermediate volume. Future operations described below have no catalogue
API or streaming guarantees yet.

## Classification of preprocessing operations

The preprocessing milestone includes 34 available operations. Calibrated,
paired-channel and temporal background subtraction share the same operation.
The catalogue marks blocked and deferred methods in their descriptions.
Categories reflect primary function, and some methods serve more than one purpose.

| Category | Operation |
|---|---|
| **Intensity normalization** | [StarDist percentile normalization](#stardist-percentile-normalization) |
|  | [Min-max normalization](#min-max-normalization) |
|  | [Z-score normalization](#z-score-normalization) |
|  | [Robust Z-score normalization](#robust-z-score-normalization) |
|  | [Local percentile normalization](#local-percentile-normalization) |
|  | [Histogram matching](#histogram-matching) |
| **Contrast enhancement** | [CLAHE](#clahe) |
|  | [Gamma correction](#gamma-correction) |
|  | [Sigmoid correction](#sigmoid-correction) |
|  | [Intensity inversion](#intensity-inversion) |
| **Fixed intensity transformations** | [Dtype-range conversion to float32](#dtype-range-conversion-to-float32) |
|  | [Fixed intensity gain](#fixed-intensity-gain) |
|  | [Fixed-range intensity clipping](#fixed-range-intensity-clipping) |
| **Denoising** | [Gaussian filtering](#gaussian-filtering) |
|  | [Median filtering](#median-filtering) |
|  | [Bilateral filtering](#bilateral-filtering) |
|  | [Non-local means](#non-local-means) |
|  | [Total variation](#total-variation) |
|  | [Anisotropic diffusion](#anisotropic-diffusion) |
|  | [Anscombe transformation](#anscombe-transformation) |
| **Background subtraction** | [Calibrated background subtraction](#calibrated-background-subtraction) |
|  | [Rolling ball](#rolling-ball) |
|  | [Gaussian background subtraction](#gaussian-background-subtraction) |
|  | [White top-hat](#white-top-hat) |
|  | [Black top-hat](#black-top-hat) |
|  | [Channel background subtraction](#channel-background-subtraction) |
|  | [Temporal background subtraction](#temporal-background-subtraction) |
| **Boundary enhancement** | [Unsharp masking](#unsharp-masking) |
|  | [Difference of Gaussians](#difference-of-gaussians) |
| **Optical artifact correction** | [Flat-field correction](#flat-field-correction) |
|  | [Multiplicative illumination correction](#multiplicative-illumination-correction) |
|  | [Depth-dependent attenuation correction](#depth-dependent-attenuation-correction) |
|  | [Photobleaching correction](#photobleaching-correction) |
|  | [Stripe removal](#stripe-removal) |
|  | [BaSiC/CIDRE](#basiccidre) |
| **Image restoration** | [Deconvolution](#deconvolution) |
|  | [Learned denoising](#learned-denoising) |
|  | [Learned deblurring](#learned-deblurring) |
|  | [Learned upsampling](#learned-upsampling) |
| **Spatial transformations** | [Isotropization](#isotropization) |
|  | [Spatial resampling](#spatial-resampling) |
| **Channel transformations** | [Channel combinations](#channel-combinations) |
|  | [Spectral unmixing](#spectral-unmixing) |

## Intensity normalization

Global normalization applies a common intensity mapping to a selected
plane or volume. Local normalization derives its mapping from a neighborhood
and can respond to variations in different parts of a field.

### StarDist percentile normalization

**Implemented as `stardist_normalizer`.** Translates and scales by two
chosen percentiles, $(I-P_{\min})/(P_{\max}-P_{\min}+10^{-20})$ in the
current float32 CSBDeep arithmetic. Useful before StarDist or other
fluorescence models expecting a percentiled input. A remote bright
sample has little influence if it remains beyond the high quantile. Program
defaults are `pmin=3`, `pmax=99.8`, `clip=False`. Use a valid ordered
pair in [0, 100]. Without clipping the tails can extend outside [0, 1].
Finite constants map to zero. Nonfinite values can propagate. Very narrow
spans and aggressive clipping can obscure signal. Volume streaming reuses
bounds for the output planes. Computing percentiles can still allocate
scratch proportional to one channel of the observation.

`preprocessing_args = [{"method": "stardist_normalizer", "scope": "plane"}]`
[Notebook](stardist_normalizer.ipynb) · [CSBDeep normalization](https://csbdeep.bioimagecomputing.com/doc/prediction.html#normalization)

### Min-max normalization

**Implemented as `minmax_normalizer`.** Maps observed extrema to [0, 1]
with $(I-I_{\min})/(I_{\max}-I_{\min})$. It has no tuning parameters beyond
scope. It supports a fixed model input range when the extremes are meaningful.
An isolated hot pixel can compress the entire foreground range. Constants
map to zero and nonfinite values are rejected. Boolean, integers through
16 bits and float16/32 give float32. Float64 and 32- or 64-bit integers
give float64. Wide integer differences are computed before floating
conversion. A volume extrema reduction can precede plane-wise output.

`preprocessing_args = [{"method": "minmax_normalizer", "scope": "volume"}]`
[Notebook](minmax_normalizer.ipynb)

### Z-score normalization

**Implemented as `zscore_normalizer`.** Subtracts $\mu$ and divides by
population $\sigma$ (ddof=0). This centers the distribution and sets its
spread. It preserves signed values, without clipping or a fixed range.
A model trained on standardized fluorescence can benefit from comparable
gain and offset across experiments. Outliers affect both moments, and
separate scopes can erase biologically relevant intensity differences.
Constants map to zero and nonfinite values are rejected. The output dtype
follows the min-max policy. The operation has no parameters beyond scope.
Internal bounded coordinates and incremental float64 moments use
plane-sized scratch on the volume-statistics path.

`preprocessing_args = [{"method": "zscore_normalizer", "scope": "volume"}]`
[Notebook](zscore_normalizer.ipynb) · [Variance algorithms](https://www.cs.yale.edu/publications/techreports/tr222.pdf)

### Robust Z-score normalization

**Available as `robust_zscore_normalizer`.** Subtracts the median and
divides by the normal-consistent median absolute deviation. The scale is
the raw MAD divided by 0.67448975, the standard normal 75th percentile.
A hot pixel has less leverage on the scale estimate. A large flat region
can have zero MAD even when real foreground is present. A nonconstant
region with zero MAD is rejected. Constant regions map to zero.

The only parameters are `method` and `scope`. Plane and volume scope
process each channel independently. Output is unclipped float64 and
dimensionless. Input must be finite and integer samples must be within
the exact float64 integer range through $2^{53}$ in magnitude.
Plane scope streams through independent 2D inference. Volume scope
materializes the output and uses a working array for the exact spatial
reduction of each channel volume.

```python
preprocessing_args = [{"method": "robust_zscore_normalizer", "scope": "plane"}]
```

[Educational notebook](robust_zscore_normalizer.ipynb) · [SciPy median absolute deviation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html)

### Local percentile normalization

**Available as `local_percentile_normalizer`.** Estimate low and high
percentiles on overlapping contextual windows and linearly interpolate
each bound between sampled positions. Use the result for dim structures
in widefield images with uneven intensity contrast. Small windows or
insufficient contrast floors can amplify noise.

`radius` is a required positive integer or spatial sequence in native
samples. It sets the window half-width and grid spacing in YX or ZYX.
Windows are cropped at boundaries. `pmin` and `pmax` default to 3 and
99, with $0\leq p_{\min}<p_{\max}\leq100$. `min_span` is a required
finite positive contrast floor in current intensity units. The signed,
unclipped float64 output divides the difference from the lower bound by
the larger of the local span and `min_span`.

Channels remain independent. Plane scope streams for independent 2D
inference. Volume scope uses interpolated ZYX fields and materializes
the output.

```python
preprocessing_args = [
    {"method": "local_percentile_normalizer", "scope": "plane", "radius": 48,
     "min_span": 8},
]
```

[Educational notebook](local_percentile_normalizer.ipynb) · [SciPy interpolation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interpn.html)

### Histogram matching

**Available as `histogram_matching`.** Maps quantiles via the source CDF
and interpolated reference inverse CDF.
This can align image distributions across acquisition batches when reference
and sample composition are comparable. It can erase biological differences
in population abundance or intensity. Tied source values remain tied.

Supply a `reference` NumPy array in CYX order for plane scope or ZCYX
order for volume scope. Its channels must match the order of the input
at this preprocessing step. Its spatial size can differ. The CYX
reference is reused across Z. Each channel is independent. Output is
float64 in the reference intensity units. Values must be finite and
integer samples must fit the exact float64 integer range through
$2^{53}$ in magnitude. A constant source maps to the highest reference
value.

Plane scope streams through independent 2D inference. Volume scope
materializes the output. The algorithm keeps a reference copy and uses
regional sorting and inverse-index workspaces.

```python
preprocessing_args = [
    {"method": "histogram_matching", "scope": "plane", "reference": reference_yx[None]},
]
```

[Educational notebook](histogram_matching.ipynb) · [Scikit-image histogram matching](https://scikit-image.org/docs/stable/api/skimage.exposure.html#skimage.exposure.match_histograms)

## Contrast enhancement

A global histogram transformation uses one mapping for the chosen domain.
CLAHE estimates local maps. All these transforms change the presentation
of structure to a model.

### CLAHE

**Available as `clahe`.** Equalizes clipped local histograms and interpolates
neighboring tile maps. It can expose dim boundaries in uneven fluorescence.
Noise, halos and tile artifacts depend on neighborhood and clip limit.

`kernel_size` is required. Give positive integer lengths in pixels as a
scalar or a YX tuple for plane scope and a ZYX tuple for volume scope.
Tiles must fit the image. `clip_limit` defaults to 0.01 and accepts values in
[0, 1]. Zero selects unclipped adaptive histogram equalization. `nbins`
defaults to 256 and accepts 2 to 16,384. Input can be uint8, uint16 or
finite floating values in [0, 1]. Scale signed intensities explicitly.
Scikit-image quantizes values, reflects image boundaries and returns
equalized values in [0, 1], including one for constant input. Output is
float32 for float16 or float32 input and float64 for camera counts or
float64 input.

Each fluorescence channel is independent. A plane-only pipeline streams
through independent 2D inference. Volume scope uses 3D histograms, with
in-memory workspace for one channel volume at a time. Tile histogram
memory grows with the number of tiles and bins.

```python
preprocessing_args = [
    {"method": "clahe", "scope": "plane", "kernel_size": (64, 64)},
]
```

[Educational notebook](clahe.ipynb) · [Scikit-image CLAHE reference](https://scikit-image.org/docs/stable/api/skimage.exposure.html#skimage.exposure.equalize_adapthist)

### Gamma correction

**Available as `gamma_correction`.** Maps finite floating intensities in
[0, 1] using a power law. Scale detector counts in a separate step. Maps
$u$ to $u^\gamma$. Gamma below one expands the dark end and can reveal dim
cells, while expanding noise too. Powers above one emphasize the bright range.
The finite positive exponent `gamma` defaults to 1. The output is float32
for float16 and float32 input, and float64 for float64 input. Very large
powers can compress dim details to zero at finite precision.

Use plane scope for 2D or direct 3D input. Every pixel is transformed
independently, so no additional Z, channel or temporal context is necessary.
Independent 2D inference streams planes without an intermediate volume.

```python
preprocessing_args = [
    {"method": "minmax_normalizer", "scope": "plane"},
    {"method": "gamma_correction", "scope": "plane", "gamma": 0.7},
]
```

[Educational notebook](gamma_correction.ipynb) · [Power-law intensity scaling](https://scikit-image.org/docs/stable/api/skimage.exposure.html#skimage.exposure.adjust_gamma)

### Sigmoid correction

**Available as `sigmoid_correction`.** The logistic map
$1/[1+\exp(-g(u-c))]$ expands contrast near midpoint $c$ and compresses
brightness extremes. A steep slope can conceal details in the tails.
`cutoff` is the midpoint in [0, 1] and defaults to 0.5. `gain` is a
finite positive slope factor and defaults to 10. Supply finite floating
inputs in [0, 1]. The endpoints follow the logistic curve without a final
rescaling. Output is float32 for float16 or float32 input and float64
for float64 input. The operation uses a temporary float64 working array.

Use plane scope for 2D and direct 3D input. Every pixel is transformed
independently, and independent 2D inference can stream selected planes.

```python
preprocessing_args = [
    {"method": "minmax_normalizer", "scope": "plane"},
    {"method": "sigmoid_correction", "scope": "plane", "cutoff": 0.35},
]
```

[Educational notebook](sigmoid_correction.ipynb) · [SciPy logistic function](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.expit.html)

### Intensity inversion

**Available as `intensity_inversion`.** Uses $a+b-I$ for known bounds. Applies
to dark foreground imaging when a model expects bright foreground.
Inversion also flips artifact polarity and changes background-filter
assumptions. The required `low` and `high` bounds are finite and
expressed in the input intensity units, with `low < high`.
All pixels must fall within the specified interval. Boolean, integer and
floating input through 64 bits are supported. Integer observations and
integer bounds must lie in the exact float64 integer range through
$2^{53}$ in magnitude. The output is float64 and preserves the input
intensity units.

Use plane scope for 2D and direct 3D. The same pointwise map applies
independently to all pixels and streams through 2D inference.

```python
preprocessing_args = [
    {"method": "intensity_inversion", "scope": "plane", "low": 0, "high": 4095},
]
```

[Educational notebook](intensity_inversion.ipynb)

[Contrast transforms](https://scikit-image.org/docs/stable/api/skimage.exposure.html)

## Fixed intensity transformations

Each operation acts independently on the selected channels. Both plane and
volume scopes are supported. Use plane scope to keep plane-wise streaming
during independent 2D inference. A volume-scoped step can cause the
existing executor to prepare a selected intermediate volume.

### Dtype-range conversion to float32

**Implemented as `dtype_range_to_float32`.** Supply `scope`; no other setting
is needed. The conversion follows scikit-image `img_as_float32`. Unsigned
integers use the dtype's fixed maximum, signed integers use their positive
maximum with a lower limit of −1, and Boolean values map to zero and one.
The scale is independent of observed image extrema. Min–max normalization
instead derives both endpoints from the provided image.

Floating values retain their units, and float64 narrows to float32. Existing
float32 input can be reused directly. Integer conversion allocates a
float32 result and can need a float64 temporary for wide types. Rounding
can collapse distinct counts. Nonfinite values and overflow when
narrowing extreme float64 values follow scikit-image behavior.

```python
preprocessing_args = [dict(method="dtype_range_to_float32", scope="plane")]
```

[Notebook](dtype_range_to_float32.ipynb)

### Fixed intensity gain

**Implemented as `intensity_gain`.** Supply `scope` and a finite positive
dimensionless `gain`. The output is $I_{out}=g I_{in}$. A gain can compensate
a known attenuation. It also scales noise and supplies no automatic
normalization or saturation. Multiplication is performed in the output
precision. Float32 and float64 retain their precision. Float16 promotes
to float32, and Boolean and integer inputs use float64. Counts outside
±2⁵³, nonfinite images, and overflowing gains or products are rejected.
Small values can underflow. The step allocates one image-sized output.

```python
preprocessing_args = [dict(method="intensity_gain", scope="plane", gain=1.3)]
```

[Notebook](intensity_gain.ipynb)

### Fixed-range intensity clipping

**Implemented as `intensity_clip`.** Supply `scope` and explicit finite
`lower` and `upper` bounds in input intensity units. Values outside
the interval are replaced by the nearest bound. Equal bounds produce
a constant image. In-range intensities stay on the same numerical scale.
Clipping does not stretch a distribution or reconstruct out-of-range
measurements.

The output dtype and finite-input rules match fixed gain. Fractional
bounds are supported for integer images through float64 output. Bounds
outside the output dtype range are rejected. The step allocates one
image-sized output and leaves the input intact.

```python
preprocessing_args = [dict(method="intensity_clip", scope="plane", lower=0, upper=1)]
```

The [notebook](intensity_clip.ipynb) also composes dtype conversion,
Gaussian smoothing, gain, and clipping before Sobel2D.

## Denoising

A denoiser should reduce unwanted fluctuations while preserving true
boundaries. Boundary enhancement later in the catalogue can boost both.

### Gaussian filtering

**Implemented as `gaussian`.** Uses separable Gaussian convolution to
reduce high-frequency fluctuations, such as additive read noise. This may
help dim detections until the same convolution erodes edges or merges cells.
Set `sigma` as a positive scalar or nonnegative YX/ZYX sequence.
`sigma_units` is `um` (default) or `px`. `truncate` defaults to 4.0
sigmas. `mode` defaults to `reflect` and also accepts `nearest`,
`mirror`, `wrap` and `constant`. Supply `cval` only with constant padding,
where it defaults to zero. Active filtering retains the numerical
intensity scale. Boolean, integers through 16 bits and float16/32 give
float32. Wider integers and float64 give float64. Zero axes are skipped.
Plane operations stream. Volume convolution uses the native volume.

`preprocessing_args = [{"method": "gaussian", "scope": "plane", "sigma": 1, "sigma_units": "px"}]`
[Notebook](gaussian.ipynb) · [SciPy Gaussian filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html)

### Median filtering

**Implemented as `median`.** Takes the middle-ranked value in a centered
rectangular or cuboidal neighborhood. It rejects salt-and-pepper noise
when impulses occupy a minority of that neighborhood. It can remove thin
structures or small true cells. Set `radius` in YX or ZYX order or as a
scalar. `radius_units` defaults to `um`, with physical half-width divided
by spacing and floored. The `px` option takes whole native steps.
Window size is $2r+1$. Zero axes are inactive. Modes and the constant-only
`cval` selection follow Gaussian filtering, with integer padding required
to fit its dtype exactly. The output retains dtype and intensity units.
Float16 uses a float32 workspace. Large neighborhoods can be expensive.
Planes stream independently and volume filtering uses its full context.

`preprocessing_args = [{"method": "median", "scope": "plane", "radius": 1, "radius_units": "px"}]`
[Notebook](median.ipynb) · [SciPy median filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html)

### Bilateral filtering

**Blocked.** Spatial and intensity weights can smooth noise while
preserving strong fluorescence edges. In tested scikit-image 0.26.0,
the spatial weights failed centered-kernel and reversal checks.
The installed optional OpenCV backend matched an independent circular
support calculation on float32 samples. Integration would require an
explicit backend dependency and precision policy for the base pipeline.
[Upstream correction](https://github.com/scikit-image/scikit-image/pull/8435)

### Non-local means

**Blocked.** Non-local means weights neighboring patch estimates by
similarity. Rare features may be smoothed and the search window adds
memory and time. In scikit-image 0.26.0 the fast mode changed on reversal
of a matched 2D control. The classic mode was closer to an independent
centered calculation, but retained smaller differences associated with
the directional early distance cutoff. A validated backend for the
required centered patch comparison is still needed.

### Total variation

**Implemented as `total_variation`.** Chambolle denoising balances squared
error against the sum of magnitudes of grouped forward differences. Set
a positive `weight` in the input intensity units. Higher values remove
more variation and can produce staircasing or attenuate real features.
`eps=2e-4` controls relative energy-change termination and
`max_num_iter=200` caps iterations. The approximation can stop before
convergence. The discrete forward stencil can respond differently after
reflection or rotation even when the continuous regularizer is isotropic.

Plane scope works independently on YX and streams for 2D inference.
Volume scope regularizes native ZYX per channel and requires a complete
volume. Physical spacings are unweighted, so the penalty acts per
sample step even when Z sampling differs from YX. Output uses signed float64
without normalization or clipping. Finite Boolean, integer and floating
samples through 64 bits are supported, with integers in ±2**53. The
backend uses gradient, dual and image-sized work arrays for each plane
or volume and releases these before the next channel.

`preprocessing_args = [{"method": "total_variation", "scope": "plane", "weight": 3.0}]`
[Notebook](total_variation.ipynb) · [Chambolle backend](https://scikit-image.org/docs/stable/api/skimage.restoration.html#skimage.restoration.denoise_tv_chambolle)

### Anisotropic diffusion

**Blocked.** Repeatedly diffuses signal using
gradient-dependent conductance to reduce flow across strong edges.
It may preserve object outlines in low-noise images, while conductance
choice, timestep and iterations can produce unstable or erased edges.
Plane or volume diffusion needs successive neighborhood updates.
The tested segmentation environment has no ITK, SimpleITK
or OpenCV contrib diffusion backend.
[Perona and Malik](https://authors.library.caltech.edu/records/1p8h5-5x870)

### Anscombe transformation

**Available as `anscombe_transform`.** A square-root transform,
$2\sqrt{x+3/8}$ for ideal Poisson counts, approximately stabilizes
shot-noise variance. It can make later denoising more consistent across
brightness levels. On its own it leaves noise present. Read noise,
offset and gain require a separate calibration or a generalized
transform. Inversion can be biased at low counts. The transform
itself is pointwise over any spatial shape.

Use plane scope for 2D and direct 3D. Input must contain finite,
nonnegative values in Poisson count units. Integer inputs must
be at most $2^{53}$ for exact conversion. Output is float64 in
transformed units. The operation needs one output buffer and
streams for independent 2D inference.

```python
preprocessing_args = [{"method": "anscombe_transform", "scope": "plane"}]
```

[Educational notebook](anscombe_transform.ipynb) · [Anscombe](https://doi.org/10.1093/biomet/35.3-4.246)

## Background subtraction

An additive background estimate $B$ is subtracted from the image. A gain
map models a different term and calls for division after subtracting a
suitable offset.

### Rolling ball

**Implemented as `rolling_ball`.** Places an ellipsoidal intensity cap
beneath bright features to estimate diffuse background in fluorescence.
Set `radius` (scalar or YX/ZYX), `radius_units` (`um` default or `px`)
and positive `kernel_height` in the current intensity units. Only
in-bounds neighbors constrain the cap. A broad cell or a dark impulse can
bias the estimate. The residual is float64 in input units with no implicit
clipping. Plane steps stream and large volume kernels can be expensive.
Center-only support is rejected.

`preprocessing_args = [{"method": "rolling_ball", "scope": "plane", "radius": 24, "radius_units": "px", "kernel_height": 25}]`
[Notebook](rolling_ball.ipynb) · [scikit-image rolling ball](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_rolling_ball.html)

### Gaussian background subtraction

**Implemented as `gaussian_background`.** Estimates $B=G_\sigma*I$ and
returns $I-B$. This can remove a broad additive gradient, but the
estimate includes genuine low-frequency fluorescence. Parameters follow
Gaussian filtering, plus `clip=False` by default. Set it to True to zero
negative residuals. The signed residual preserves input intensity units.
Boolean, 8-bit integers and float16 usually give float32. Other inputs,
including all supported constant-padding cases, give float64. Effective
non-singleton smoothing is required. Plane steps stream. A volume
estimate uses spatial volume context.

`preprocessing_args = [{"method": "gaussian_background", "scope": "plane", "sigma": 16, "sigma_units": "px"}]`
[Notebook](gaussian_background.ipynb) · [SciPy Gaussian filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html)

### White top-hat

**Implemented as `white_tophat`.** Subtracts a flat grayscale opening
(erosion followed by dilation) from the image. The discrete ellipse or
ellipsoid uses `radius` and `radius_units` (`um` default or `px`).
Modes and constant-only `cval` follow the list under Gaussian. It can
remove broad bright autofluorescence while revealing smaller bright
structures. A footprint that fits inside a cell can remove its interior.
Residuals keep native units and can be negative with elevated constant
padding. Unsigned input keeps dtype in nonconstant modes, Boolean then
gives uint8, and signed or integer constant-padding cases widen signed
types up to int64. Float16 gives float32; other supported floats keep
precision. Footprint construction and erosion workspace grow with size.
Plane steps stream and a volume opening requires its Z context.

`preprocessing_args = [{"method": "white_tophat", "scope": "plane", "radius": 34, "radius_units": "px"}]`
[Notebook](white_tophat.ipynb) · [SciPy opening and morphology](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_opening.html)

### Black top-hat

**Available as `black_tophat`.** Subtracts the image from its grayscale closing. It highlights
small dark wells and gaps in bright images, for example dark structures
in transmission. It can also enhance dark noise and promote false
separations. Footprint size and edge behavior matter in 2D or 3D.

Parameters, dtype promotion and padding follow
[white top-hat](#white-top-hat). Both use the same calibrated elliptical
footprints. Plane scope streams for independent 2D inference. Volume
scope materializes a ZYX result per channel within the observation.
Constant padding can produce signed edge residuals. The output retains
the current intensity units and leaves the input intact.

```python
preprocessing_args = [
    {"method": "black_tophat", "scope": "plane", "radius": 10, "radius_units": "px"},
]
```

[Educational notebook](black_tophat.ipynb) · [SciPy grayscale closing](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_closing.html)

### Calibrated background subtraction

**Implemented as `background_subtraction`.** Subtract a measured or estimated
additive field from temporary segmentation intensities.

```python
preprocessing_args = [
    dict(method="background_subtraction", scope="plane",
         target_channels=[0], background="measured_background.npy",
         background_axes="YX", scale=1.5, offset=6.0),
]
```

The correction is `weight * (scale * background + offset)`. Scale converts
reference values into the intensity units at this step. Offset is in target
units and is weighted with the rest of the correction. To subtract a uniform
offset independently of the mask, use a second unweighted operation with a
constant field. Supply scale and offset as scalars (defaults 1 and 0) or
sequences in `target_channels` order. `weight` is optional and accepts a
Boolean mask or continuous array in [0, 1]. Both the weight and its exact
`weight_axes` must be supplied together. A zero weight leaves signed input
values unchanged unless `clip=True`. Clipping then clears negative values on
each targeted channel. The default `clip=False` retains signed residuals.

`background` accepts a NumPy array or an external `.npy` file read through a
read-only memory map. Arrays require `background_axes` of YX, CYX, ZYX,
ZCYX, TYX, TCYX, TZYX or TZCYX. Weight arrays use the same axis conventions.
YX always matches the native image. An explicit Z or T matches its full
native extent. C is one array entry per target in the listed order.
Omitting T, Z or C explicitly shares the map along that axis. A time index
is the dense source observation position, starting at 0, even when TIFF
filenames start with a different number. External images must use aligned
axes and intensity units. Convert other file formats to NumPy with native
geometry intact and verify registration before supplying them.

Targets use zero-based native array indices and must be selected by
`segmentation_args["input_channels"]`. Reordered and repeated model
inputs receive the corresponding target correction. Untargeted channels
keep their numerical values. Apply this correction before channel
combination or spectral unmixing, while those identities are defined.
Earlier intensity transformations remain in execution order. They can
change the units of the model input, which must match the correction.

Both 2D and 3D are supported. Plane scope can stream independent planes
and volume scope processes an entire ZCYX observation. The calculation
uses an independent float64 output and one reusable spatial correction
buffer rather than a corrected movie. It validates finite values and
rejects integer inputs outside ±2**53 or unrepresentable arithmetic.
Supplied arrays and native intensities are unchanged.
[Notebook](background_subtraction.ipynb)

### Channel background subtraction

Use the calibrated operation with `reference="frame"` and
`source_channels` to read the corresponding **native unprocessed**
channel at each observation. The source can be outside the model input.
Provide one source shared by all targets or one source per target, in
target order. For example, set `source_channels=[1], target_channels=[0],
scale=1.5, offset=6.0` for a known registered detector relationship.
This mode uses the native reference already read by segmentation.
It requires native TIFF counts without a dtype-range conversion.

Choose the coefficients using independent calibration, matched optics and
registration. Shared target biology or different source footprints can
remove genuine signal or leave spatial artifacts. qlivecell applies the
provided coefficients and does not fit them from fluorescence or brightfield.

### Temporal background subtraction

Supply `source_channels` without `reference="frame"` to estimate an
independent static background once before segmentation and apply it at
the configured preprocessing step.

```python
preprocessing_args = [
    dict(method="background_subtraction", scope="plane",
         target_channels=[0], source_channels=[1],
         percentile=1.0, times=[0, 4, 8, 12], scale=1.5, offset=6.0),
]
```

`times` selects distinct dense observation positions, with all times
used by default. `percentile` accepts [0, 100]. Zero (the default) is
an incremental minimum and 50 is the median. Exact percentiles use
NumPy's linear interpolation. They reduce one Z and source channel at
a time in `tile_rows=32`-row blocks. Estimation uses native counts
before earlier preprocessing steps, even when subtraction appears later
in the list. This convention is independent of batch size and overlap.
Native TIFF intensity conversion is incompatible with this estimator.

Use `qlivecell.estimate_temporal_background(movie, source_channels=[1],
percentile=1, times=[0, 4, 8, 12])` to inspect, save or reuse the same
estimate independently. The input is TZCYX, including singleton Z for
2D, and the result is an ordinary ZCYX array in the selected channel
order. Minimum preserves source dtype and uses one running output.
Percentiles keep the output plus a float64 block of
`len(times) * tile_rows * X` samples and reduction scratch.

For configured estimation, a compatible single TIFF is memory mapped.
Compressed or non-mappable single movies decode to temporary disk storage.
A directory minimum reads one observation at a time. A directory
percentile uses a temporary disk stack of the selected samples.
These bounds concern estimation. The existing single-file segmentation
reader can still decode the series when requesting observations. Disk
requirements depend on TIFF layout and the selected channels and times.
Use a suitable reference interval. Persistent cell occupancy,
drift and changing illumination can enter the estimate or leave residues.
[Notebook](background_subtraction.ipynb)

## Boundary enhancement

### Unsharp masking

**Available as `unsharp_mask`.** Adds a weighted fraction of the high-frequency
residual, $I+k(I-G_\sigma*I)$, increasing local edge contrast. It can
help reveal boundaries but amplifies noise and can produce bright or
dark halos that affect masks. It does not invert the optical blur.

Parameters follow [Gaussian filtering](#gaussian-filtering), with an
additional finite nonnegative `amount` (default 1). The blur must
reach at least one sampled neighbor. Plane and volume scopes process
each channel separately. The signed, unclipped output in input units
uses the residual buffer. Boolean, 8-bit integers and float16 inputs
produce float32 except in constant mode. All other supported cases use
float64. Plane scope streams for independent 2D inference. Volume scope
uses an in-memory ZYX filter and materializes an output.

```python
preprocessing_args = [
    {"method": "unsharp_mask", "scope": "plane", "sigma": 2,
     "sigma_units": "px", "amount": 0.6},
]
```

[Educational notebook](unsharp_mask.ipynb) · [Unsharp masking method](https://scikit-image.org/docs/stable/auto_examples/filters/plot_unsharp_mask.html)

### Difference of Gaussians

**Available as `difference_of_gaussians`.** Subtracts two differently blurred
images ($G_{\sigma_1}*I-G_{\sigma_2}*I$) to select a band of feature
scales. Useful for bright blobs or cellular structures of expected size.
It can erase broad morphology, change signs and highlight noise at the
chosen scale.

Parameters follow [Gaussian filtering](#gaussian-filtering), with
required `low_sigma` and `high_sigma` in place of `sigma`. Both use
the chosen `sigma_units`. The higher scale must be at least as large
on each axis and strictly larger on at least one active axis.
Plane scope streams for independent 2D segmentation. Volume scope
uses two in-memory Gaussian filter buffers. Both scopes process
channels independently and return signed, unclipped float64 values
in the input intensity units.

```python
preprocessing_args = [
    {"method": "difference_of_gaussians", "scope": "plane", "low_sigma": 1,
     "high_sigma": 9, "sigma_units": "px"},
]
```

[Educational notebook](difference_of_gaussians.ipynb) · [Scikit-image filters](https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.difference_of_gaussians)

[scikit-image filters](https://scikit-image.org/docs/stable/api/skimage.filters.html)

## Optical artifact correction

### Flat-field correction

**Available as `flat_field_correction`.** Subtract a dark reference and divide
by a measured uniform-field gain, scaled to a reference level. It can
restore comparable fluorescence contrast across a microscope field.
The NumPy arrays `flat` and `dark` must be measured and registered
on the native sampling grid in prepared channel order. The
dark-subtracted flat must meet the positive minimum `min_signal`
in detector counts at every pixel. Divide it by its spatial mean
per channel to define relative gain, then apply
$(I-D)/[(F-D)/\langle F-D\rangle]$.

Use CYX calibrations for plane scope and ZCYX for volume scope.
Plane scope streams through independent 2D inference. Volume scope
materializes the output and requires the native Z grid. The signed
float64 correction retains input units. Measured references depend
on the acquisition settings, and low gain can amplify sample noise.

```python
preprocessing_args = [
    {"method": "flat_field_correction", "scope": "plane", "flat": flat_yx[None],
     "dark": dark_yx[None], "min_signal": 20},
]
```

[Educational notebook](flat_field_correction.ipynb) · [Microscopy flat and dark fields](https://pmc.ncbi.nlm.nih.gov/articles/PMC5472168/)

### Multiplicative illumination correction

**Available as `multiplicative_illumination`.** Divide by a supplied
dimensionless gain field after any required dark-offset correction.
The `gain` NumPy array must match the native spatial sampling and the
prepared channel order. Use CYX for a plane calibration reused through
Z and ZCYX for volumetric calibration. `min_gain` sets the required
finite positive lower limit. Gains below that limit are rejected.

The method keeps the current intensity units in a float64 result and
leaves native measurements intact. Plane scope streams. Volume
scope materializes the output and requires the native Z grid.
This operation applies a calibration field. Estimating the field
from specimen images remains prospective, and can absorb biological
gradients into the fit.

```python
preprocessing_args = [
    {"method": "multiplicative_illumination", "scope": "plane",
     "gain": gain_yx[None], "min_gain": 0.2},
]
```

[Educational notebook](multiplicative_illumination.ipynb) · [Microscopy shading model](https://pmc.ncbi.nlm.nih.gov/articles/PMC5472168/)

### Depth-dependent attenuation correction

**Available as `depth_attenuation`.** Divide each depth slice by its
measured transmission fraction. Supply a ZC `transmission` NumPy array
in native Z and prepared channel order and an acceptable
`min_transmission` in (0, 1]. Each fraction must fall between that
minimum and one. The float64 output retains current intensity units.
The operation uses volume scope, materializes a corrected observation
and requires the native Z sampling grid.

The method applies external calibration and preserves genuine changes
in brightness between planes. Fitting the profile from tissue is
prospective. Division can amplify noise and assumes negligible
lateral variation in the transmission at each depth.

```python
preprocessing_args = [
    {"method": "depth_attenuation", "scope": "volume",
     "transmission": transmission_zc, "min_transmission": 0.2},
]
```

[Educational notebook](depth_attenuation.ipynb) · [Depth attenuation in fluorescence microscopy](https://pubmed.ncbi.nlm.nih.gov/15157197/)

### Photobleaching correction

**Available as `photobleaching_correction`.** Apply inverse gain from
a supplied TC `retention` array with one row per dense source observation
and columns in prepared channel order. Each fraction must fall between
the explicit positive `min_retention` and one. The selected row is
shared across that observation's planes. The result is signed float64
in the input intensity units.

Use plane scope for 2D and direct 3D. A plane-only pipeline streams
through independent 2D inference. The correction retains the
calibration table without loading the complete movie into memory.
The method uses the dense source index independently of file numbers
and batch boundaries. Estimating the curve from sample images remains
prospective. Expression, movement and changing cell counts can bias
such fits, and division amplifies late-frame noise.

```python
preprocessing_args = [
    {"method": "photobleaching_correction", "scope": "plane",
     "retention": retention_tc, "min_retention": 0.3},
]
```

[Educational notebook](photobleaching_correction.ipynb) · [Fiji bleach correction methods](https://f1000research.com/articles/9-1494)

### Stripe removal

**Available as `stripe_removal` for additive scan-line offsets.** Estimate
one median per line and subtract its deviation from a local median
baseline. Choose `direction="X"` for horizontal bands or `"Y"` for
vertical bands. The required positive integer `radius` sets the
baseline half-width across the stripes in pixels. The baseline uses
nearest-edge padding. The float64 output retains signed intensity
values in the input units. Plane scope streams and works for
independent 2D and direct 3D inference.

The method assumes each unwanted offset extends along an entire line
and is narrow across it. Real elongated structures that dominate a
line can be removed too. Destriping for multiplicative light-sheet
shadows and oblique artifacts remains prospective.

```python
preprocessing_args = [
    {"method": "stripe_removal", "scope": "plane", "direction": "X", "radius": 7},
]
```

[Educational notebook](stripe_removal.ipynb) · [Scan-line artefacts](https://www.gwyddion.net/documentation/user-guide-en/scan-line-defects.html)

### BaSiC/CIDRE

**Deferred.** BaSiC estimates low-rank and sparse components
of a shading model. CIDRE estimates illumination fields through
intensity distributions and regularization. Both use a collection
of images and can support
consistent segmentation across tiled fields or time series. Sample
diversity, correlated foreground and drift affect field estimates.
Estimation uses multi-image context. Applying an estimated field
is much cheaper than the fit.
[BaSiC](https://doi.org/10.1038/ncomms14836) · [CIDRE](https://www.nature.com/articles/nmeth.3323)

## Image restoration

Classical restoration uses a physical forward model or explicit priors.
Learned restoration substitutes training-based priors for some of these
assumptions. In both cases, benchmark segmentation on held-out biology
and compare to native acquisitions.

### Deconvolution

**Available as `deconvolution`.** Richardson–Lucy uses a supplied
spatially invariant PSF and a chosen number of iterations. The
required `psf` is a centered NumPy array with finite nonnegative
values, positive mass and odd lengths in YX or ZYX order. Sample
it on the native grid, including axial anisotropy in volume
scope. Qlivecell normalizes its sum to one. The positive integer
`num_iter` defaults to 10. Input values must be finite and
nonnegative. The output is float64 in the input intensity units
with no clipping.

The method uses the same PSF for each selected channel. Plane
scope streams for independent 2D inference. Volume scope uses
in-memory ZYX convolution and requires the native sampling grid.
Zero extension can bias boundaries. Noise amplification, PSF
mismatch and extra iterations can create false edges. PSF
estimation remains prospective.

```python
preprocessing_args = [
    {"method": "deconvolution", "scope": "plane", "psf": psf_yx, "num_iter": 8},
]
```

[Educational notebook](deconvolution.ipynb) · [Scikit-image Richardson–Lucy example](https://scikit-image.org/docs/stable/auto_examples/filters/plot_deconvolution.html)

### Learned denoising

**Deferred.** Train a predictor of clean signal on
noisy data or paired observations. It may reveal weak fluorescence.
Shifted acquisition settings and rare biology can yield suppression or
hallucination. Plane and volume models have different context and memory
requirements, and tiling needs overlap.

### Learned deblurring

**Deferred.** Learn to restore sharper images from
optical blur under paired examples or a specified forward model. This
may separate apparent touching objects. A model can invent details or
over-sharpen outside its training domain. 3D context and GPU workspaces
depend on the model.

### Learned upsampling

**Deferred.** Infer a higher-sampling image using a
learned prior. Potential boundary detail depends on an independently
tested measurement. Inferred pixels do not establish optical resolution.
It increases memory with output grid size, and geometry must be mapped
back for comparison with native labels.

[Content-aware restoration for fluorescence microscopy](https://www.nature.com/articles/s41592-018-0216-7)

## Spatial transformations

### Isotropization

**Implemented as `isotropization`.** Request a scalar
`target_spacing_um` on all spatial axes in the chosen scope. Native
spacing must be known on those axes. Use volume scope for direct 3D
segmentation or plane scope for equality in YX only.

```python
preprocessing_args = [
    dict(method="gaussian", scope="volume", sigma=0.5),
    dict(method="isotropization", scope="volume", target_spacing_um=0.7),
]
```

With native ZYX spacing (2.4, 0.7, 1.1) µm, requesting 0.7 µm
primarily upsamples Z and X. Requesting 1.1 µm upsamples Z, downsamples
Y and leaves X at its original sampling. Choose the largest native
spacing to shrink the higher-sampled axes, the smallest to enlarge
the lower-sampled axes, or an explicit value between or outside them.
The achieved spacings are close to the request and can differ slightly
after integer dimension rounding. Interpolation does not improve the
optical acquisition resolution. It can substantially increase model
input size. The native voxel calibration stays available for measurements.
[Notebook](isotropization.ipynb)

### Spatial resampling

**Implemented as `spatial_resampling`.** Specify exactly one of
`scale` and `target_spacing_um`. Each accepts a positive scalar or
a sequence in YX or ZYX order for the selected scope. Scale is working
samples per native sample, so 2 increases sampling and 0.5 decreases
it. A physical target requires native calibration of the transformed
axes. Both modes use the same implementation as isotropization.

```python
preprocessing_args = [
    dict(method="spatial_resampling", scope="plane", scale=(1.5, 1.25)),
]
```

Select at most one spatial operation and put it last in
`preprocessing_args`. Native backgrounds, spatial weights, correction
arrays and other intensity steps run before it. Plane scope transforms
YX, including independent 2D inference on a time series or on planes of
a 3D stack. Plane scope also supports direct 3D inference with unchanged
Z sampling. Volume scope transforms ZYX and requires direct 3D
segmentation with at least two native and working Z planes. Neither
mode resamples T or C.

For each axis with `N` native samples, the working size `M` is the
nearest integer to `N * scale`, with half ties rounded up and at least
one sample. Physical requests use native spacing divided by the target
as the scale. The outer voxel faces keep their locations. The working
spacing is native spacing multiplied by `N/M`. With the first native
center at zero and `step = N/M`, working center `i` maps to native index
`(i + 0.5) * step - 0.5`. The physical origin of the working centers
is half the difference between the working and native spacings.

Intensity interpolation is bilinear or trilinear using SciPy, with
nearest edge extension. The prefilter on shrinking axes is a reflected
Gaussian of sigma `(step - 1)/2` in native samples. Intensities retain
their units, while interpolation can change their range and distribution.
Changed grids use float32 for Boolean, integers through 16 bits and
float16/32. Wider samples use float64. Inputs must be finite and integer
inputs must lie within ±2**53 for exact conversion. Positive factors
that round back to the same shape leave the original model input and
size handling in place.

After inference, each native center selects its nearest working label.
Ties choose the larger working index. Labels stay integer, and returned
arrays use the native dimensions. An observation with completely
unrepresented instances emits one warning with their count and the
dense observation index. Those instances are discarded. If every
instance disappears, an empty native result is valid. Aliasing can
change area, volume, connectivity or contact. Disconnected surviving
samples of the same label remain a single instance. No morphology
repair is applied by the resampler.

With an actual grid change, qlivecell defers Cellpose's positive
`min_size` cutoff to the native result. It counts pixels per mask in
independent 2D and voxels over the complete instance in direct 3D.
Instances exactly at the minimum survive. Ordinary size filtering is
separate from disappearance and has no disappearance warning. The
existing native intensity check for 2D and the 3D concatenation
`min_cell_planes` policy still apply. StarDist has no corresponding
`min_size` parameter here. Model-specific detection and postprocessing
limits still act during inference. Cellpose diameter and its optional
axial factor describe the model grid when supplied. For unequal YX
spacing an axial factor is only a scalar approximation. Set these
parameters with the working grid in mind.

The native reference is retained for tracking, visualization and
quantitative intensity measurements. Upsampling multiplies the model
input size by the product of the working-to-native axis ratios.
Independent 2D streams planes where the preceding intensity steps
allow. Direct 3D needs the selected observation and its working volume.
Shrinking can allocate a temporary filtered channel. Inverse mapping
keeps one native label raster and uses label-identification scratch on
the working and native grids. The existing single-file TIFF reader may
still decode its entire series when requesting an observation. Spatial
processing itself does not materialize a transformed movie.
[Notebook](spatial_resampling.ipynb) · [SciPy affine transform](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.affine_transform.html)

## Channel transformations

### Channel combinations

**Available as `channel_combination`.** Supply `weights`, a finite
numeric vector with one coefficient per prepared input channel in order.
The signed float64 weighted sum becomes one segmentation channel.
Use weights of one for a sum, fractional weights for an average,
or a negative coefficient for a difference. All relevant channels
must be registered and available at the same observation. This
changes only the temporary model image. Native analysis and
display channels are independent.

Use plane scope for 2D and direct 3D. A plane-only pipeline streams
through independent 2D inference. A weighted combination can
obscure channel specificity and uses no automatic rescaling.
Ratios and other nonlinear combinations remain prospective.

```python
preprocessing_args = [
    {"method": "channel_combination", "scope": "plane", "weights": [0.7, 0.3]},
]
```

[Educational notebook](channel_combination.ipynb) · [Linear fluorescence signal model](https://pmc.ncbi.nlm.nih.gov/articles/PMC6706041/)

### Spectral unmixing

**Available as `spectral_unmixing` for square linear mixtures.** Estimate fluorophore contributions
from measured spectra and a mixing model, for example $y=Ax+\eta$.
It can reduce cross-talk in multiplexed fluorescence. Ill-conditioned
spectra, missing components and poor calibration can amplify noise.
Supply a finite nonnegative square `mixing_matrix` with at least two
channels. Rows follow prepared detector channel order and columns
give the output fluorophore order. A required `max_condition` of at
least one bounds the two-norm condition number. Singular matrices
and matrices outside that bound are rejected. The inverse is computed
once and applied pixel by pixel. The signed float64 output uses the
calibration's fluorophore units. Spectra estimation, nonsquare
mixtures and positivity constraints remain prospective.

Use plane scope for 2D and direct 3D. A plane-only pipeline streams.
Select a target component with an explicit subsequent channel
combination when the model expects one input.

```python
preprocessing_args = [
    {"method": "spectral_unmixing", "scope": "plane",
     "mixing_matrix": [[1, 0.2], [0.1, 1]], "max_condition": 10},
    {"method": "channel_combination", "scope": "plane", "weights": [1, 0]},
]
```

[Educational notebook](spectral_unmixing.ipynb) · [Fluorescence linear mixing model](https://pmc.ncbi.nlm.nih.gov/articles/PMC6706041/)

## Notebook index

From the repository root, activate an existing qlivecell environment.
For notebooks that use the challenging 2D series, generate the synthetic
input with the corresponding segmentation extras available.

```bash
python examples/artifitial_data/generate_challenging_2D_agent_based_data.py
```

This creates `examples/artifitial_data/data/AGM_2Dexample_challenging`
with aligned `ground_truth` and `overlap` images. Reuse an existing
dataset at that path. The generator requires a fresh destination.
Open a notebook from the repository root or `examples/preprocessing`,
select the same qlivecell Python kernel and run the cells in order.
A fresh kernel avoids carrying settings or model state between demonstrations.

Each notebook defines its scene, units and editable segmentation settings.
The three fixed-intensity notebooks build their own synthetic plane and use
model-free Sobel2D with the same gradient thresholds across conditions.
The learned-model 2D comparisons use StarDist2D (`2D_versatile_fluo`) and
Cellpose-SAM (`cpsam_v2`) through qlivecell. The isotropization notebook
builds its own volume and uses direct 3D Cellpose only. Use a kernel
with the corresponding extras. StarDist loads the local model folder
under `~/.keras/models/StarDist2D` by default. Adjust `star_models`
if the checkpoint is cached elsewhere. Cellpose 4 reads the
`cpsam_v2` checkpoint from its usual local cache at
`~/.cellpose/models/cpsam_v2` unless its model directory is configured
elsewhere. Verify the checkpoint name and inference device in the
notebook output.

The primary learned-model comparison uses a P3–P99.8 input map for StarDist and
Cellpose's adaptive P1–P99 normalization. Each model uses its own
clean prediction for recovery. Simulated labels, where available,
let the two models be compared on the same truth. Differences
in degradation and input scenes prevent ranking the operations
directly from these examples. The index notes describe the Cellpose
comparison. See each notebook for the model-specific results.

| Notebook | Imaging condition and segmentation observation |
|---|---|
| [Spatial resampling](spatial_resampling.ipynb) | Native, upsampled and downsampled 2D inference. Compare the returned masks on the same simulated truth and inspect instance-loss and size controls. |
| [Isotropization](isotropization.ipynb) | Anisotropic volume and two explicit target spacings. Compare direct 3D inference and native-grid instance geometry. |
| [StarDist percentile normalization](stardist_normalizer.ipynb) | Gain change with bright tail defects. The selected percentiles recovered clean-reference instances and improved detection against simulated labels. |
| [Min-max normalization](minmax_normalizer.ipynb) | Positive affine scaling and extreme values on a challenging synthetic plane. Compare adaptive normalization with fixed reference anchors and use the aligned geometric labels. |
| [Z-score normalization](zscore_normalizer.ipynb) | Affine gain and offset with a separate clipping control. The experiment compares standardized values and tests redundancy with Cellpose's own channel normalization. |
| [Robust Z-score normalization](robust_zscore_normalizer.ipynb) | Sparse hot pixels. Median and MAD set a robust intensity scale. Cellpose results changed little with model normalization enabled. |
| [Local percentile normalization](local_percentile_normalizer.ipynb) | Spatial gain and offset with read noise. Counts held steady. Clean-reference overlap improved while simulated-mask overlap declined. |
| [Histogram matching](histogram_matching.ipynb) | Nonlinear encoding and quantization. Matching to the known clean distribution improved mask overlap with both references. |
| [CLAHE](clahe.ipynb) | Uneven sensitivity and read noise. Cell counts held steady. Clean-reference mask overlap increased while overlap with simulated labels decreased. |
| [Gamma correction](gamma_correction.ipynb) | Reversible nonlinear display encoding. The known inverse recovered the original Cellpose segmentation. |
| [Sigmoid correction](sigmoid_correction.ipynb) | Compressed fluorescence with bright debris. Conditional overlap with simulated masks improved while detection and clean-reference agreement declined. |
| [Intensity inversion](intensity_inversion.ipynb) | Reversed detector polarity. Explicit inversion recovered the native counts and the original segmentation. |
| [Dtype-range conversion](dtype_range_to_float32.ipynb) | Compare scaled detector intensities with a plain float cast using fixed Sobel thresholds. |
| [Fixed intensity gain](intensity_gain.ipynb) | Apply known gain to an attenuated image with added read noise and compare Sobel detections. |
| [Fixed-range intensity clipping](intensity_clip.ipynb) | Clamp outliers and test the complete four-step intensity preparation before Sobel2D. |
| [Gaussian filtering](gaussian.ipynb) | Additive readout noise. Image error fell, while the illustrated setting recovered fewer cells relative to the original prediction and to ground truth. Conditional clean-reference mask IoU increased. |
| [Median filtering](median.ipynb) | Salt-and-pepper defects. Median removed much of the defect signal and recovered more cells relative to both references. |
| [Total variation](total_variation.ipynb) | Read noise with a known geometric reference. The comparison separates denoising, detection and matched-mask geometry. |
| [Calibrated background subtraction](background_subtraction.ipynb) | Static, temporal and paired references with a known additive signal. Persistent foreground absorption is shown separately. |
| [Anscombe transformation](anscombe_transform.ipynb) | Low-exposure Poisson counts. The variance stabilized near one at moderate rates. Clean-reference geometry improved while simulated-mask IoU decreased. |
| [Rolling ball](rolling_ball.ipynb) | Diffuse additive background and saturation. The illustrated correction recovered few additional cells and left substantial detection errors. |
| [Gaussian background](gaussian_background.ipynb) | Broad additive gradient. Cell count remained stable. Mask agreement with the clean prediction increased while mean overlap with matched simulated labels decreased. |
| [White top-hat](white_tophat.ipynb) | Broad fluorescent cloud. A larger footprint retained more structures than smaller footprints, but recovery and mask agreement still decreased in the illustrated comparison. |
| [Black top-hat](black_tophat.ipynb) | Dark cells against a broad bright background. The selected footprint reduced clean-reference mask IoU considerably. |
| [Unsharp masking](unsharp_mask.ipynb) | Blur with read noise. Mask overlap improved against both references, while the mean intensity error increased. |
| [Difference of Gaussians](difference_of_gaussians.ipynb) | Broad fluorescence with read noise. Clean-reference geometry improved while overlap with simulated labels declined. |
| [Flat-field correction](flat_field_correction.ipynb) | Simulated aligned uniform and dark exposures. Mean count error fell sharply and clean-reference geometry improved slightly. |
| [Multiplicative illumination correction](multiplicative_illumination.ipynb) | Vignetting with a known gain field. The calibrated calculation recovered native counts and clean-prediction geometry. |
| [Depth-dependent attenuation correction](depth_attenuation.ipynb) | Calibrated losses in a repeated-plane intensity control. Correction recovered intrinsic depth brightness, with little change in independent 2D segmentation. |
| [Photobleaching correction](photobleaching_correction.ipynb) | Simulated exponential fading over six source observations. The control recovered the original count trend with little change to segmentation of the final frame. |
| [Stripe removal](stripe_removal.ipynb) | Additive horizontal scan offsets. The operation recovered an extra matched cell, while a separate control showed that it can also erase a true full-width feature. |
| [Deconvolution](deconvolution.ipynb) | Known PSF blur and Poisson noise. The selected iterations improved count fidelity and mask overlap against both references. |
| [Channel combinations](channel_combination.ipynb) | Two calibrated complementary channels. Their sum improved native count recovery and clean-reference geometry. |
| [Spectral unmixing](spectral_unmixing.ipynb) | Two detectors with calibrated cross-talk. The selected estimated fluorophore recovered missed cells and reduced additional detections. |

## Comparing segmentations

Instance IoU is intersection area divided by union area. The notebook
matcher maximizes the number of one-to-one pairs with IoU ≥ 0.50, then
the total overlap of those pairs. Labels are not used as identities.

With simulated truth, ambiguous pixels are omitted consistently from both
images. A matched pair is a true positive. Unmatched predictions and
unmatched truth instances count as false positives and false negatives.
Precision is $TP/(TP+FP)$, recall is $TP/(TP+FN)$, and
$F_1=2TP/(2TP+FP+FN)$. Matched-object IoU measures mask overlap among
successful matches. Counts and overlap describe different errors.

Recovery uses each model's own clean prediction and the full native raster. Match degraded and corrected predictions separately to
that reference. Report matched cells divided by original cells, mean IoU
and population standard deviation among matches, and the sum of match
IoUs divided by the original cell count. The latter gives each missed
cell zero overlap. Report additional detections separately because they
do not enter this denominator. An empty reference makes recovery
percentages undefined, and an empty set of matches makes conditional
IoU undefined. Clean-reference agreement can increase even when
ground-truth accuracy falls, or vice versa.
