# Segmentation and workflow settings

## Select a source and method

A single-source `cellSegTrack` run takes a `segmentation_args` dictionary.
The `method` value is case-sensitive. `model` is an initialized backend
object or callable for learned and custom methods, except PanSeg's model-zoo
name. Classical methods have no initialized model. `input_channels` selects
zero-based source channels in order. With single-channel images, qlivecell
can resolve channel 0. Set source selection and `analysis_channel`
explicitly for new multichannel experiments.

| Family | Integrated method names |
| --- | --- |
| Cellpose | `cellpose2D`, `cellpose3D` |
| StarDist | `stardist2D`, `stardist3D` |
| micro-SAM | `microsam2D`, `microsam3D` |
| Other learned methods | `instanseg2D`, `omnipose2D`, `cellseg3D`, `panseg3D`, `cytonucs2D`, `cytonucs3D` |
| Classical | `watershed2D`, `watershed3D`, `sobel2D` |
| Custom | `custom2D`, `custom3D` |

`analysis_channel` selects the native signal used for intensity-dependent
measurements and corrections. `plot_args["channels"]` controls display.
`segmentation_args["compute_center_method"]` defaults to
`"weighted_centroid"` and also accepts `"centroid"`. It controls reported
cell centers, separately from the centers used to associate sections across Z.

For StarDist, use an initialized StarDist2D or StarDist3D model and select
channels suitable for the checkpoint. Backend settings such as `prob_thresh`,
`nms_thresh` and `n_tiles` follow the loaded predictor. Configure
`stardist_normalizer` explicitly when appropriate.
[StarDist 2D tutorial](../examples/segmentation/stardist2D.ipynb) · [Native tiling](../examples/tiling/native/README.md)

## Cellpose segmentation

qlivecell uses `cellpose2D` and `cellpose3D` with a user-initialized
`models.CellposeModel`. The same methods accept Cellpose-SAM and
Cellpose-DINO checkpoints. Cellpose provides the network, model
normalization, tiling and flow-based mask prediction. qlivecell selects
source channels, runs its configured preprocessing, reconstructs native
masks and runs tracking and persistence.

| Cellpose generation | Validated checkpoints | Encoder and inference tiles |
| --- | --- | --- |
| 3.1.1.2 | `cyto3` | Legacy Cellpose, validated for 2D on CPU and CUDA. |
| 4.2.1.1 | `cpsam`, `cpsam_v2` | SAM ViT-L. Tile side length is fixed at 256 pixels. |
| 4.2.1.1 | `cpdino`, `cpdino-vitb` | DINOv3 ViT-L and ViT-B, respectively. Default `bsize` is 384 pixels. Both also ran with `bsize=256`. |

Use a separate environment for each generation.

[Profiles, checkpoint setup and separate backend environments](../examples/segmentation/README.md#tested-configurations).

```python
import torch
from cellpose import models

model = models.CellposeModel(pretrained_model="cpdino-vitb", gpu=torch.cuda.is_available())
segmentation_args = {
    "method": "cellpose2D",
    "model": model,
    "input_channels": [0],
    "batch_size": 1,
    "normalize": True,
}
```

Use `gpu=False` to select CPU and inspect `model.device` to confirm where
inference runs. In the separate Cellpose 3 environment, initialize the
legacy model with `models.CellposeModel(gpu=False, model_type="cyto3")`.
A validated mixed-device profile used Cellpose on CUDA and StarDist on
CPU. In that configuration, hide GPU devices from TensorFlow before it
initializes them and leave CUDA visible to PyTorch.

`input_channels` selects original channels in order. With the validated
Cellpose 4 checkpoints, supply one to three prepared channels. For the
validated Cellpose 3 `cyto3` model, supply the primary channel first and
optionally a nuclear channel second. qlivecell selects the channels and
supplies the required legacy channel argument internally. Keep
`analysis_channel` separate when the measurement signal is different.
qlivecell sets `channel_axis` and `z_axis` from its prepared layout.

Cellpose inference settings go in `segmentation_args`. `normalize`
controls model normalization independently of qlivecell preprocessing.
`cellprob_threshold` sets the model foreground-score threshold and
`flow_threshold` controls rejection by flow error in 2D. `min_size`
sets the minimum mask sample count. When qlivecell changes the inference
grid it applies the positive minimum size after native reconstruction.
`batch_size` is the number of Cellpose tiles processed together.
`tile_overlap` controls the internal tile overlap and `bsize` controls
its tile side length subject to the checkpoint limits above. These
options do not set qlivecell batches, the native TIFF geometry or the
spatial preprocessing scale. [Cellpose inference API](https://cellpose.readthedocs.io/en/latest/api.html)

- **One plane.** `cellpose2D` sends one prepared `CYX` plane to Cellpose.
- **A stack segmented plane by plane.** `cellpose2D` applies the same
  operation to each Z section. Use qlivecell’s `concatenation3D_args`
  to associate sections across Z. This is separate from Cellpose's
  own upstream stitching option.
- **Direct 3D.** `cellpose3D` passes a prepared `ZCYX` volume and sets
  `do_3D=True`. Cellpose estimates flows in three orientations and
  integrates them in 3D. Its `anisotropy` is a backend setting for the
  working grid. For square lateral spacing, use the working Z spacing
  divided by the working lateral spacing when supplying it. After
  isotropization that ratio is 1 on an isotropic achieved grid. The four
  Cellpose 4 checkpoints were validated on CUDA using a small Z stack.

Use qlivecell’s `spatial_resampling` or `isotropization` as the final
preprocessing operation when a different working grid is needed.
Plane scope changes YX for either method. Volume scope also changes Z
and requires direct 3D segmentation. qlivecell restores the instance
labels to the native grid before extracting sparse masks. The native
reference image remains the source for intensity-dependent measurements.

## InstanSeg 2D segmentation

Pass a preloaded `InstanSeg` predictor as `model`, select source channels
with `input_channels` and choose one `target` per execution.

```python
from instanseg import InstanSeg

model = InstanSeg("single_channel_nuclei", device="cpu")
segmentation_args = {
    "method": "instanseg2D",
    "model": model,
    "input_channels": [0],
    "target": "nuclei",
}
```

Use `target="cells"` with an appropriate whole-cell checkpoint. InstanSeg
0.1.2 can return nuclei when asked for `"cells"` from a nuclei-only
checkpoint. Choose the model, channels and target for the biological
structure you want to segment. Upstream models can also produce both
compartments together. qlivecell currently stores one compartment per run.

`normalise` defaults to `True` and controls InstanSeg's internal intensity
normalization. It is independent of qlivecell preprocessing. Optional
InstanSeg settings are `mask_threshold` (mask pixel score),
`seed_threshold` (seed peak score), `fg_threshold` (foreground score for
checkpoints that supply it), `peak_distance` (local peak neighborhood in
model pixels), `overlap_threshold` (candidate IoU), `window_size` (local
mask window half-width in model pixels) and `cleanup_fragments`
(seed-connected mask cleanup). Omitted settings use checkpoint defaults.

Lateral pixel sizes come from the calibrated image or the experiment's
`calibration` argument. After configured spatial preprocessing, qlivecell
uses the achieved Y and X spacings. If their difference is at most 1% of
the larger spacing, it passes their mean in micrometres to InstanSeg.
This is a qlivecell engineering approximation for the scalar pixel size
accepted by InstanSeg. Missing lateral spacing or a larger mismatch
raises an error. Specify measured spacing or explicitly resample to an
approximately square grid as appropriate. qlivecell restores labels to
the native grid and reopens saved results without the predictor.

The [InstanSeg 2D notebook](../examples/segmentation/instanseg2D.ipynb)
shows separate nuclei and whole-cell runs, including multichannel input
and calibrated resampling.

## micro-SAM 2D segmentation

Initialize a micro-SAM v2 predictor and segmenter, then pass the pair to
`microsam2D`. Choose the automatic mode when building the pair.

```python
from micro_sam.v2.automatic_segmentation import get_predictor_and_segmenter

model = get_predictor_and_segmenter(
    model_type="hvit_t_cells", device="cpu", segmentation_mode="ais",
)
segmentation_args = {
    "method": "microsam2D",
    "model": model,
    "input_channels": [0],
}
```

Use `segmentation_mode="amg"` for grid prompts or `"apg"` for automatic
prompts from learned predictions. The factory accepts the device,
checkpoint and AMG initialization settings such as `points_per_side`
and `points_per_batch`. Install micro-SAM in its own validated
[dependency profile](../examples/segmentation/README.md#micro-sam-dependency-profile).

qlivecell passes one prepared fluorescence channel per Z plane. Select
one original channel or explicitly combine selected channels in
preprocessing. Micro-SAM applies its own intensity normalization and
uses its automatic tiling on large working planes. qlivecell restores
integer labels to the native grid after spatial preprocessing and
extracts the instance masks. This method uses the existing plane-wise
3D concatenation when enabled. Saved results can reopen without the
model.

| Engine | Optional generation settings |
| --- | --- |
| AIS | `foreground_threshold`, `density_threshold`, `min_size` |
| AMG | `min_object_size`, `max_object_size`, `with_background` |
| APG | `foreground_threshold`, `candidate_threshold`, `score_threshold`, `max_overlap`, `min_size` |

Omit settings to use the loaded model's defaults. Area thresholds count
working-grid pixels. In AMG, `with_background=True` removes the largest
raster ID as presumed background. This can remove a genuine foreground
object. Use `False` to disable the heuristic. AMG lets smaller candidates
paint over overlapping pixels from larger ones. APG gives higher-scoring
candidates first claim and rejects excess overlap. qlivecell consumes the
exclusive raster produced by the selected engine.

The [micro-SAM example](../examples/segmentation/microsam2D.ipynb) compares
AIS, AMG and APG on the same simulated fluorescence movie and reopens
all three sets of tracked masks.

## micro-SAM 3D segmentation

Select sparse AIS or volumetric APG when initializing the upstream pair.
Both use `microsam3D`. The adapter requires one prepared fluorescence channel
and at least two samples on each Z, Y and X axis. qlivecell passes a ZYX
volume to the selected engine, returns its integer instance labels to the
native grid and retains identities across Z. Saved masks reopen without the
model.

```python
from micro_sam.v2.automatic_segmentation import get_predictor_and_segmenter

model = get_predictor_and_segmenter(
    "hvit_t_cells",
    device="cuda",
    segmentation_mode="apg",
    ndim=3,
)
segmentation_args = {
    "method": "microsam3D",
    "model": model,
    "input_channels": [0],
}
```

Use the separate [micro-SAM 2.0.2 dependency profile](../examples/segmentation/README.md#micro-sam-dependency-profile).
The engine is selected by the initialized pair. With `segmentation_mode="ais"`,
`foreground_threshold` governs the learned foreground gate, `density_threshold`
controls seed selection, and `min_size` counts working-grid voxels at the
upstream AIS size-filter step. With `segmentation_mode="apg"`, upstream proposes
anchors from the convergence density, scores their SAM2 masks and propagates
accepted candidates in both Z directions. Propagated masks can extend beyond
the decoder's thresholded foreground. Anchor refinement can change mask shape
without resolving an identity split. A relative size cap can reject genuine
objects. See the [complete parameters and refinement syntax](../examples/segmentation/README.md#volumetric-apg-parameters).

With `sigma_units="px"` (the default), `sigma` is in working-grid voxels.
With `sigma_units="um"`, it is in micrometres and requires complete,
positive ZYX calibration. After spatial preprocessing, qlivecell uses the
achieved spacing, including dimension rounding. This calibration affects
convergence-density smoothing. SAM2 propagation and APG early stopping operate
in slice-index space. The `gaussian` preprocessing operation instead smooths
the intensity image before inference. Use explicit volume isotropization to
change the sampling grid.

`tile_shape` and `halo` optionally set the working-grid ZYX core dimensions
and context per side. In tiled APG, upstream independently predicts and propagates
within haloed tiles, then reconciles tile labels. Tiling can change segmentation
geometry and identity. Use the upstream tiling controls for this backend.
Omission keeps upstream generation defaults. Explicit `early_stop_patience=None`
and `refinement=None` disable their respective steps for APG.

Engine validation checks the pinned upstream APG classes and their internal
video-predictor attributes. Researchers select the checkpoint and inference
settings. CPU and CUDA can return substantially different segmentation. An
archived lateral-resampling comparison found an extra upstream CPU mask
covering about 86% of the native volume, with the cause still unidentified.

The [volumetric AIS notebook](../examples/segmentation/microsam3D.ipynb) compares
volumetric and plane-wise AIS and demonstrates tracking and reopening. The
[volumetric APG notebook](../examples/segmentation/microsam3D_APG.ipynb) demonstrates
refinement, resampling, tiling and exact native-mask reopening.

## CellSeg3D volumetric segmentation

`cellseg3D` uses a user-initialized PyTorch foreground model with parameters on
the intended inference device. It requires one prepared fluorescence channel.
The [CellSeg3D notebook](../examples/segmentation/cellseg3D.ipynb) loads the public
SegResNet weights and illustrates scoring, watershed, tracking and model-free
reopening. The checkpoint was trained on cleared-brain fluorescence images.

```python
segmentation_args = {
    "method": "cellseg3D",
    "model": model,
    "input_channels": [0],
    "roi_size": (64, 64, 64),
    "overlap": 0.25,
}
```

With `normalise=True` (the default), each window is clipped to its first and
99th percentiles. CellSeg3D remaps each window's output scores to [0, 1] even
when `normalise=False`. This rescaling does not calibrate probabilities and
can amplify weak background variation. Constant model scores yield nonfinite
values during remapping, which cause inference to raise a `ValueError`.
Empty or homogeneous images can still yield upstream detections.

`roi_size` gives working-grid ZYX voxel lengths compatible with the loaded
network. `overlap` is the requested fractional window overlap. Gaussian
blending uses `sigma_scale=0.01` by default, relative to the window size. The
scores are merged on CPU before one CellSeg3D watershed. `thres_objects=0.3`
and `thres_seeding=0.9` are thresholds on those scores. `thres_small=10` and
`rem_seed_thres=3` are upstream object and seed size cutoffs in working-grid
voxels. qlivecell retains the existing native-grid reconstruction. Physical
image resampling remains explicit through spatial preprocessing.

See the [CellSeg3D dependency notes](../examples/segmentation/README.md#cellseg3d-dependency-profile)
for the tested reconstruction behavior and runtime profile limitations.

### WNet3D semantic output selection

Use `output_channel` with `cellseg3D` to select one zero-based semantic output
from WNet3D. Omission or `None` requires one output field and keeps the
existing SegResNet workflow. Multi-output models require an explicit
nonnegative integer, checked against the actual number of output channels.
`input_channels` selects microscopy channels independently. Interpret the
semantic channels for the checkpoint and specimen being studied.

```python
import torch
from napari_cellseg3d.code_models.models.model_WNet import WNet_

weights = "wnet_latest.pth"
model = WNet_(out_channels=WNet_.num_classes_from_weights(weights))
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
model.eval()

segmentation_args = {
    "method": "cellseg3D",
    "model": model,
    "input_channels": [0],
    "output_channel": 1,
    "normalise": False,
}
```

WNet3D computes all output channels. CellSeg3D jointly remaps their scores
within each window before selecting a channel. Thus the selected scores
depend on the other outputs' numerical extremes. MONAI accumulates only
the selected continuous field, then the existing upstream watershed runs
once. WNet3D also remaps its own input intensities when `normalise=False`.
A constant input tile can make that upstream transform nonfinite.

The [WNet3D notebook](../examples/segmentation/cellseg3D_WNet.ipynb) compares both
outputs, with the original watershed thresholds and exact native-mask
reopening. With output 1, all voxels were eligible for flooding and one region covered most of the crop. The example has no independent
reference labels. See the [semantic output reference](../examples/segmentation/README.md#wnet3d-semantic-output-selection)
for the tested runtime, weights and parameter interactions.

## Omnipose 2D segmentation

Pass an initialized Omnipose model to `omnipose2D`. The external Omnipose
package provides the learned predictions and instance reconstruction.
qlivecell selects and prepares each `CYX` plane, restores the `YX` labels
to the native grid, and uses the sparse masks for tracking and persistence.

```python
import torch
from cellpose_omni.models import CellposeModel

model = CellposeModel(
    model_type="bact_phase_omni", gpu=torch.cuda.is_available(), omni=True, net_avg=False,
)
segmentation_args = {
    "method": "omnipose2D",
    "model": model,
    "input_channels": [0],
    "flow_threshold": 0.4,
    "mask_threshold": 0.0,
}
```

Select zero-based source channels in the order expected by the model.
The prepared channel count must be one or match the model's full input
count. Omnipose can zero-pad a single selected channel. Choose this only
when appropriate for the checkpoint and specimen. qlivecell rejects other
mismatches because upstream can truncate or incorrectly pad channels.
For a new multichannel experiment, set `analysis_channel` independently
of segmentation channel selection. Explicit multichannel calls can log a misleading upstream layout warning.
The prepared plane must have at least two pixels along both Y and X.

The qlivecell default is `omni=True`. The inherited legacy path changes
both normalization and instance reconstruction, ignores several
Omni-specific options, and can raise an upstream exception with extremely
sparse foreground. In Omni mode, choose either boundary or affinity
reconstruction when overriding standard dynamics. Plain tiled inference
can apply extra intensity scaling even with `normalize=False`.

Network averaging is disabled because Omnipose 1.1.4 can use previously
resident weights when starting an ensemble. If the model contains a list
of checkpoint paths, upstream loads and evaluates only the first entry
for each plane. qlivecell rejects multiple paths stored in a tuple
because that path can evaluate whichever weights are already resident.
qlivecell keeps `resample=True` because upstream can otherwise return
an empty raster on the wrong grid. Internal model tiling acts on
prediction fields within the prepared plane. Omnipose uses its own native tiling.

See the [Omnipose profile and parameter table](../examples/segmentation/README.md#omnipose-dependency-profile)
and the [executed segmentation and tracking notebook](../examples/segmentation/omnipose2D.ipynb).

## PanSeg 3D compartment segmentation

`panseg3D` uses a PanSeg zoo checkpoint to predict a membrane-boundary field,
then partitions the volume with distance-transform watershed and multicut.
Use a separate [PanSeg CPU inference profile](../examples/segmentation/README.md#panseg-3d-dependency-profile)
and select a model that produces one boundary score per voxel.

```python
segmentation_args = {
    "method": "panseg3D",
    "model": "generic_confocal_3D_unet",
    "input_channels": [0],
    "device": "cpu",
}
```

Pass this dictionary to `cellSegTrack`. PanSeg caches its zoo weight files
and initializes and loads the model on each inference call. The prepared
volume has ZCYX axes with one channel and at least two samples on every
spatial axis. `patch=None` delegates sizing to PanSeg. For explicit tiling,
set the ZYX `patch` and `patch_halo` in working-grid voxels. qlivecell uses
its explicit preprocessing configuration for spatial resampling. With
`distance_units="um"`, it uses the achieved working-grid spacing for the
distance transform and returns the masks to the original image grid.

A complete PanSeg partition assigns the entire volume to compartments.
An all-zero watershed is a valid empty result. A watershed containing both
background and positive labels is rejected before multicut. The upstream
size cutoffs control cleanup and reflooding. If all regions are removed,
reseeding can produce new regions that still fall below the cutoff.

Reopen existing results with the source and results paths and call `load()`
without providing the model. The [PanSeg notebook](../examples/segmentation/panseg3D.ipynb)
shows automatic and explicit patch geometry, segmentation, tracking, and
exact reopening on a synthetic membrane time lapse. See the
[full parameter reference](../examples/segmentation/README.md#panseg-3d-parameter-reference)
for defaults, calibration and limitations. Choose the checkpoint and
settings for the signal and specimen being studied.

## CytoNucs segmentation

`cytonucs2D` segments prepared planes and optionally concatenates across Z.
`cytonucs3D` preserves the instance identities of direct volumetric
prediction. Initialize a local checkpoint with `load_cytonucs_model`, select
acquisition channels with `input_channels` and use `channel_packing` when the
model expects specific channel positions or an unused zero-filled channel.
Choose `target` from the biological levels defined by the checkpoint. The
upstream `cytoplasm` target is the whole-cell mask, including nuclear regions.
The conventional backend persists the selected layer and supports model-free
reopening. Upstream parent-child links remain outside this persistence format.
See the [CytoNucs guide](../examples/segmentation/CYTONUCS.md) for the optional
runtime, checkpoint provenance and complete channel mapping example.

## Custom 2D segmentation

Set `method="custom2D"` in `segmentation_args` and pass a function or
callable object as `model`. Select source channels with `input_channels`.
Extra settings in the same dictionary, such as `threshold`, are passed to
the callable as keyword arguments.

The callable receives one prepared `CYX` plane, even for one channel.
Return a `YX` integer instance raster on that plane's grid, with zero
for background and positive IDs for objects. qlivecell restores labels
to the native grid after spatial preprocessing and extracts the instance
masks.

Use `load()` without the callable to reopen saved masks.
The [custom2D notebook](../examples/segmentation/custom2D.ipynb) shows the
complete workflow with thresholding and connected-component labeling.

## Custom 3D segmentation

Set `method="custom3D"` in `segmentation_args` and pass a function or
callable object as `model`. qlivecell selects source channels in the
order given by `input_channels`, applies the configured preprocessing,
and forwards extra settings such as `threshold` as keyword arguments.
The callable receives one prepared `ZCYX` volume per time point, with
the channel axis present even for one channel.

Return a matching `ZYX` integer instance raster with zero for background
and a positive ID for each object. Voxels with the same ID form one
instance across Z. qlivecell restores labels to the native grid after
spatial preprocessing and extracts the instance masks. Use `load()`
without the callable to reopen saved masks.

The [custom3D notebook](../examples/segmentation/custom3D.ipynb) uses
volume-wise normalization, thresholding, and connected-component labeling.

## Watershed 2D segmentation

Set `method="watershed2D"` in `segmentation_args` and leave out
`model`. Choose one source channel with `input_channels`, or use
preprocessing that produces one channel. For example, on a prepared
image with intensities from 0 to 120 counts:

```python
segmentation_args = {
    "method": "watershed2D",
    "input_channels": [0],
    "threshold": 60,
    "min_distance": 8,
}
```

Pixels strictly above `threshold` form the foreground. Set this required
cutoff in the prepared image's intensity units. The watershed uses local
maxima of the distance to background as markers. `min_distance` defaults
to 3 working-grid pixel steps and controls peak separation. An isolated
foreground component gets a marker even if peak suppression removes its
candidates.

Weak fluorescence can fall below the cutoff. Irregular objects with
several interior distance peaks can split, and touching objects with one
retained peak can merge. The [watershed2D notebook](../examples/segmentation/watershed2D.ipynb)
shows segmentation and reopening on the native grid.

## Watershed 3D segmentation

Set `method="watershed3D"` in `segmentation_args` for direct volumetric
segmentation. Watershed3D uses one prepared channel and the same required
intensity threshold and working-grid `min_distance` (default 3) as Watershed2D.

```python
segmentation_args = dict(
    method="watershed3D", input_channels=[0], threshold=60, min_distance=8,
)
preprocessing_args = []
```

The distance transform uses the resolved native ZYX voxel sizes. After
plane resampling it uses native Z and the achieved YX spacing. After
volume resampling or isotropization it uses the achieved ZYX spacing,
including the effect of rounding the working dimensions. If any axis
lacks calibration, the distance transform uses unit sampling on all axes.
Physical resampling still requires calibration for the axes it transforms.

`min_distance` measures working-grid index steps, so peak suppression can
span different physical distances along different axes. Fallback markers
for unseeded foreground components can be closer than this setting. To
make marker spacing more uniform in physical space, use volume-scope
`isotropization` with a `target_spacing_um` suited to the experiment.
Resampling can change the intensity mask. Weak fluorescence, irregular
objects and touching objects remain subject to the same threshold and
peak limitations as in 2D. The
[watershed3D notebook](../examples/segmentation/watershed3D.ipynb) shows
segmentation and native-grid reopening on an anisotropic volume.

## Sobel 2D segmentation

Set `method="sobel2D"` without a model and supply one prepared channel.

```python
segmentation_args = dict(
    method="sobel2D", input_channels=[0], low_threshold=0.01,
    high_threshold=0.05, min_component_area=10,
)
preprocessing_args = []
```

The two thresholds use Sobel gradient-magnitude units on the prepared
float32 plane. Integer inputs are scaled by their dtype range before
Sobel. Floating inputs retain their intensity scale. Optional
preprocessing runs first, so smoothing raw integer counts can produce
a floating input that still uses count units. Set the thresholds
accordingly. `min_component_area` counts working-grid edge pixels before
contour filling. It applies to edges rather than filled instance area.

Sobel2D fills external contours. Identical fills keep the lowest
component ID, and nested fills keep the outer footprint. This can fill
genuine internal holes. After those rules, every partially overlapping
candidate is rejected and the count is reported for that plane.
Unrelated masks preserve their geometry. Touching cells may merge, and
weak or broken boundaries may be missed. The
[Sobel2D notebook](../examples/segmentation/sobel2D.ipynb) shows irregular
footprints, thin protrusions, and these ownership rules.


## Preprocessing

Give `preprocessing_args` as an ordered list of dictionaries. Each operation
names its method and applicable scope, along with explicitly selected
parameters. Omission leaves the model input without additional qlivecell
preprocessing. Model-level normalization remains a separate choice.

```python
preprocessing_args = [
    {"method": "gaussian", "scope": "plane", "sigma": 1.0, "sigma_units": "px"},
    {"method": "stardist_normalizer", "scope": "plane"},
]
```

The [preprocessing catalogue](../examples/preprocessing/README.md) provides the
34 integrated operations with scopes, parameter definitions, units and
notebooks. Select `spatial_resampling` or `isotropization` as the final
operation. Plane scope changes YX. Volume scope can change Z and is available
for direct 3D methods. Label reconstruction uses the original native grid.
Native intensities continue to supply analysis and display.

## External tiling

Set `tiling_args=None` (the default) for ordinary inference. Set all five
fields below when requesting external tiling. The numbers are illustrative
for YX working-grid images.

```python
tiling_args = {
    "core_shape": (448, 576),
    "halo": (96, 96),
    "overlap_threshold": 0.35,
    "min_intersection": 8,
    "ambiguity_margin": 0.05,
}
```

| Field | Contract |
| --- | --- |
| `core_shape` | Positive integer axis lengths in working-grid pixels or voxels. |
| `halo` | Nonnegative integer context lengths per side, in the same axis order. |
| `overlap_threshold` | Inclusive shared-window IoU cutoff in [0, 1]. |
| `min_intersection` | Positive minimum shared-window intersection count, in pixels or voxels. |
| `ambiguity_margin` | Minimum gap between best and next-best shared-window IoU scores, in [0, 1]. Exact ties stay unresolved. |

External YX tiling supports `custom2D`, `stardist2D` and `cellpose2D`.
External ZYX tiling supports `custom3D` and `cellpose3D`. For full-depth XY
tiling in 3D, set the Z core to cover the achieved working depth. Cellpose3D
tiled reads require at least two samples along each spatial axis. A single
covering core uses ordinary inference.

qlivecell preprocesses each source before reading overlapping tiles. Tile
inference runs independently. Ownership comes from each tile's core. Halo
geometry supplies identity evidence. qlivecell reconciles a complete plane
or volume before native reconstruction. For 2D methods, cross-Z association
then runs over the complete planes. Positive tiled Cellpose minimum size is
applied after stitching and native reconstruction. Native model tiling can
still take place inside a tile prediction. Tile-local normalization and
missing or merged tile predictions can change the scientific result.
[External and native tiling examples](../examples/tiling/README.md)

## Single-source postprocessing

Use `postprocessing_args` to apply ordered operations to the final result of a
single segmentation source. Put source-only operations inside
`segmentation_args["postprocessing_args"]`. Source operations run first.
Both accept a list of operation dictionaries. `None` and `[]` disable a list.

```python
experiment = cellSegTrack(
    image_path,
    results_path,
    segmentation_args={
        "method": "custom2D",
        "model": predict_plane,
        "postprocessing_args": [
            {"method": "filter_instances", "criteria": {"area": (30, None)}, "units": "um"},
        ],
    },
    postprocessing_args=[
        {"method": "closing", "radius": 0.5, "radius_units": "um"},
    ],
    calibration={"voxel_size_um": (None, 0.5, 0.5)},
)
experiment.segment()
```

The example keeps complete objects with an area of at least 30 µm² and applies
closing with a radius of 0.5 µm to the remaining masks. A filter bound of
`None` leaves that side unrestricted. Measurements and morphology use the
native grid after tile stitching, spatial reconstruction and any cross-Z
association. The saved labels, sparse masks, outlines and centers describe the
final geometry. A filter such as `central_plane_area` measures one representative
section of a 3D instance and keeps or removes the whole identity.

A single acquired plane uses YX by default, including TIFF inputs stored with a
singleton Z axis. Use `scope="volume"` for explicit ZYX morphology. Stack-only
measurements such as `volume` and `z_extent`, and border measurements explicitly
including Z, also use ZYX. For a multi-plane acquisition, select `scope="plane"`
or `"volume"` for each morphology operation. The choice controls whether the
operation acts independently on each XY section or jointly in ZYX.

Physical thresholds require calibration for the axes used by that measurement or
operation. Supply missing native steps with `calibration["voxel_size_um"]` in
ZYX order. Use `units="px"` for thresholds in native sample units, or
`radius_units="px"` for a morphology radius in native sample units.

Postprocessing runs during `segment()` and through `run()`. `load()` and
`track()` use the saved final masks. Keep the operation lists in your analysis
script to reproduce the run. [Executable 2D and 3D example](../examples/analysis/workflow_postprocessing.ipynb) · [Standalone measurements and morphology](../examples/analysis/API_REFERENCE.md)

After a failed segmentation, the in-memory object may be inconsistent with
the saved results. If publication rollback also fails, qlivecell reports the
recovery directory containing the previous files and identifies the restoration
failures. Restore the affected results first, then construct a new
`cellSegTrack` object and reopen the saved results before continuing.

## Multi-source and final-output postprocessing

Each named source can define its own `postprocessing_args`. These operations
consume that source's native-grid prediction after tile stitching, spatial
reconstruction and any cross-Z association. The combination or refinement
sequence then sees the edited sources. The top-level `postprocessing_args`
acts only on the final output of the sequence.

```python
experiment = cellSegTrack(
    image_path,
    results_path,
    analysis_channel=0,
    segmentation_args=[
        {
            "name": "cellpose",
            "method": "cellpose2D",
            "model": cellpose_model,
            "input_channels": [0],
            "postprocessing_args": [
                {"method": "filter_instances", "criteria": {"area": (30, None)}},
            ],
        },
        {
            "name": "stardist",
            "method": "stardist2D",
            "model": stardist_model,
            "input_channels": [0],
        },
    ],
    combined_segmentation_args=[
        {
            "method": "complementary",
            "inputs": ["cellpose", "stardist"],
            "output": "combined",
            "overlap_threshold": 0.5,
        },
    ],
    postprocessing_args=[{"method": "closing", "radius": 0.5}],
    calibration={"voxel_size_um": (None, 0.5, 0.5)},
)
experiment.segment()
```

The example uses a single acquired plane with a Cellpose source prioritized
over a StarDist source. The Cellpose source filter keeps complete detections
of at least 30 µm² before overlap decisions. Removing a small false detection
at this stage can allow a lower-priority detection it would have suppressed.
If the rule runs only after combination, the suppressed prediction is already
absent. Likewise, a source filter can remove evidence a consensus or refinement
would have used. Choose source rules with those consequences in mind.

The radius of 0.5 µm is applied to the combined result. None of the intermediate
combination rasters are processed by that top-level operation. The same
dimensional scope and calibration rules as for single-source postprocessing
apply to each source and the final result. Saved rasters reflect the final
geometry. Opening the combined results extracts their sparse masks, outlines
and centers.

[Workflow notebook](../examples/analysis/workflow_postprocessing.ipynb) · [Threshold exploration](../examples/analysis/threshold_exploration.ipynb)

## External masks and named sources

To ingest finished native rasters, use
[`import_segmentation()`](../examples/import_segmentation/README.md). To link
plane-local external IDs before import, use
[`associate_z_sections()`](cross-z-association.md#standalone-association).

Use a list of named `segmentation_args` dictionaries for multiple sources.
Each source owns its `input_channels`, preprocessing, `tiling_args`,
cross-Z settings and source postprocessing. Keep the analysis channel, calibration, tracking and
display at experiment level. Give `combined_segmentation_args` as one
operation dictionary or an ordered list. Operations reference earlier named
sources or results. The final prediction is saved on the native grid.
Intermediate prediction checkpointing is pending separate development.
[Named workflow syntax and examples](../examples/segmentation/SEGMENTATION_SOURCES.md)

## Standalone combination, refinement and analysis

Call `combine_segmentations` with aligned YX or ZYX arrays. Set an explicit
`overlap_threshold` in [0, 1]. Complementary combination adds detections in
priority order. Consensus requires `min_agreement` and can use reference
or symmetric mode. [Complementary](../examples/segmentation/COMPLEMENTARY.md) ·
[Reference consensus](../examples/segmentation/REFERENCE_CONSENSUS.md) ·
[Symmetric consensus](../examples/segmentation/SYMMETRIC_CONSENSUS.md)

`refine_segmentation_to_reference` accepts aligned YX or ZYX instance
rasters. It supports explicit or reciprocal matches, contraction toward a
reference, optional geometry-based protrusion recovery and optional
quality gates. Distance parameters are specific to YX and ZYX. Supply explicit
physical ZYX calibration for volumetric contraction.
[Contraction](../examples/segmentation/REFERENCE_CONTRACTION.md) ·
[Complete refinement reference](../examples/segmentation/REFERENCE_REFINEMENT.md)

The integrated standalone tools expose exact overlaps, local thickness,
protrusion detection and reconnection. These tools operate on mask
geometry and do not require tracking.
[Mask tools and signatures](../examples/segmentation/README.md#exact-instance-overlaps)

`qlivecell.analysis` provides calibrated measurements, distribution thresholds,
whole-instance filters, morphology, derived regions and explicit ID edits on YX
or ZYX labels. Use these operations directly on the native label raster.
[Analysis notebooks](../examples/analysis/README.md#run-the-examples) · [API reference](../examples/analysis/API_REFERENCE.md)
