# qlivecell

**qlivecell** is an open-source Python package for **semi-automatic cell segmentation and tracking in multichannel 2D/3D time-lapse microscopy**, with a strong focus on **fast manual curation** and **annotation of cellular events** (e.g., mitosis and apoptosis).

It provides a modular pipeline that combines state-of-the-art segmentation methods with point-based tracking, efficient handling of large movies through batch processing, and an interactive user interface designed to quickly correct segmentation/tracking errors.

> Repository: https://github.com/dsb-lab/qlivecell

---

## Key features

- **2D and 3D segmentation workflows**
  - Integrates **StarDist**, **Cellpose** and optional **CytoNucs** segmentation models.
  - Supports a **2D-to-3D concatenation** strategy for anisotropic stacks (segment in 2D, link masks across z).

- **3D mask building + automatic correction utilities**
  - Slice connection across z using a distance-based linking criterion.
  - Detection and correction of over-concatenated masks using combined intensity/overlap profiles.
  - Tools to remove **debris** (size filtering), and to split long/overlapping masks using length-based thresholds.

- **Cell tracking**
  - **Greedy tracking** (fast, distance-based).
  - **Hungarian tracking** (distance + volume + shape; configurable weights).

- **Interactive curation & annotation UI**
  - Matplotlib-based GUI with keyboard-driven actions for efficient curation.
  - Visualization of masks/outlines/centers over raw data and multichannel inspection.
  - Support for annotation of events in time and space.

- **Batch mode for large datasets**
  - Processes data in time batches to reduce memory usage.
  - Propagates label corrections forward in time via correspondence structures.

- **Interoperability**
  - Outputs stored in portable formats (e.g., NumPy `.npy` label masks), easy to use with external tools.
  - Optional integration with **napari** for visualization workflows.

---

## Installation

qlivecell 0.1.0 requires Python 3.11 or later. From a checkout, create and
activate a virtual environment, then install the features you use.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The base install supports tracking, saved results, and Matplotlib. Add `qt`
for PyQt6, `napari` for the 3D viewer, or `cellpose` for Cellpose. For
StarDist, select its extra and **one** TensorFlow extra per environment.

| StarDist environment | Install from the checkout |
| --- | --- |
| CPU | `python -m pip install -e '.[stardist,tensorflow,qt]'` |
| CUDA 12 (Linux) | `python -m pip install -e '.[stardist,cuda12,qt]'` |
| CUDA 13 (Linux, release candidate or newer) | `python -m pip install -e '.[stardist,cuda13,qt]'` |

Use separate environments when switching between CUDA 13 and the standard
TensorFlow distribution. pip combines requested extras, and both distributions
write the same `tensorflow` package files. qlivecell detects the overlapping
installs at import. StarDist also needs a model checkpoint, which
`StarDist2D.from_pretrained(...)` downloads on first use. [TensorFlow installation guide](https://www.tensorflow.org/install/pip) · [CUDA 13 wheels](https://pypi.org/project/tensorflow-cuda13/)

Use the `cellpose` extra for Cellpose 4 or `cellpose3` for Cellpose 3
in separate environments. Both are optional. The verified common
Python version is 3.12. Cellpose 3.1.1.2 requires NumPy below 2.1.
Use `models.CellposeModel` and choose source channels with
`segmentation_args["input_channels"]`. For default Cellpose 3
models, select the primary source channel first and optionally
the auxiliary nuclear channel second. Cellpose 4 accepts one to
three channels in the order supplied. Use `gpu=False` for CPU
inference. For GPU inference, select a PyTorch build for your
driver and platform before installing the Cellpose extra, and
verify `torch.cuda.is_available()`. The TensorFlow extras
configure StarDist's runtime. See [Cellpose segmentation](#cellpose-segmentation)
for the validated DINO setup. [Cellpose settings](https://cellpose.readthedocs.io/en/latest/settings.html) · [PyTorch installation](https://pytorch.org/get-started/locally/)

### Linux display troubleshooting

When qlivecell launches its Matplotlib curation or napari viewer on a Wayland
session, it prefers Qt's native Wayland plugin and includes XCB as a fallback
if `DISPLAY` is set. On X11, Qt uses its default platform. qlivecell honors
`QT_QPA_PLATFORM` and the Matplotlib backend already selected by the caller.

- If you already have a Qt application, set its platform before that application
  starts. To diagnose plugin loading, launch the script with
  `QT_DEBUG_PLUGINS=1 QT_QPA_PLATFORM=wayland python your_script.py`.
- On X11 or XWayland, try `QT_QPA_PLATFORM=xcb` for a single launch. Qt 6's
  XCB plugin needs the system X11 libraries, including `libxcb-cursor0` on
  Ubuntu. If a runtime library is missing, use native Wayland where available
  or ask the system administrator to provide the library.
- Use `MPLBACKEND=Agg` for headless Matplotlib runs. For Qt tests without a
  display, use `QT_QPA_PLATFORM=offscreen MPLBACKEND=QtAgg`.

[Qt platform selection](https://doc.qt.io/qt-6/qpa.html#selecting-a-qpa-plugin) · [Qt Linux runtime requirements](https://doc.qt.io/qt-6/linux-requirements.html)

---

## Quickstart

The minimal workflow with **qlivecell** consists of:

1. Initializing a `cellSegTrack` object
2. Running or loading segmentation & tracking
3. Inspecting and curating results using the built-in GUI

```python
from qlivecell import cellSegTrack
from stardist.models import StarDist2D

model = StarDist2D.from_pretrained('2D_versatile_fluo')
cST = cellSegTrack(
    "path/to/image_data",
    "path/to/output",
    analysis_channel=0,
    segmentation_args={'method': 'stardist2D', 'model': model, 'input_channels': [0]},
    preprocessing_args=[{'method': 'stardist_normalizer', 'scope': 'plane'}],
    concatenation3D_args={...},
    tracking_args={...},
    error_correction_args={...},
    batch_args={...},
    plot_args={...}
)

# Run segmentation + tracking
cST.run()

# or load existing results
# cST.load()

# Launch interactive curation 
# cST.plot()

```

To run the stages separately, call `cST.segment()` to save instance masks,
then `cST.track()` to link them across time. Call `cST.load()` to reopen saved
results for inspection or curation.

For previously computed instance masks, use `cST.import_segmentation()` and
then `cST.load()`. The [segmentation import guide](examples/import_segmentation/README.md)
covers arrays, files, directories, and five model-independent notebooks.

Each selection uses zero-based source channel indices.
Set `input_channels` explicitly when segmenting multichannel
images and set `analysis_channel` for a new multichannel
experiment. The analysis channel supplies native intensity measurements.
Single-channel defaults select channel 0. When reopening results
without inference, omit the model input channels and reuse the
recorded analysis channel. An explicitly different analysis
channel is rejected. `plot_args["channels"]` only controls
display and defaults to all source channels. With more than three
display channels, the correction GUI overlays additional channels
in the existing RGB slots in order.

Cellpose2D and StarDist2D predictions are no longer discarded by a fixed
per-plane intensity cutoff. Dim or dark masks can now reach Z association
and tracking.

Set `plot_args={"plot_scale": 0.5}` when creating a tracker or calling
`plot()` to display roughly half as many pixels along each spatial axis.
`plot_scale` defaults to `1.0` and accepts finite real scalars with
`0 < plot_scale <= 1`. The display size is rounded to the nearest
integer along each axis, with a minimum of one pixel. Use the viewer's
zoom controls for magnification. Native masks and saved rasters keep
their original resolution. At reduced display scales, a thin feature
can fall between displayed samples.

The former `plot_stack_dims` keyword has been removed. Supply
`plot_scale` for current plotting calls. The Matplotlib correction view shows one XY plane at a time.
The Z slider selects a single plane, and selections stay associated
with their original time and Z while you navigate. You can draw or
select across consecutive planes and times, then confirm the edit.
The former `plot_layout` and `plot_overlap` arguments have been removed.
Older experiment JSON that contains former plotting fields remains readable.

### Cellpose segmentation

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

Use a separate environment for each generation. The DINO runs used
Python 3.11.18, Cellpose 4.2.1.1, PyTorch 2.8.0 with the CUDA 12.8 wheel,
TorchVision 0.23.0 with the matching CUDA wheel, and DINOv3 0.0.1 from the
pinned source revision. The recommended Linux profile used NumPy 1.26.4
and SciPy 1.15.3. The separate NumPy 2.3.5 and SciPy 1.16.3 environment
was also used for qlivecell regression and Cellpose 4 inference. The
Cellpose 3.1.1.2 runs used NumPy 1.26.4. Its package requires NumPy below
2.1. These are tested combinations. [Pinned DINOv3 source](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) · [Cellpose model and tile documentation](https://cellpose.readthedocs.io/en/latest/models.html)

DINO checkpoints require the additional DINOv3 package and its
runtime dependencies. Use the pinned source with a matching PyTorch and
TorchVision installation. The Cellpose constructor can download a named
checkpoint from the official Cellpose registry when it is missing. For
offline use, place the checkpoint file under its registered name in
`CELLPOSE_LOCAL_MODELS_PATH` before importing Cellpose, or pass its local
path to `pretrained_model`. Cellpose constructs the DINO encoder and
loads the Cellpose checkpoint, so this path does not fetch separate Meta
pretraining weights. Review the separate model and DINOv3 terms.
[Cellpose checkpoint registry](https://huggingface.co/mouseland/cellpose-sam/tree/main) · [DINOv3 licence](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)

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
Saved results can reopen without the segmentation model.

[Cellpose-DINO segmentation and tracking notebook](examples/segmentation/cellposeDINO.ipynb) · [Four-checkpoint comparison notebook](examples/segmentation/cellpose_comparison.ipynb)

### InstanSeg 2D segmentation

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

The [InstanSeg 2D notebook](examples/segmentation/instanseg2D.ipynb)
shows separate nuclei and whole-cell runs, including multichannel input
and calibrated resampling.

### micro-SAM 2D segmentation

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
[dependency profile](examples/segmentation/README.md#micro-sam-dependency-profile).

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

The [micro-SAM example](examples/segmentation/microsam2D.ipynb) compares
AIS, AMG and APG on the same simulated fluorescence movie and reopens
all three sets of tracked masks.

### micro-SAM 3D segmentation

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

Use the separate [micro-SAM 2.0.2 dependency profile](examples/segmentation/README.md#micro-sam-dependency-profile).
The engine is selected by the initialized pair. With `segmentation_mode="ais"`,
`foreground_threshold` governs the learned foreground gate, `density_threshold`
controls seed selection, and `min_size` counts working-grid voxels at the
upstream AIS size-filter step. With `segmentation_mode="apg"`, upstream proposes
anchors from the convergence density, scores their SAM2 masks and propagates
accepted candidates in both Z directions. Propagated masks can extend beyond
the decoder's thresholded foreground. Anchor refinement can change mask shape
without resolving an identity split. A relative size cap can reject genuine
objects. See the [complete parameters and refinement syntax](examples/segmentation/README.md#volumetric-apg-parameters).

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
geometry and identity. External qlivecell tiling is a separate future capability.
Omission keeps upstream generation defaults. Explicit `early_stop_patience=None`
and `refinement=None` disable their respective steps for APG.

Engine validation checks the pinned upstream APG classes and their internal
video-predictor attributes. Researchers select the checkpoint and inference
settings. CPU and CUDA can return substantially different segmentation. An
archived lateral-resampling comparison found an extra upstream CPU mask
covering about 86% of the native volume, with the cause still unidentified.

The [volumetric AIS notebook](examples/segmentation/microsam3D.ipynb) compares
volumetric and plane-wise AIS and demonstrates tracking and reopening. The
[volumetric APG notebook](examples/segmentation/microsam3D_APG.ipynb) demonstrates
refinement, resampling, tiling and exact native-mask reopening.

### CellSeg3D volumetric segmentation

`cellseg3D` uses a user-initialized PyTorch foreground model with parameters on
the intended inference device. It requires one prepared fluorescence channel.
The [CellSeg3D notebook](examples/segmentation/cellseg3D.ipynb) loads the public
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

See the [CellSeg3D dependency notes](examples/segmentation/README.md#cellseg3d-dependency-profile)
for the tested reconstruction behavior and runtime profile limitations.

#### WNet3D semantic output selection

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

The [WNet3D notebook](examples/segmentation/cellseg3D_WNet.ipynb) compares both
outputs, with the original watershed thresholds and exact native-mask
reopening. With output 1, all voxels were eligible for flooding and the
largest region covered 76.365% of the crop. The example has no independent
reference labels. See the [semantic output reference](examples/segmentation/README.md#wnet3d-semantic-output-selection)
for the tested runtime, weights and parameter interactions.

### Omnipose 2D segmentation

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
prediction fields within the prepared plane. External qlivecell spatial
tiling is a separate future capability.

See the [Omnipose profile and parameter table](examples/segmentation/README.md#omnipose-dependency-profile)
and the [executed segmentation and tracking notebook](examples/segmentation/omnipose2D.ipynb).

### PanSeg 3D compartment segmentation

`panseg3D` uses a PanSeg zoo checkpoint to predict a membrane-boundary field,
then partitions the volume with distance-transform watershed and multicut.
Use a separate [PanSeg CPU inference profile](examples/segmentation/README.md#panseg-3d-dependency-profile)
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
without providing the model. The [PanSeg notebook](examples/segmentation/panseg3D.ipynb)
shows automatic and explicit patch geometry, segmentation, tracking, and
exact reopening on a synthetic membrane time lapse. See the
[full parameter reference](examples/segmentation/README.md#panseg-3d-parameter-reference)
for defaults, calibration and limitations. Choose the checkpoint and
settings for the signal and specimen being studied.

### CytoNucs segmentation

`cytonucs2D` segments prepared planes and optionally concatenates across Z.
`cytonucs3D` preserves the instance identities of direct volumetric
prediction. Initialize a local checkpoint with `load_cytonucs_model`, select
acquisition channels with `input_channels` and use `channel_packing` when the
model expects specific channel positions or an unused zero-filled channel.
Choose `target` from the biological levels defined by the checkpoint. The
upstream `cytoplasm` target is the whole-cell mask, including nuclear regions.
The conventional backend persists the selected layer and supports model-free
reopening. Upstream parent-child links remain outside this persistence format.
See the [CytoNucs guide](examples/segmentation/CYTONUCS.md) for the optional
runtime, checkpoint provenance and complete channel mapping example.

### Custom 2D segmentation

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
The [custom2D notebook](examples/segmentation/custom2D.ipynb) shows the
complete workflow with thresholding and connected-component labeling.

### Custom 3D segmentation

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

The [custom3D notebook](examples/segmentation/custom3D.ipynb) uses
volume-wise normalization, thresholding, and connected-component labeling.

### Watershed 2D segmentation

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
retained peak can merge. The [watershed2D notebook](examples/segmentation/watershed2D.ipynb)
shows segmentation and reopening on the native grid.

### Watershed 3D segmentation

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
[watershed3D notebook](examples/segmentation/watershed3D.ipynb) shows
segmentation and native-grid reopening on an anisotropic volume.

### Sobel 2D segmentation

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
[Sobel2D notebook](examples/segmentation/sobel2D.ipynb) shows irregular
footprints, thin protrusions, and these ownership rules.

### Optional image preprocessing

See the [preprocessing guide and catalogue](examples/preprocessing/README.md)
for scientific principles, parameter details, and the notebook index.

Pass `preprocessing_args` to `cellSegTrack` as a list of operations in
execution order. Omit it or use `[]` for direct model input after channel
selection. Each operation consumes the previous output, including when
you repeat an operation with different settings. The operations below
are included in the base installation and work with StarDist and Cellpose.

Preprocessing works on selected channels in their configured order,
including repeated indices. Application processes one time point at a
time. Temporal background estimation runs once before segmentation
and supplies the same estimate throughout the run.
Specify `"plane"` to work independently on YX planes or `"volume"` to
work across ZYX, according to the operation's supported scopes. These
scopes are independent of whether inference is 2D or direct 3D.
Native intensity measurements and reopening use the reference
images. Reopening and ordinary batch navigation reuse saved labels.

Use [CLAHE](examples/preprocessing/README.md#clahe) for local contrast
enhancement with explicit spatial tile sizes.

Use [calibrated background subtraction](examples/preprocessing/README.md#calibrated-background-subtraction)
to subtract explicit arrays, external NumPy maps or native-channel references
with independent source and target selection. The same operation accepts a
[temporal minimum or exact percentile](examples/preprocessing/README.md#temporal-background-subtraction).
[Total variation](examples/preprocessing/README.md#total-variation) denoises
individual planes or volumes with the Chambolle solver.
Optional [spatial resampling](examples/preprocessing/README.md#spatial-resampling)
or [isotropization](examples/preprocessing/README.md#isotropization) goes
last in `preprocessing_args`. The model uses the requested working grid.
qlivecell reconstructs integer labels on the native image before measuring
or tracking cells.
The [notebook guide](examples/preprocessing/README.md#notebook-index) lists
the data generation commands, checkpoints and execution prerequisites.

#### Percentile normalization

`stardist_normalizer` scales each channel independently using CSBDeep's
lower and upper spatial percentiles. Use plane scope for separate
bounds on each Z slice or volume scope for shared bounds across Z.

```python
preprocessing_args = [
    {"method": "stardist_normalizer", "scope": "plane", "pmin": 3, "pmax": 99.8, "clip": False},
]
```

`pmin` defaults to 3 and `pmax` to 99.8. Both must be in [0, 100], with
`pmin` smaller than `pmax`. The output is float32. Values outside the
percentile bounds can fall outside [0, 1]. Set `clip=True` to clip
them to that interval. Finite constant regions with equal representable
bounds map to zero. Non-finite values can propagate through the scaling.
The example reproduces the former implicit StarDist2D normalization.

Preprocessing and native model normalization run independently.
A supplied StarDist `normalizer` still runs after preprocessing.
Cellpose's native `normalize` argument accepts its usual boolean or
dictionary. The tested Cellpose 3 and 4 releases override
`"norm3D": False` when normalization is enabled for direct multi-plane
3D inference. Choose preprocessing and model settings together if
you want to avoid scaling twice.

#### Min-max normalization

`minmax_normalizer` subtracts the observed minimum and divides by the
observed range. Each nonconstant region maps to [0, 1]. A constant
region maps to zero, including blank fluorescence channels.

```python
preprocessing_args = [
    {"method": "minmax_normalizer", "scope": "volume"},
]
```

Specify `"plane"` for YX bounds independently per plane and channel or
`"volume"` for ZYX bounds independently per channel. Both scopes process
one observation at a time, require no calibration, and work with
independent 2D and direct 3D segmentation. A volume normalization that
ends the volume-dependent part of a 2D pipeline computes bounds once
from the preceding operations and applies them plane by plane.

Boolean, integers through 16 bits, float16 and float32 produce float32.
Wider integers through 64 bits and float64 produce float64. Wide
integer samples are subtracted before floating conversion so that narrow
ranges near the integer limits retain their contrast. Very wide ranges
can merge nearby normalized values through floating-point rounding.
NaN, infinity and unsupported dtypes are rejected. There is no
denominator epsilon.

An isolated high or low intensity can compress the contrast of the
remaining pixels. Independent scaling across planes or observations can
erase relative brightness differences, and weak noise can fill the range
in a nearly blank image. Use normalized intensities for temporary
segmentation preparation and use native counts for intensity analysis.
Fixed detector-range conversion uses the same fixed bounds regardless of
the observed intensities. Percentile normalization uses chosen percentiles
and can be less sensitive to isolated extremes. Cellpose's own
normalization remains independently configurable. In some cases, it
makes an additional min-max step largely redundant.

#### Z-score normalization

`zscore_normalizer` subtracts the mean and divides by the population
standard deviation. Use `"plane"` for independent YX statistics per Z
plane and channel, or `"volume"` for ZYX statistics per channel of one
observation. It retains signed values, maps constant regions to zero
and rejects nonfinite inputs. A final volume-dependent Z-score can
stream over planes in independent 2D inference.

```python
preprocessing_args = [
    {"method": "zscore_normalizer", "scope": "volume"},
]
```

#### Gaussian filtering

`gaussian` smooths each selected channel independently using SciPy.
The example below filters each plane before calculating volume-wide
normalization bounds from the filtered pixels.

```python
preprocessing_args = [
    {"method": "gaussian", "sigma": 0.5, "sigma_units": "um", "scope": "plane"},
    {"method": "stardist_normalizer", "scope": "volume"},
]
```

Set `scope` explicitly. A positive scalar `sigma` applies to YX for
`"plane"` or ZYX for `"volume"`. A per-axis `sigma` follows that order
and accepts zeros to leave individual axes unfiltered. An all-zero
sequence leaves the image and its dtype intact. Micrometres are the
default and require voxel sizes for the filtered axes. Use `"px"`
for native sampling units, with pixels along Y and X and planes along
Z. Singleton axes are unfiltered. Each selected channel is filtered
independently, and the intensity scale is preserved.

The defaults are `truncate=4.0` and `mode="reflect"`. You can also use
`"nearest"`, `"mirror"`, `"wrap"` or `"constant"`. With constant
padding, `cval` defaults to zero in the image's intensity units.
The output is float32 for integers up to 16 bits and for float16 or
float32 input. Wider integers and float64 input produce float64.
Some 64-bit integers cannot be represented exactly as float64.
To reproduce the examples' earlier spatial kernel use
`sigma=1`, `sigma_units="px"`, `scope="plane"`, `truncate=1` and
`mode="nearest"`. This filter preserves the original intensity scale.

Spatial preprocessing runs after intensity filtering on the native grid.

#### Median filtering

`median` replaces each sample with the middle value of an odd, centred
rectangular neighbourhood. It can remove isolated bright or dark pixels
while retaining a sharp edge. Each channel is filtered independently.
Specify `"plane"` for YX rectangles on each Z slice or `"volume"` for
ZYX boxes.

```python
preprocessing_args = [
    {"method": "median", "radius": 0.5, "radius_units": "um", "scope": "plane"},
]
```

`radius` is the half-width on each axis. A scalar applies to all axes
of the selected scope. A sequence follows YX or ZYX order. The default
`radius_units="um"` uses the resolved voxel sizes. Each half-width is
divided by its spacing and floored using the supplied decimal values.
For example, 0.6 µm with spacing `(1.5, 0.3, 0.2)` gives native radii
`(0, 2, 3)`. The window sizes are `2 * radius + 1`, or `(1, 5, 7)`
in this example. A half-width smaller than the spacing skips that axis.
Positive physical radii on non-singleton axes require calibration.
Choose `radius_units="px"` for whole native samples, meaning pixels in
Y and X and planes in Z. A zero sample radius skips an axis and an
all-zero sample radius leaves the input intact. Singleton axes are
unfiltered.

Boundary modes match Gaussian filtering. Reflect is the default.
Constant mode accepts `cval` in the input intensity units and defaults
to zero. Integer images require an exactly representable integer
padding value. Floating padding is rounded to the input dtype.
Median filtering preserves dtype and intensity scale. Float16 uses a
float32 working buffer. Active filtering rejects NaNs and 64-bit
integers outside the contiguous exact float64 interval
[-2^53, 2^53]. Infinities are ordered floating-point samples.
Large neighbourhoods can be expensive in SciPy.

For example, calculating volume-wide normalization bounds after
plane median filtering uses the filtered planes:

```python
preprocessing_args = [
    {"method": "median", "radius": (1, 2), "radius_units": "px", "scope": "plane"},
    {"method": "stardist_normalizer", "scope": "volume"},
]
```

#### Rolling ball background subtraction

`rolling_ball` estimates a background beneath bright fluorescence features
using scikit-image, then subtracts that estimate in the input intensity
units. It estimates each channel independently in YX (`"plane"`) or ZYX
(`"volume"`). It operates on one observation at a time.

```python
preprocessing_args = [
    {"method": "rolling_ball", "radius": 6.0, "radius_units": "um",
     "scope": "plane", "kernel_height": 50.0},
]
```

Specify `radius`, `scope`, and the positive `kernel_height`. A scalar
radius applies to every spatial axis. A sequence gives spatial semi-axes
in YX or ZYX order. The default `radius_units="um"` divides the radius
by the calibrated spacing on each relevant axis. Use `"px"` for native
sample steps. Fractional semi-axes retain their geometry on the sampled
grid. A 6 µm radius at `(1.5, 0.3, 0.2)` µm gives native semi-axes
`(4, 20, 30)` and a full kernel of shape `(9, 41, 61)`. A zero-radius,
subpixel, or singleton axis contributes only its central offset and is
valid when another axis includes a neighbour. A positive physical radius
can still yield centre-only support when it is smaller than the sampling
intervals or the image dimensions exclude its neighbours. A centre-only
kernel would estimate each pixel as its own background and erase the
entire segmentation input on subtraction, so qlivecell raises an error.
Positive physical radii on nonsingleton axes require calibration.

`kernel_height` is the cap apex height in the numerical intensity units
at this step. If intensities are multiplied by a positive factor, multiply
the height by the same factor for an equivalent correction. A spatial
radius alone gives no intensity scale. The heights in these examples
illustrate a possible detector-count scale and depend on the dataset.
Broad bright features can become part of the estimated background.
An isolated dark pixel can depress the fitted background nearby.

The result uses float64 arithmetic and preserves the intensity scale.
Input arrays remain intact. The residual is neither clipped nor normalized.
The operation rejects nonfinite inputs and integers outside `[-2**53, 2**53]`.
Fractional precision still decreases at large intensity offsets. Subtraction
overflow raises an exception. Only in-bounds neighbors constrain the cap.
Scikit-image works on one spatial channel at a time and allocates padding
and a background buffer. The cost grows with the spatial kernel size.
Large anisotropic volume kernels can be expensive. In independent 2D
inference, a plane-only pipeline prepares one plane at a time.

To explicitly smooth before background subtraction and normalize after it:

```python
preprocessing_args = [
    {"method": "gaussian", "sigma": 0.8, "sigma_units": "px", "scope": "plane"},
    {"method": "rolling_ball", "radius": 12, "radius_units": "px",
     "scope": "plane", "kernel_height": 50.0},
    {"method": "stardist_normalizer", "scope": "volume"},
]
```

If normalization comes first, choose a height in the normalized units.

#### Gaussian background subtraction

`gaussian_background` estimates a low-frequency background with the
same Gaussian filter as `gaussian` and returns the input minus that
estimate. Ordinary Gaussian filtering returns the smooth estimate itself.
Each selected channel and observation is treated independently. Specify
`"plane"` for YX neighborhoods or `"volume"` for ZYX neighborhoods.

```python
preprocessing_args = [
    {"method": "gaussian_background", "sigma": 6.0, "sigma_units": "um",
     "scope": "plane", "truncate": 4.0, "mode": "reflect", "clip": False},
]
```

`sigma` and `scope` are required. A positive scalar sigma applies to every
spatial axis in scope. A sequence gives nonnegative sigmas in YX or ZYX
order. `sigma_units` defaults to `"um"`. Physical sigmas use the corresponding
resolved voxel sizes, so 6 µm at `(1.5, 0.3, 0.2)` µm in volume scope gives
`(4, 20, 30)` native sample steps. Select `"px"` to specify sample steps
directly. A zero sigma or singleton axis is inactive. At least one
nonsingleton axis must have effective smoothing. SciPy's discrete radius is
`int(truncate * sigma + 0.5)` in native steps. At least one axis must include
a nonzero neighbouring weight. An identity estimate would subtract each
pixel from itself, so qlivecell raises an error for that configuration.

The boundary modes and `cval` match `gaussian`. The default mode is
`"reflect"`, and `truncate` defaults to 4.0. Only `"constant"` accepts a
finite `cval`, which defaults to zero. Boundary padding influences the
estimated background near edges. The Gaussian average includes foreground
signal. Broad objects can be attenuated, and bright structures can leave
negative residuals nearby. Sigma determines the spatial scale of the
estimate and should be chosen for the structures and background in the
image.

The residual uses the input intensity units and can extend outside the
original range. `clip=False` is the default and preserves negative values.
`clip=True` sets negative values to zero. Neither mode normalizes or offsets
the image. Boolean, 8-bit integer and float16 inputs use float32 unless the
boundary mode is `"constant"`. All other supported cases use float64. Wider
precision avoids losing small residuals during background estimation for
inputs with larger numerical ranges. Float64 still loses precision when
the residual is very small relative to a large offset. Inputs with NaN,
infinity, or 64-bit integers outside `[-2**53, 2**53]` are rejected, and an
unrepresentable background or residual raises an error.

Subtraction and optional clipping reuse the independent Gaussian output.
The native reference is preserved. Independent 2D inference prepares one
plane at a time for plane-only pipelines. Volume steps can require an
entire selected observation, and large sigmas increase filtering cost.

For example, first remove isolated noise with median filtering, then
subtract the Gaussian background and calculate volume normalization bounds
from the residual. Each step uses its own settings.

```python
preprocessing_args = [
    {"method": "median", "radius": 1, "radius_units": "px", "scope": "plane"},
    {"method": "gaussian_background", "sigma": 8, "sigma_units": "px",
     "scope": "plane", "clip": True},
    {"method": "stardist_normalizer", "scope": "volume"},
]
```

#### White top-hat filtering

`white_tophat` subtracts a flat grayscale opening from the input.
Erosion first takes the minimum under a footprint and dilation then
takes the maximum of the eroded image. This can extract thin or small
bright features from a smoothly varying background. Broad objects that
contain the footprint can be attenuated, while bright outliers can
remain in the residual. Dark pits can bias the local opening. Neither
the footprint radius nor its numerical effect is equivalent to a
rolling ball radius or Gaussian sigma.

```python
preprocessing_args = [
    {"method": "white_tophat", "radius": 6.0, "radius_units": "um",
     "scope": "plane", "mode": "reflect"},
]
```

`radius` is required. A nonnegative finite scalar sets every spatial
semi-axis. A sequence follows YX order in plane scope or ZYX order in
volume scope. The default `radius_units="um"` divides each half-width
by its calibrated spacing. For example, 6 µm at spacing
`(1.5, 0.3, 0.2)` gives native semi-axes `(4, 20, 30)`. Select
`radius_units="px"` for native pixel or Z-plane steps. Fractional
semi-axes are supported. The centred Boolean ellipse or ellipsoid
includes offsets for which the sum of squared offset-to-semi-axis
ratios is at most one. Membership uses the supplied decimal values.
Singleton and sub-sample axes contribute only the centre. A footprint
with no neighbouring sample is rejected.

`mode` defaults to `"reflect"` and also accepts `"nearest"`,
`"mirror"`, `"wrap"` and `"constant"`. Only constant mode accepts
`cval` (defaults to zero). Padding is used in each pass and can
affect the residual near edges. The first four modes give
nonnegative residuals. An elevated constant `cval` can give negative
edge residuals, which are kept. Padding must be finite and fit the
input dtype. For integer and Boolean inputs it must be exactly
representable as an integer both in the input dtype and in float64's
contiguous exact integer range.

Output retains the input intensity units and shape. Unsigned inputs
keep their dtype outside constant mode. Boolean inputs give uint8
outside constant mode. Signed input and integer or Boolean constant
mode give the next wider signed integer, up to int64. Float16 gives
float32, while float32 and float64 retain their dtype. NaNs, infinities
and 64-bit integers outside `[-2**53, 2**53]` are rejected. A floating
residual that overflows its dtype raises an error. There is no implicit
clipping or normalization.

Processing leaves the native image intact and is independent by
channel and time. A plane-only pipeline with independent 2D inference
prepares one plane at a time. SciPy allocates erosion and backend
workspaces. Large footprints, particularly 3D ones, can be expensive.
Oversized reflected or periodic windows may use extra boundary padding
to preserve the requested geometry.

The following parameters are illustrative. Gaussian smoothing precedes
the opening, then normalization uses volume-wide bounds from the residual.

```python
preprocessing_args = [
    {"method": "gaussian", "sigma": 0.8, "sigma_units": "px", "scope": "plane"},
    {"method": "white_tophat", "radius": (2, 4), "radius_units": "px",
     "scope": "plane"},
    {"method": "stardist_normalizer", "scope": "volume"},
]
```

### TIFF filenames and time indices

`cellSegTrack` accepts a single TIFF containing the experiment or a directory
with one TIFF per time point. In a directory, the file sequence supplies the
movie's time axis. Each TIFF must represent a single time point.
TIFFs must be self-contained. Linked OME-TIFF datasets that depend on
other files for image data are rejected.

The input path determines whether qlivecell opens a single file or discovers
files in a directory. The extensions `.tif`, `.tiff`, `.ome.tif` and
`.ome.tiff` are recognized regardless of case.
For a directory, set `batch_args["name_format"]` to identify one numerical
field in the filename stem. For example, `{}` matches numerical stems,
`t{:04d}` matches names such as `t0010.tif`, and `well7_t{}_ch2` identifies
the time field between fixed literals. The field matches digits, and qlivecell
opens the actual filenames with their original padding. Subdirectories and
filenames outside the pattern are skipped. The pattern `{}` matches both
`10.tif` and `10.ome.tif`. An explicit suffix such as `{}.ome` still
matches the literal filename stem. Two files that match the same
numeric ID are rejected, including when their extensions differ.

The original filename IDs must be unique and consecutive. They can start
at any nonnegative integer. qlivecell sorts the paths numerically, so
`t0010.tif` through `t0012.tif` correspond to global internal indices 0 through
2. At each position, `image_files[t]` holds the resolved path and
`source_indices[t]` its original filename ID. The filename ID alone gives no
physical acquisition time. Batch-local indices are positions within the loaded
batch. A single TIFF uses positions along its normalized T axis as source
indices.

Changing batch size or overlap reuses the same source order. The lower-level
reader selects positions in this order, including repeated or reordered
positions. Set `batch_args={"name_format": "t{:04d}"}` to read names such as
`t0010.tif`.

### Internal raster filenames

Choose the results directory when constructing `cellSegTrack`. Each internal
label raster is named `{source_index}.npy`, using the unpadded acquisition
index. For example, `t0010.tif`, `t0011.tif`, and `t0012.tif` produce
`10.npy`, `11.npy`, and `12.npy`. Tracking and annotations still use global
positions 0, 1, and 2. A loaded batch uses its own positions starting at zero.
For a single TIFF the source indices are positions on the normalized T axis,
so its raster filenames start with `0.npy`.

Segmentation can start in an empty results directory. Tracking and reopening
access the expected rasters directly by source index. Missing raster errors
include the source-index filename. Files outside the expected set are ignored.
`name_format` selects input TIFFs. Exported TIFFs, including TIFFs written
by `separate_times_hyperstack()`, retain their own filename controls.

Use a separate results directory for each independently tracked experiment
or temporal section. Each session has its own metadata and cell labels.

### Source association on reopening

Finishing segmentation stores a `source` record in `metadata.json`. For a
TIFF directory, it records the ordered relative filenames and the acquisition
index of each observation. For a single TIFF, it records the filename and
uses positions on the normalized time axis. The saved frame count and Z, Y,
and X dimensions are reused. The source record adds the channel count,
resolved non-singleton axis order, native dtype, analysis channel, and
any effective intensity scaling. A common axis order or dtype is stored once.

When reopening, qlivecell compares the source record with the experiment
supplied to the new tracker before reading or rewriting label rasters.
`load(restore_metadata=False)` still reads saved metadata to check the source
and calibration. In-memory annotations are retained. Batch size, overlap, and
display settings can change. Moving intact inputs is supported when their
relative filenames and interpretation are preserved. Equivalent filename
patterns and axis or conversion settings are accepted when they resolve to
the same association and effective interpretation. Supply input settings when
constructing the tracker. Header information is captured at construction, so
use stable input files for the duration of a tracker session.

Original microscopy files are immutable inputs. qlivecell must never
overwrite or modify them. Source association validation checks filenames,
acquisition indices, structural compatibility, and effective image
interpretation. Pixel content identity remains unverified. Researchers must
preserve the original microscopy images and use them when reopening results.

If `metadata.json` lacks a source record, `load()` rejects the result set.

Experiments with only the older `info.json` remain readable. A successful
metadata save migrates that file to `metadata.json`. Ordinary `load()`
also saves after initializing the results, so it migrates legacy metadata
on successful reopening. If both filenames exist in one results
directory, qlivecell reports a conflict. Older qlivecell versions that
only read `info.json` need a pre-migration copy.
Use the earlier version to inspect those results, or rerun segmentation
in a separate results directory. This keeps the original unverified association
separate from newly produced results.

### TIFF input axes

`batch_args["axes"]` defaults to `None`. qlivecell uses reliable axis metadata
or an unambiguous layout, such as a single grayscale plane, automatically.
If the axes of a multidimensional TIFF are ambiguous, supply an axis string
in the order of the decoded dimensions of **each individual TIFF**. Use
`T` (time), `Z` (depth), `C` (channel), `Y` (row) and `X` (column). Each
letter can appear once, and `Y` and `X` are required.

| Input | Axis setting |
| --- | --- |
| Conventional 2D grayscale TIFF | Default (`None`) |
| Single volume with declared `ZYX` axes | Default (`None`) |
| Single 2D time-lapse TIFF with an unidentified frame axis | `batch_args={"axes": "TYX"}` |
| Multichannel OME-TIFF with reliable axis metadata | Default (`None`) |
| Directory of unlabeled grayscale volumes stored as `ZYX` | `batch_args={"axes": "ZYX"}` |
| Directory of unlabeled multichannel volumes stored as `ZCYX` | `batch_args={"axes": "ZCYX"}` |

Set `axes` when constructing `cellSegTrack`. qlivecell transposes the decoded
array to `TZCYX` and inserts length-one axes for missing dimensions, preserving
pixel values and dtype. It rejects unresolved ambiguity, declarations that
conflict with known axes, unsupported axes such as RGB samples (`S`), and
files with multiple image series.

### TIFF directory compatibility

Each TIFF must contain exactly one time point after axis normalization. All
files must have the same normalized Z, C, Y, and X dimensions. Different
declared axis orders and omitted singleton axes are accepted when those
dimensions match. Native loading and automatic full-range scaling require a
common source dtype. Explicit intensity bounds allow mixed source dtypes
when each file supports rescaling.

The tracker checks all resolved TIFF headers once at initialization, before
decoding images or writing segmentation rasters. The reader also checks
decoded arrays before selecting channels or stacking them. Rescaling rejects
non-finite values in the selected pixels.

### Experiment calibration

The tracker resolves one calibration from the TIFF headers when it is
constructed. Read it in `cST.calibration`. It stays the same when the batch
size, overlap, or loaded observations change.

Supply a `calibration` dictionary when you know values that are missing from the
TIFFs. Spatial sizes are in micrometres in `(Z, Y, X)` order. Time is in seconds.

```python
calibration = {"voxel_size_um": (1.5, None, None), "time_interval_s": 300}
cST = cellSegTrack("path/to/image_data", "path/to/output", calibration=calibration)

# Use one elapsed time per observation, in dense source order, for irregular timing.
calibration = {"elapsed_times_s": [0, 300, 610, 920]}
```

`None` leaves a value unspecified. Supply either `time_interval_s` or
`elapsed_times_s`. Sizes and intervals must be finite and positive. Elapsed
times must be finite, nonnegative and strictly increasing. Manual values
agreeing with TIFF metadata are accepted. Set `override_metadata=True` with
the replacement value to override a disagreement and receive a warning.
This override applies to valid values compared during experiment calibration.
An individual TIFF with malformed calibration can still be rejected during
metadata extraction.

Directory TIFFs must agree on each known spatial dimension after unit
conversion. A consistently declared value can supply that dimension for
other files, with a warning. qlivecell combines complementary declarations
before making any assumption. If exactly one lateral size is still missing,
qlivecell warns and assumes it equals the known lateral size. Independently
known X and Y sizes are preserved. Unknown Z or entirely unknown XY sizes
stay unspecified.

Reliable recorded observation times take precedence over nominal intervals.
A single OME-TIFF can provide recorded plane times for each observation.
For a directory, qlivecell uses a complete sequence of strictly increasing,
timezone-qualified OME acquisition timestamps. With incomplete timestamps,
a consistent declared interval can be used if the known timestamp gaps
agree. Filenames, filesystem times and per-file relative plane offsets
supply no elapsed timeline. ImageJ `finterval` describes the acquisition
interval. ImageJ `fps` controls playback.

`cST.calibration["elapsed_times_s"]` is relative to the first processed
observation for both recorded and manual times. For example, observation
times `[5, 35, 95, 125]` produce `[0, 30, 90, 120]` seconds. Changing the
origin preserves the gaps. The calibration retains one effective frame
interval or elapsed-time vector. Both are `None` when timing is unknown.

`cST.calibration` is the authoritative experiment calibration. The tracker
resolves it during source header inspection. Batch loading reads pixels
without reinterpreting calibration. `tif_reader_5D()` returns pixels and
normalized source calibration for a standalone TIFF. `read_split_times()`
returns the requested pixel or raster array.

Use `voxel_size` for the one ZYX spatial representation and `pixel_size` for
its lateral YX dimensions. Cell centers retain ZXY indices. Physical
lateral distances multiply X by the X pixel size and Y by the Y pixel
size. For example, with `[1.5, 0.30, 0.20]` µm, four pixels represent
0.80 µm along X and 1.20 µm along Y. Unknown or inapplicable Z is `None`.
TIFF metadata retains its format-specific field names.

Calibration metadata uses fixed canonical units in its keys, such as
`voxel_size_um` for micrometres and `time_interval_s` for seconds. Algorithm
settings supporting more than one unit use a numeric value and a matching
`_units` setting. A calculated quantity without a numerical threshold may
use a units setting alone. Physical units are the default for biologically
meaningful settings. Possible future examples are `sigma=0.5` with `sigma_units="um"`
and `min_area=50` with `min_area_units="um2"`. These examples describe the
convention for future parameters.

Native-grid segmentation and manual drawing work on native image pixels
and planes. For 2D-to-3D concatenation, `distance_th=3.0` and
`distance_th_units="um"` restore the historical 3 µm threshold.
Objects on adjacent Z planes are candidates when their lateral centroid
distance is strictly less than the threshold. The calculation scales X
and Y independently using their pixel sizes from the experiment calibration
and uses the same units to rank candidates. Z determines which planes are
adjacent. Its spacing does not enter the calculation.

Physical concatenation across multiple planes requires known X and Y pixel
sizes. Supply missing values via `calibration["voxel_size_um"]` in ZYX
order or explicitly select `distance_th_units="px"`. Direct 3D segmentation,
single-plane segmentation, and workflows with concatenation disabled need
no calibration for concatenation.

Set cross-Z options in `concatenation3D_args`, including separately for each
named 2D segmentation source. `do_3Dconcatenation`, `relative_overlap` and
`use_full_matrix_to_compute_overlap` accept Boolean values when active. With
centroid or hybrid Hungarian association enabled, `distance_th` must be
finite and positive in `"px"` or `"um"`.
`z_neighborhood`, `near_th_cellbarriers` and `min_cell_planes` accept
nonnegative integers in section or plane counts. Zero disables the overlap
band, proximity-based merging of candidate valleys and minimum-plane
filtering, respectively. `overlap_gradient_th` accepts any finite real value.
Signed intensity profiles can require values outside [0, 1]. Numeric options
exclude Boolean values.

`association_method="centroid"` selects centroid association.
`centroid_method="weighted"` is the default and uses native intensities from
the analysis channel. Choose `centroid_method="geometric"` to use the
arithmetic mean of the native mask pixel coordinates. Both choices use the
same lateral calibration, distance cutoff, and assignment rules. These
choices set the centers used to link neighboring sections.
`segmentation_args["compute_center_method"]` separately controls the centers
calculated for the resulting cells. Valley correction uses the native
intensity × overlap profile with either centroid choice.

Choose `association_method="reciprocal_overlap"` to link projected native XY
masks across consecutive Z planes. Set an explicit `overlap_threshold` in
[0, 1]. `overlap_metric="iou"` (the default) divides the intersection by the
union. `overlap_metric="relative"` divides the intersection by the smaller
section area. qlivecell only links positive intersections at or above the
threshold when both sections uniquely prefer each other. An exact tie leaves
the competing link unresolved. A missing plane breaks the association. This
method uses native pixel ownership and does not require lateral calibration,
`distance_th`, `distance_th_units` or `centroid_method`.

`overlap_metric` controls association and reassociation. The separate
`relative_overlap` setting still controls the valley-correction profile.
With valley correction enabled, barrier-section removal and final
minimum-plane filtering use the same workflow as with centroid association.

```python
concatenation3D_args = {
    "association_method": "reciprocal_overlap",
    "overlap_metric": "iou",
    "overlap_threshold": 0.35,
    "correction_method": None,
}
```

[See both metrics on the same tissue](examples/concatenation3D/association/reciprocal_overlap.ipynb).
The illustrated threshold is specific to the example.

Choose `association_method="hybrid_hungarian"` for joint one-to-one assignment
between consecutive planes. The candidate score combines projected Dice
with a distance score that decreases from 1 at coincidence to 0 at
`distance_th`. Its defaults are geometric centroids, `distance_th=5.0` µm,
`hybrid_distance_weight=0.5` and `hybrid_score_threshold=0.25`. Set
`centroid_method="weighted"` to use native fluorescence in the centroid
calculation. Distances use calibrated lateral spacing with
`distance_th_units="um"`, or native pixel units with `"px"`.

The distance must be strictly below `distance_th` and the score strictly
above `hybrid_score_threshold`. Both hybrid parameters accept values in
[0, 1]. Weight 0 uses only Dice within the same distance gate, while weight
1 uses only the distance score. Assignment maximizes the sum of margins
above the score cutoff. Sections can remain unmatched, including when two
eligible choices conflict. Fixed input order and SciPy determine the
choice among exactly equal optima. An empty plane ends the links from the
preceding plane. The matching itself preserves section masks.

```python
concatenation3D_args = {
    "association_method": "hybrid_hungarian",
    "centroid_method": "geometric",
    "distance_th": 5.0,
    "distance_th_units": "um",
    "hybrid_distance_weight": 0.5,
    "hybrid_score_threshold": 0.25,
    "correction_method": "valley",
    "correction_passes": 2,
}
```

[See hybrid scoring and assignment on a teaching example](examples/concatenation3D/association/hybrid_hungarian.ipynb).
Dice is the hybrid overlap term. The reciprocal-association `overlap_metric`
and the valley-correction `relative_overlap` setting control their own paths.

`correction_method="valley"` is the default. Set `correction_passes` to a
positive integer to choose how many times qlivecell associates sections and
then detects and removes sections at possible axial mergers. The default is
`correction_passes=2`. qlivecell runs the requested passes even if a pass
removes no sections. It then associates the surviving sections one last time
and applies `min_cell_planes`. Additional passes may leave the result
unchanged or remove genuine foreground at a narrow or dim part of a cell.
To keep the centroid-based links and skip valley correction, set
`correction_method=None`:

```python
concatenation3D_args = {
    "distance_th_units": "px",
    "distance_th": 3.0,
    "centroid_method": "geometric",
    "correction_method": None,
    "min_cell_planes": 2,
}
```

With this configuration qlivecell associates sections once and still filters
groups occupying fewer than two planes. With `correction_method=None`,
qlivecell validates the selected association method and its active settings,
and `min_cell_planes`.
It ignores `correction_passes`, `barrier_section_policy` and the other valley settings until correction is enabled.

With valley correction active, `barrier_section_policy="remove"` is the
existing default. Set `barrier_section_policy="closest"` to consider restoring
whole removed sections after the final association. Both original adjacent
sections must survive and have different final identities. The closer one
is determined by geometric centroid distance on the acquired native grid,
using calibrated Y and X pixel sizes in µm even when association uses `"px"`
or reciprocal overlap. Ties, occupied receiving planes and competing
restorations stay removed. qlivecell does not reassociate after restoration.
Restored sections count towards `min_cell_planes`. A whole section can include
foreground from the other cell, as the [valley correction notebook](examples/concatenation3D/correction/valley_correction.ipynb)
illustrates. Use the existing `calibration["voxel_size_um"]` setting if native
lateral calibration is absent from the acquisition.
With `do_3Dconcatenation=False`, qlivecell validates the enable flag and
option names and ignores the remaining values. Unknown names are rejected
for all 2D cross-Z configurations. Direct 3D methods retain the volumetric
identities returned by their backend.

[Run the synthetic centroid comparison](examples/segmentation/compare_z_centroids.py)
to see how shifting fluorescence changes the linked identities and how valley
correction can remove a dim section with geometric centroids.

[Open the visual cross-Z notebooks](examples/concatenation3D/README.md) for native
centroids, calibrated candidate links, valley profiles, and section removal.

To link external plane-local masks for one observation, import
`associate_z_sections` from `qlivecell`. Pass a native ZYX integer raster
with zero background and the same `concatenation3D_args` described above.
Pass the aligned native analysis image for weighted centroids or valley
correction, and `voxel_size_um` in ZYX order when physical calibration is
needed. The result is a native uint16 raster. Set `return_report=True` to
also get counts and per-plane external-to-stored ID mappings after correction
and filtering. Removed sections map to zero. See the
[external sections notebook](examples/concatenation3D/associate_external_sections.ipynb).

Configure [isotropization](examples/preprocessing/README.md#isotropization)
as the final operation in `preprocessing_args`. Specify a physical
`target_spacing_um` and supply native calibration for the selected axes.
Use plane scope for YX and volume scope for direct 3D inference on ZYX.

Greedy tracking defaults to the historical physical thresholds of
`distance_th=7.5` and `z_th=2.0`, with `distance_th_units="um"` and
`z_th_units="um"`. In physical mode, lateral displacement scales X and
Y with their respective pixel sizes from the experiment calibration.
The lateral distance must be strictly below its finite, positive threshold.
The separate axial comparison scales the difference in representative
plane indices by Z spacing and accepts equality. The axial threshold
must be finite and nonnegative. Zero measures a same-plane limit.
Single-plane tracking ignores axial settings and needs no Z spacing.

Supply missing physical calibration through `calibration["voxel_size_um"]`
in ZYX order. Select `distance_th_units="px"` for native lateral distances
or `z_th_units="planes"` for an axial limit in whole planes. Lateral and
axial units can be selected independently. A physical criterion with missing
calibration raises an error.

Greedy tracking accepts mutual nearest neighbours. An axial displacement
above the limit substitutes a finite distance of 100, which can still
pass the lateral check when the lateral threshold is greater than 100.
The matcher makes a single pass and can fail on empty observations.

Hungarian tracking uses `distance_units="um"` by default for its lateral
centroid displacement cost. Set `distance_units="px"` for native lateral
distances. The independent axial comparison defaults to `z_th=2.0` and
`z_th_units="um"`. Set `z_th_units="planes"` to specify a whole-plane limit.
The axial threshold must be finite and nonnegative. It accepts equality,
and zero measures a same-plane limit. A single-plane image needs no Z
spacing. An active physical distance cost requires X and Y pixel sizes
and, for multi-plane data with a physical axial threshold, Z spacing.
Supply missing sizes via `calibration["voxel_size_um"]` or explicitly
select native units for the corresponding axis.

Hungarian uses lateral displacement as a cost term without a lateral
cutoff. Exceeding the axial threshold replaces the distance cost term's
displacement with the finite value 100 before weighting. Munkres can
still select that pair. When the distance term is omitted or has zero
weight, the axial comparison and all spatial calibration for this term
are unnecessary. Shape and size terms continue to use native geometry.

The current `volume` cost is the absolute difference in pixel counts on
the representative planes. The `shape` cost is directed Hausdorff distance
between native outlines. Combining these terms with the lateral distance
mixes numerical scales. For example, with distance and size weights of
0.6 and 0.2, candidates displaced by one and three pixels with pixel-count
differences of three and zero have native costs of 1.20 and 1.80. At
0.20 µm/pixel, their costs become 0.72 and 0.36. The preferred association
changes even though the displacement ranking agrees. Cost weights and
`distance_units` will be reviewed in M4 as part of displacement eligibility
and composite cost design.

Acquisition timing is configured through `calibration`, replacing
`tracking_args["time_step"]`. The GUI shows elapsed seconds from the
dense global frame index and displays a frame counter when timing is
unknown. Correction views use native display indices. The lineage
viewer uses physical spatial scales where sufficient calibration is
available and labels native dimensions explicitly otherwise. Napari
display transforms remain M8 and M11 work.

### Reopening calibrated results

Run `cellSegTrack(images, results)` followed by `cST.load()` to reopen
an experiment with its original calibration. Reuse the image input
settings that define the saved source association. Batch size, overlap
and display settings can change.

`metadata.json` stores the effective calibration and the manual choices used
to resolve it. For example, a manual X spacing and interval can produce
this record when the TIFF supplies Y spacing but lacks Z spacing.

```json
{
  "calibration": {
    "voxel_size_um": [null, 0.30, 0.20],
    "time_interval_s": 300,
    "elapsed_times_s": null
  },
  "manual_calibration": {
    "voxel_size_um": [null, null, 0.20],
    "time_interval_s": 300
  }
}
```

`manual_calibration` is empty for metadata-only calibration. It preserves
supplied axes, the chosen timing representation with elapsed times relative
to the first observation, and `override_metadata: true` when requested.
qlivecell uses those choices to resolve current TIFF declarations, checks
the result against the saved effective calibration, and restores the
saved values. Source declarations are read from the TIFF headers.

You can explicitly supply calibration when reopening as a compatibility
check. Omitted values and `None` axes leave the saved choices in place.
`override_metadata` cannot change either the restored override policy or
the effective calibration. Use a separate results directory to process
with different calibration. Equivalent normalized spatial values are
accepted within the TIFF comparison precision. Equivalent regular and
explicit timelines are accepted when there are at least two observations.
A single elapsed time of zero conveys no time interval. Unknown values
remain distinct from known physical quantities.

Changes in source declarations are detected when they affect the
calibration resolved with the original choices or conflict with those
choices. A change masked by an original override cannot be identified
from the saved calibration. No source declaration history is stored.
Malformed calibration, obsolete fields and older results without both
records are rejected before saved rasters are loaded.

The OME-TIFF splitter writes each known physical dimension independently
from the source header. Reopening resolves experiment calibration separately.
The OME-TIFF label exporter writes each known physical dimension from the
effective experiment calibration.

### Input dtype and intensity range

Supply these settings in `batch_args` when constructing a tracker. The same
keyword arguments apply to `read_split_times()` and
`separate_times_hyperstack()`. Reuse the same settings when reopening the
original TIFFs. Use the defaults to open TIFFs that were already converted.

```python
# Preserve original pixels and dtype (the default)
batch_args = {"dtype": None, "intensity_range": None}

# Map the full uint16 range (0–65535) to uint8
batch_args = {"dtype": "uint8"}

# Map a 12-bit acquisition stored as uint16 to uint8
batch_args = {"dtype": "uint8", "intensity_range": (0, 4095)}

# Map floating-point images with known bounds to uint16
batch_args = {"dtype": "uint16", "intensity_range": (-0.5, 1.5)}
```

Conversion targets are `uint8` and `uint16`. A target dtype alone uses the
full source dtype range, from zero to `np.iinfo(source_dtype).max`. This
works with `uint8`, `uint16` and `uint32` sources. If the source and target
dtypes match, this setting preserves the original pixels. Automatic scaling
uses the storage dtype even when the observed image occupies only a small
part of its range.

A finite, increasing `intensity_range` overrides the source range, including
when the source and target have the same dtype. Signed integers up to 32 bits
and `float32` and `float64` sources require explicit bounds. Unsigned integers
up to 32 bits also support explicit bounds. The transformation clips to the
specified interval, scales to the full target range using float64 arithmetic,
and rounds to the nearest integer with ties to even. Values extremely close
to a rounding boundary can be affected by float64 arithmetic. The same
transformation applies across channels, time points, batches and input layouts.

Clipping and rounding can lose information when the target range or resolution
cannot represent the source intensities. Increasing bit depth cannot recover
information already lost. Conversion can affect segmentation, tracking and
intensity-weighted centers. Display contrast changes only the rendered image.

A smaller target reduces resident hyperstack memory and uncompressed split
TIFF storage. A single movie TIFF still decodes in full at its original dtype.
Directory loading converts selected frames into the destination hyperstack,
and splitting reuses an output frame buffer.

The splitter writes one OME-TIFF per observation, for example `0.ome.tif`.
The default folder name removes the final TIFF suffix from the source
filename, so `movie.ome.tif` writes to `movie.ome/`. Output preserves
the source's known physical sizes and OME channel names.
Native output supports `uint8`, `uint16`, `uint32`, `int8`, `int16`,
`int32`, `float32` and `float64`. Other output dtypes are rejected
before decoding.

### Acquisition timing in split datasets

Use `separate_times_hyperstack()` to split a movie, then select the resulting
folder as the image input for `cellSegTrack`. Qlivecell reads the source timing
automatically. For example, a 300-second nominal interval is written as OME
`TimeIncrement` and recovered from the TIFF headers. Recorded plane times
use OME `DeltaT` on their original Z plane and channel. Each split file has
a local time index of zero.

A timezone-qualified acquisition date can anchor recorded times when the
first observation has `DeltaT=0` and the derived dates represent every
time exactly. When independent TIFFs cannot recover the timeline, the
splitter writes `qlivecell_dataset.json` alongside them. This can happen
for both regularly spaced and irregular recorded observations. This manifest
records three frames at 0, 300 and 610 seconds.

```json
{
  "image_files": ["0.ome.tif", "1.ome.tif", "2.ome.tif"],
  "elapsed_times_s": [0, 300, 610]
}
```

Keep the manifest with the TIFFs. To move the experiment to another
computer or folder, copy the complete split folder and keep the filenames.
The manifest uses relative names in numeric observation order. Qlivecell
checks those names and all times before decoding images. A damaged or
incompatible manifest raises an error. If the manifest is missing, the
folder can look like an ordinary TIFF directory and only its header timing
can be recovered.

Complete and partial reliable TIFF dates must agree with the manifest
where they overlap. Recorded times take precedence over a nominal cadence.
For a new experiment, an explicit manual timing override follows the usual
`override_metadata=True` rules once the source metadata is consistent.
Previously processed results still require compatible calibration. The
manifest describes input images. The separate results `metadata.json` records
the experiment's effective calibration.

### TIFF writing and export

Use `tifffile.imwrite()` for general-purpose TIFF writing. qlivecell provides
`separate_times_hyperstack()` to split microscopy movies into time points,
`save_4Dstack_labels()` to export segmentation and tracking labels as TIFF,
and `generate_set()` to export training crops. `render_cells_to_tiff()` writes
synthetic cell volumes.

OME-TIFF is the scientific output format for split observations, label exports
and synthetic datasets. OME-Zarr is a future option for large datasets. The planned large-dataset guide will cover format selection, batch
sizes, memory, chunking and network storage.

### Exporting segmentation and tracking labels

Import the existing export function from `qlivecell.qlivecell`. Supply the
complete set of cells you want to rasterize, with times expressed as zero-based
global observation positions in the experiment. For a fully loaded experiment,
the call below saves `labels.ome.tif` in the output directory.

```python
from qlivecell.qlivecell import save_4Dstack_labels

save_4Dstack_labels(output_directory, "labels", cST.jitcells, cST.metadata)
```

The exporter places the supplied masks on the full experiment grid from
`cST.metadata`. Observations with no supplied cells remain background. In batch
mode, `cST.jitcells` holds the current batch and uses batch-local times.
Exporting that list with full-experiment metadata would place those cells
at the corresponding early positions. Use the example only when the loaded
cells cover the experiment, or provide cells already expressed in global
positions. Export does not load other batches. Source filename numbers are
separate from global observation positions.

The output has native TZYX dimensions and unsigned 16-bit labels. Zero is
background. Each cell's value is its tracking label plus one. The export
includes known effective physical sizes and observation timing, including any
approved manual calibration. Nominal intervals use OME `TimeIncrement`.
Recorded times use OME `DeltaT` on Z=0, C=0 of each observation.

Choose a new filename stem in an existing output directory. Existing files
are protected from overwrite. The export allocates one dense label raster
requiring `2 × T × Z × Y × X` bytes in addition to the cell objects already in
memory. The writer automatically selects BigTIFF for sufficiently large
uncompressed outputs. Multi-gigabyte interoperability remains to be verified.

Use qlivecell, tifffile or Bio-Formats for numeric data. In Fiji, use the
Bio-Formats Importer for OME axes and spacing. Read the OME metadata for exact
irregular times, since Fiji's display can show a single average interval.
TIFF export is for interchange. Qlivecell continues to use its NPY
rasters and `metadata.json` for reopening and editing experiments.

## Examples

- **2D time lapse** · [Generate images](examples/artifitial_data/generate_2D_agent_based_data.py) · [Segment, track and curate](examples/artifitial_data/segmentation_tracking_2D.py)
- **3D time lapse** · [Generate volumes](examples/artifitial_data/generate_3D_agent_based_data.py) · [Segment, track and curate](examples/artifitial_data/segmentation_tracking_3D.py)
- **Single-plane segmentation** · [Cellpose-SAM v2 notebook](examples/segmentation/cellpose2D.ipynb) · [StarDist fluorescent nuclei notebook](examples/segmentation/stardist2D.ipynb) · [Custom 2D notebook](examples/segmentation/custom2D.ipynb) · [Omnipose 2D notebook](examples/segmentation/omnipose2D.ipynb)
- **3D semantic output selection** · [CellSeg3D WNet3D notebook](examples/segmentation/cellseg3D_WNet.ipynb)
- **3D membrane compartments** · [PanSeg 3D notebook](examples/segmentation/panseg3D.ipynb)
- **CytoNucs nested structure prediction** · [2D fluorescence notebook](examples/segmentation/cytonucs2D.ipynb) · [Native 3D notebook](examples/segmentation/cytonucs3D.ipynb) · [Guide](examples/segmentation/CYTONUCS.md)
- **Exact instance overlaps** · [Executable example](examples/segmentation/instance_overlaps.py) · [Numerical API](examples/segmentation/README.md#exact-instance-overlaps)
- **Cellpose-DINO** · [Segment and track](examples/segmentation/cellposeDINO.ipynb) · [Compare four checkpoints](examples/segmentation/cellpose_comparison.ipynb)
- **Labelled teaching dataset** · [Generate the challenging 2D series](examples/artifitial_data/generate_challenging_2D_agent_based_data.py)

The tracking scripts use Cellpose-SAM v2. The 3D script segments planes and
concatenates sections across Z. Reuse an existing TIFF series or run the
matching generator in a directory without TIFFs, then point the example
at that directory. Use a separate results directory for a fresh tracking run.

| Preprocessing operation | Scientific purpose | Example notebook |
|---|---|---|
| StarDist normalization | Percentile-based intensity scaling | [stardist_normalizer.ipynb](examples/preprocessing/stardist_normalizer.ipynb) |
| Min-max normalization | Scaling by observed intensity extrema | [minmax_normalizer.ipynb](examples/preprocessing/minmax_normalizer.ipynb) |
| Z-score normalization | Centering and standardization by population moments | [zscore_normalizer.ipynb](examples/preprocessing/zscore_normalizer.ipynb) |
| Robust Z-score normalization | Median centering and MAD-based scaling | [robust_zscore_normalizer.ipynb](examples/preprocessing/robust_zscore_normalizer.ipynb) |
| Local percentile normalization | Interpolated contextual intensity bounds | [local_percentile_normalizer.ipynb](examples/preprocessing/local_percentile_normalizer.ipynb) |
| Histogram matching | Empirical distribution mapping onto a reference | [histogram_matching.ipynb](examples/preprocessing/histogram_matching.ipynb) |
| CLAHE | Local contrast enhancement using clipped tile histograms | [clahe.ipynb](examples/preprocessing/clahe.ipynb) |
| Gamma correction | Power-law intensity redistribution | [gamma_correction.ipynb](examples/preprocessing/gamma_correction.ipynb) |
| Sigmoid correction | Contrast adjustment around a selected intensity | [sigmoid_correction.ipynb](examples/preprocessing/sigmoid_correction.ipynb) |
| Intensity inversion | Bright–dark reversal between known intensity bounds | [intensity_inversion.ipynb](examples/preprocessing/intensity_inversion.ipynb) |
| Dtype-range conversion | Fixed integer dtype scaling to float32 | [dtype_range_to_float32.ipynb](examples/preprocessing/dtype_range_to_float32.ipynb) |
| Fixed intensity gain | Scalar multiplication in the working precision | [intensity_gain.ipynb](examples/preprocessing/intensity_gain.ipynb) |
| Fixed-range intensity clipping | Explicit endpoints without intensity rescaling | [intensity_clip.ipynb](examples/preprocessing/intensity_clip.ipynb) |
| Gaussian | Spatial smoothing of high-frequency noise | [gaussian.ipynb](examples/preprocessing/gaussian.ipynb) |
| Median | Removal of impulsive intensity outliers | [median.ipynb](examples/preprocessing/median.ipynb) |
| Anscombe transformation | Approximate Poisson variance stabilization | [anscombe_transform.ipynb](examples/preprocessing/anscombe_transform.ipynb) |
| Rolling ball | Diffuse additive background subtraction | [rolling_ball.ipynb](examples/preprocessing/rolling_ball.ipynb) |
| Gaussian background | Low-frequency additive background subtraction | [gaussian_background.ipynb](examples/preprocessing/gaussian_background.ipynb) |
| White top-hat | Morphological subtraction of broad bright structures | [white_tophat.ipynb](examples/preprocessing/white_tophat.ipynb) |
| Black top-hat | Enhancement of dark structures by morphological closing | [black_tophat.ipynb](examples/preprocessing/black_tophat.ipynb) |
| Unsharp masking | Edge contrast from a weighted Gaussian residual | [unsharp_mask.ipynb](examples/preprocessing/unsharp_mask.ipynb) |
| Difference of Gaussians | Signed contrast within a chosen spatial band | [difference_of_gaussians.ipynb](examples/preprocessing/difference_of_gaussians.ipynb) |
| Flat-field correction | Matched uniform-field and dark calibration | [flat_field_correction.ipynb](examples/preprocessing/flat_field_correction.ipynb) |
| Multiplicative illumination correction | Division by a measured spatial gain | [multiplicative_illumination.ipynb](examples/preprocessing/multiplicative_illumination.ipynb) |
| Depth-dependent attenuation correction | Division by calibrated axial transmission | [depth_attenuation.ipynb](examples/preprocessing/depth_attenuation.ipynb) |
| Photobleaching correction | Compensation using a measured temporal retention curve | [photobleaching_correction.ipynb](examples/preprocessing/photobleaching_correction.ipynb) |
| Stripe removal | Correction of additive axis-aligned scan offsets | [stripe_removal.ipynb](examples/preprocessing/stripe_removal.ipynb) |
| Deconvolution | Richardson–Lucy restoration with a calibrated PSF | [deconvolution.ipynb](examples/preprocessing/deconvolution.ipynb) |
| Channel combinations | Weighted sum into one model input channel | [channel_combination.ipynb](examples/preprocessing/channel_combination.ipynb) |
| Spectral unmixing | Calibrated linear separation of fluorophore contributions | [spectral_unmixing.ipynb](examples/preprocessing/spectral_unmixing.ipynb) |
| Spatial resampling | Explicit interpolation grid with native-grid label reconstruction | [spatial_resampling.ipynb](examples/preprocessing/spatial_resampling.ipynb) |
| Isotropization | Explicit isotropic spacing for anisotropic model inputs | [isotropization.ipynb](examples/preprocessing/isotropization.ipynb) |

Launch JupyterLab or Jupyter Notebook from the repository root. Open a notebook
with a Python kernel that has the current qlivecell checkout, IPython,
ipykernel, and Matplotlib. The fixed-intensity notebooks use model-free
Sobel2D on synthetic data. The learned-model comparisons use both the
`cellpose` and `stardist` extras, with the
[`cpsam_v2` checkpoint](https://cellpose.readthedocs.io/en/latest/models.html)
and the [`2D_versatile_fluo` checkpoint](https://github.com/stardist/stardist#pretrained-models-for-2d).
The isotropization notebook uses direct 3D Cellpose.
See [Installation](#installation) for the TensorFlow runtime.
Select **Restart Kernel and Run All**. The StarDist comparisons use the CPU
by default. Set Cellpose's `use_gpu=False` for CPU inference.
The [preprocessing guide](examples/preprocessing/README.md#notebook-index)
describes the local checkpoint path and intensity preparation.

The original `AGM_2Dexample` series remains the input for the 2D tracking
and curation script. To create the separate teaching series, run
`python examples/artifitial_data/generate_challenging_2D_agent_based_data.py`
from the repository root with the qlivecell environment active. It writes
six 400 × 400 frames to `examples/artifitial_data/data/AGM_2Dexample_challenging`.
The generator requires a fresh destination. Simulator seed 2026 and
fluorescence seed 2027 control the agent geometry and unequal cell brightness,
respectively. The accompanying `dataset.json` records the parameters.

The challenging-data notebooks use frame 5 or frame 4. They read the original counts,
geometric labels and a separate overlap mask. Labels describe fluorescent
disk membership before optical blur. The evaluation omits shared pixels
and matches instances one to one at IoU ≥ 0.50. The TIFFs use native pixels
and have no physical or temporal calibration. The preprocessing notebooks add
editable, reproducible degradations such as readout noise, impulse defects,
intensity rescaling or additive background. They compare three parameter
settings and report the effects on intensities and segmentation separately.
Choose settings for your own feature sizes, sampling and intensity scale.
The min-max notebook uses frame 608 from the original `AGM_2Dexample`
series. It compares scaling methods and agreement with the clean-image
prediction because that frame has no matching reference masks.

---

## Documentation

A full, stable API reference is currently under active development.

In the meantime, users are encouraged to refer to the `examples/` folder, which contains
fully working and well-annotated scripts illustrating all major workflows
(segmentation, tracking, curation, and embryo segmentation).
These examples should be considered the primary usage guide for the current release.

### Future configuration

Python parameter dictionaries, JSON files and the napari interface will feed
one internal configuration dictionary with logical parameter groups,
centralized defaults and shared validation. The effective serializable
configuration will be saved alongside experiment results. Runtime objects
such as initialized segmentation models will be kept separate. Configuration
dataclasses are currently unnecessary.

`axes`, `dtype` (`None`, `"uint8"` or `"uint16"`) and `intensity_range`
(`None` or `(low, high)`) belong to input configuration and are exposed
through `batch_args` until the M10 public configuration redesign. The source
record stores the effective image interpretation used for reopening checks.
M10 will handle saving and restoring the complete analysis configuration.

### M3 segmentation roadmap

#### 3D concatenation

A synthetic collision during greedy reassignment produces duplicate labels
on one plane (`[[0], [1, 0, 1]]`). M3 will investigate that defect and review
two other observed behaviors. Objects with zero overlap can be associated
when they pass the lateral distance gate. The barrier pass can remove an
intermediate section. These behaviors warrant review of the intended criteria.


#### Image preprocessing

Preprocessing is optional and applies only to segmentation. Users explicitly
request it. Original microscopy files and the loaded reference hyperstack are
read-only inputs to preprocessing. Process the smallest image volume required
by the operation and segmentation model, then discard the preprocessed images
after segmentation. When preprocessing is disabled, use the reference images
directly wherever possible to avoid unnecessary copies.

Reconstruct segmentation masks in native spatial geometry. Tracking,
intensity-weighted centers, visualization, and manual corrections use the
reference hyperstack. Reopening uses the saved masks and reference images
without regenerating preprocessed images.

The preprocessing milestone includes 34 available operations, including native-grid
intensity corrections, spatial resampling, and isotropization. The
[preprocessing catalogue](examples/preprocessing/README.md) records limitations
and future operations. M10 will address persistence of operation parameters
and execution order.

### M4 tracking roadmap

- Compare representative-plane and volumetric centroid definitions, and
  geometric and intensity-weighted centers. Review `compute_center_method`
  before adding settings for center calculation.
- Use consistent physical-first parameters and independent lateral and axial
  displacement criteria across tracking algorithms. Enforce eligibility
  separately from assignment costs. Review `distance_units`, greedy matching,
  Hungarian assignment, unmatched cells, and empty observations.
- Rename the current `volume` cost to representative-plane area. Investigate
  true volumetric size as a separate cost, review shape comparison, and
  normalize composite costs.
- Investigate gap-aware and elapsed-time-aware tracking.
- Evaluate btrack, TrackMate LAP and Kalman approaches, Ultrack, and Trackpy
  early. Check compatibility with sparse masks, native geometry, batching,
  cell identities, annotations, and manual correction. Compare scientific
  accuracy, runtime, and memory use.

### Temporal input roadmap

- **M2.4** establishes ordered source paths and original observation mapping,
  validates source compatibility, decouples result filenames from input names,
  and checks the recorded source association on reopening. Future temporal
  selection can extend the ordered association to record selected observations.
- **M2.5** investigates actual acquisition times, separates elapsed time from
  internal frame positions, and prepares calibration for nonconsecutive
  observations.
- **M4** investigates tracking across missing acquisitions, including
  elapsed-time displacement constraints, permitted gap lengths, and uncertainty.
  Missing acquisitions differ from valid frames with missing detections.
  Segmentation masks and biological observations must come from real observations.
- **M5** considers recovery and workflows for excluding corrupted or unusable
  observations, including files with incompatible headers or unreadable pixel
  payloads.
- **M7** will review overlap-only terminal batches, observed in 7,110 of the
  13,950 configurations tested for M2.4.3.1. For nonempty experiments, evaluate
  `max(1, 1 + ceil((total_times - batch_size) / stride))`, where
  `stride = batch_size - batch_overlap`. Verify navigation, overlap handling,
  cache management, manual corrections, deferred propagation and persistence
  before changing established batch schedules.
- **M8 and M11** provide visualization of acquisition gaps and allow users to
  identify and explicitly exclude unusable observations. M8 also reviews
  `printfancy`, logging, warnings and progress reporting.
- **M9** may investigate linked multifile OME-TIFF as a separate input
  layout, including how to verify that all referenced observations exist.
- **M10** defines explicit temporal selection, subsampling, and exclusion in
  the public API and integrates temporal input settings into the universal
  configuration dictionary. It will also incorporate the `calibration`
  dictionary.
- **M11** will provide graphical configuration for the analysis settings.

Dense internal indices cover processed observations only. For example, valid
acquisition indices 0, 1, 3, 4 and 6 could map to internal positions 0 through
4 while retaining the original association. Future options such as
`exclude_times` and `allow_missing_times` are illustrative.
