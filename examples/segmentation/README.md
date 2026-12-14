# Cellpose dependency profiles

The [segmentation guide](../../README.md#cellpose-segmentation) explains qlivecell’s Cellpose methods. The [DINO tracking example](cellposeDINO.ipynb) and [four-checkpoint comparison](cellpose_comparison.ipynb) use Cellpose 4. Keep Cellpose 3 and Cellpose 4 in separate Python environments because they use the same `cellpose` distribution. The qlivecell extras are `cellpose3` and `cellpose`, respectively. Install DINOv3 separately for the DINO checkpoints.

## Tested configurations

The table summarizes the validated Linux profiles. All three used CPython 3.11.18, PyTorch 2.8.0 with the CUDA 12.8 wheel and TorchVision 0.23.0 with the matching CUDA wheel. These are key pins from the tested configurations.

| Profile | Cellpose | NumPy | SciPy | DINO-specific pins |
| --- | --- | --- | --- | --- |
| Recommended Cellpose 4 | 4.2.1.1 | 1.26.4 | 1.15.3 | Pinned DINOv3 0.0.1 and OmegaConf 2.4.0 |
| Tested Cellpose 4 with NumPy 2 | 4.2.1.1 | 2.3.5 | 1.16.3 | Pinned DINOv3 0.0.1 and OmegaConf 2.3.0 |
| Legacy Cellpose 3 | 3.1.1.2 | 1.26.4 | 1.15.3 | `cyto3` does not use DINOv3. Cellpose 3.1.1.2 requires NumPy below 2.1. |

## DINOv3 and pretrained checkpoints

Use DINOv3 source revision `6876159a11b4df116f30f667f8c9888617df0751`, which requires Python 3.11 or newer. Its dependencies include PyTorch, TorchVision, TorchMetrics, OmegaConf, ftfy, regex, scikit-learn, submitit and termcolor. [Pinned DINOv3 source](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) · [DINOv3 licence](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)

Cellpose 4.2.1.1 supports `cpsam`, `cpsam_v2`, `cpdino` and `cpdino-vitb`. Pass the registered name or the local weight file to `pretrained_model`. Cellpose downloads a named checkpoint if it is missing. For offline use, set `CELLPOSE_LOCAL_MODELS_PATH` before importing Cellpose and place the downloaded weights there with their registered filenames. Inspect `model.pretrained_model` to verify the selected checkpoint. The Cellpose DINO path initializes the encoder without pretrained weights and loads the Cellpose checkpoint, so it needs no separate Meta checkpoint. [Cellpose checkpoint registry](https://huggingface.co/mouseland/cellpose-sam/tree/main)

Use `gpu=False` for CPU inference. For CUDA, verify `torch.cuda.is_available()` and confirm the selected `model.device`. The CUDA validation used an NVIDIA RTX 3060 with driver 580.196.11. The tested mixed-device configuration used Cellpose on CUDA and StarDist on CPU. To reproduce that device assignment, hide GPU devices from TensorFlow before it initializes them while leaving CUDA visible to PyTorch.

## micro-SAM dependency profile

The [micro-SAM example](microsam2D.ipynb) uses a separate Linux Python 3.11.18 environment. The validated single-owner profile used micro-SAM 2.0.2 with `sam2==1.1.0`, `segment-anything-py==1.0.1`, NumPy 2.3.5, SciPy 1.16.3, PyTorch 2.8.0 and TorchVision 0.23.0 with matching CUDA 12.8 wheels, `torch-em==0.11.1` and Zarr 3.1.6. The same profile was used for CPU execution. These are key pins from the tested environment. [micro-SAM 2.0.2 package](https://pypi.org/project/micro-sam/2.0.2/) · [Upstream installation instructions](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html#installation)

Keep the Cellpose profiles above separate. Cellpose and micro-SAM require different distributions that both own the `segment_anything` Python namespace. A successful dependency resolver check alone does not establish that the combination imports the intended code.

Load `hvit_t_cells` through the upstream `get_predictor_and_segmenter` factory. AIS and APG require its matching UniSAM2 decoder. AMG uses the SAM2 predictor alone. The factory can obtain missing weights. For offline execution, populate the micro-SAM model cache first and use `MICROSAM_CACHEDIR` to select that cache before importing micro-SAM. Keep the upstream registered filenames for the model and decoder. The validated profile uses a normal workstation process with local socket writes available for Zarr. [Upstream automatic segmentation API](https://computational-cell-analytics.github.io/micro-sam/micro_sam.html)

Use `device="cpu"` for CPU inference. SAM2 1.1.0 can still allocate a positional-encoding cache on a visible GPU during model initialization. To avoid GPU allocation for a CPU-only session, launch Python or Jupyter with `CUDA_VISIBLE_DEVICES=-1` set before startup. The CUDA validation used an NVIDIA RTX 3060 with driver 580.196.11. CPU and CUDA can return different boundaries and instance counts because micro-SAM uses device-specific inference precision. The notebook compares AIS, AMG and APG on one synthetic movie. Its results describe those observations and settings.

The [volumetric AIS example](microsam3D.ipynb) uses the same profile to track synthetic fluorescent instances, compare voxel and physical smoothing, and demonstrate explicit volumetric blocks.

## CellSeg3D dependency profile

The [CellSeg3D volumetric example](cellseg3D.ipynb) was validated with
`napari-cellseg3d==0.2.6`, `monai==1.6.2`, Python 3.11.18 and PyTorch
2.8.0 with CUDA 12.8. The runtime experiments used separate add-on profiles
for Cellpose 4 (NumPy 1.26.4) and single-owner micro-SAM (NumPy 2.3.5).
Both used SciPy 1.16.3 and scikit-image 0.25.2. The CellSeg3D inference
path loads napari and Qt dependencies in headless mode, without opening
its graphical interface.

Use scikit-image 0.25.2 as the scientific reference for the upstream size
cutoffs. With identical foreground scores, scikit-image 0.26.0 removed
seed sizes equal to the cutoff and changed the instance count. See
[scikit-image issue #8001](https://github.com/scikit-image/scikit-image/issues/8001).

The shared profiles establish runtime coexistence. Strict installation
validation remains unresolved because the tested ITK umbrella wheels have
malformed wheel tags. There is no verified public installation profile for
these combinations yet. The public example requires the source TIFF and
checkpoint from the upstream repositories linked in the notebook.

## Omnipose dependency profile

The [Omnipose 2D notebook](omnipose2D.ipynb) uses Omnipose 1.1.4.
The tested Linux profile used CPython 3.11.18, `ncolor==1.4.3`,
NumPy 1.26.4, SciPy 1.15.3, Numba 0.63.1, scikit-image 0.25.2,
and PyTorch 2.8.0 with TorchVision 0.23.0 and matching CUDA 12.8 wheels.
Use the upstream installation instructions in a separate environment
and pin ncolor to 1.4.3 for this profile. Omnipose 1.1.4 imports
`ncolor.unique_nonzero`, which is missing in ncolor 2.3.0.
[Omnipose 1.1.4 package](https://pypi.org/project/omnipose/1.1.4/) · [Upstream installation instructions](https://omnipose.readthedocs.io/installation.html)

Omnipose exposes its Cellpose-derived code through `cellpose_omni`.
The specialized environment also contained Cellpose 4.2.1.1, and
its Cellpose-SAM and Omnipose predictors ran in the same CPU process.
A combined single-owner micro-SAM environment and simultaneous CUDA
residency of both predictors remain untested. The core suite exercises
qlivecell's adapter without requiring Omnipose in either core environment.

Initialize `bact_phase_omni`, `bact_phase_affinity` or `cyto2_omni`
from the upstream registry for the tested cases. The first accepts a
single phase image with a zero-filled auxiliary slot, the second is a
genuine one-input model, and the third uses two selected source channels
in model order. The CUDA validation used an NVIDIA RTX 3060 with driver
580.196.11. Set `gpu=False` for CPU inference, or check
`torch.cuda.is_available()` and `model.device` for CUDA.
For offline execution, populate the upstream cache with the model files
under their registered names before importing Omnipose.
[Checkpoint catalogue](https://omnipose.readthedocs.io/models.html) · [Weight registry](https://github.com/kevinjohncutler/omnipose-models)

### Omnipose parameter reference

These options belong to `segmentation_args` unless noted. They extend
the [main channel, reconstruction and checkpoint guide](../../README.md#omnipose-2d-segmentation).

| Setting | Type and default | Meaning and interactions |
| --- | --- | --- |
| `method` | String, set to `"omnipose2D"` | Select independent two-dimensional inference on the prepared planes. |
| `model` | Initialized Omnipose `CellposeModel`, required | Select the checkpoint and device upstream. With a list of paths, qlivecell evaluates the first checkpoint. |
| `input_channels` | Ordered list of zero-based source channel indices | Omission selects the single channel of a single-channel source. Set it explicitly for multichannel sources. Validate the final channel count after preprocessing. |
| `compute_center_method` | String, `"weighted_centroid"` | Native-grid cell center calculation in qlivecell. Use `"centroid"` for a geometric centroid. The experiment's independent `analysis_channel` provides weights. |
| `normalize` | Boolean, `True` | Normalize eligible channels independently on each plane. Omni clips the 0.01st to 99.99th percentile range to [0, 1]. Legacy rescales from the 1st and 99th percentiles. Plain tiling can apply an additional transformation. |
| `invert` | Boolean, `False` | Reverse intensity polarity on eligible channels. Setting it to `True` also triggers upstream normalization even if `normalize=False`. |
| `rescale` | Positive real scale factor or `None` | Set the internal network image scale. An explicit factor takes precedence over `diameter`. qlivecell keeps upstream field restoration active. |
| `diameter` | Positive real or `None`, prepared-grid pixels | If `rescale` is unset, Omnipose uses the model's training diameter divided by this value. Omission uses unit scale. |
| `flow_threshold` | Nonnegative real, 0.4, or `None` | Reject reconstructed masks with inconsistent predicted flows above this model error cutoff. Zero or `None` disables the error check. |
| `mask_threshold` | Real, 0.0, model field units | Select potential foreground. Omni uses hysteresis with a lower threshold one unit below this value. Legacy applies a strict field threshold. |
| `min_size` | Integer, 15, working-grid pixels, or `None` | Minimum Omni mask area. `-1` disables removal and `None` uses the upstream 2D fallback. The pinned legacy call uses its own default. |
| `max_size` | Positive integer, working-grid pixels, or `None` | Optional Omni maximum mask area. Use a positive `min_size` to enable the size rejection branch. Legacy ignores this setting. |
| `tile` | Boolean, `False` | Use upstream tiled network inference, blending prediction fields before instance reconstruction. |
| `tile_overlap` | Real fraction, 0.1 | Overlap for ordinary internal tiles. Omnipose clips it to 0.05–0.50. Augmentation chooses its own tile spacing. |
| `bsize` | Positive integer, 224 model-grid pixels | Side length of an internal inference tile. |
| `batch_size` | Positive integer, 8 | Number of upstream tiles evaluated together. qlivecell time batching is configured separately. |
| `augment` | Boolean, `False` | Run on flipped overlapping tiles, undo the flips in the predicted fields, and blend. It activates tiling independently of `tile`. |
| `interp` | Boolean, `True` | Interpolate flow along trajectories. Omni bilinear sampling requires `interp=True` and suppression off. Legacy uses its own interpolation. |
| `niter` | Positive integer iteration count or `None` | Override the flow integration length. Omission delegates to the selected reconstruction path. |
| `suppress` | Boolean or `None` | Control Omni Euler suppression. `None` enables it in standard Omni and disables it in affinity mode. Boundary reconstruction bypasses trajectories. |
| `cluster` | Boolean, `False` | Cluster subpixel flow endpoints in ordinary Omni. In affinity mode, form components directly from the affinity graph. |
| `diam_threshold` | Real, 12.0, working-grid pixels | Enable automatic subpixel clustering at or below this estimated diameter in ordinary Omni. Independent of `diameter`, which controls inference scale. |
| `boundary_seg` | Boolean, `False` | Use flow-derived boundaries to reconstruct instances. In Omni mode it is mutually exclusive with `affinity_seg`. |
| `affinity_seg` | Boolean, `False` | Reconstruct using flow-derived neighbor connectivity. Choose `cluster=True` for direct graph components. |
| `despur` | Boolean, `False` | Prune spur connections during Omni 2D affinity reconstruction. |
| `omni` | Boolean, `True` in qlivecell | Choose Omni normalization and reconstruction. `False` selects the inherited Cellpose path and can change masks. |
| `verbose` | Boolean, `False` | Print additional upstream inference and reconstruction diagnostics. |
