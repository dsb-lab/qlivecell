# Segmentation model profiles and mask tools

See the [native tiling guide](../tiling/native/README.md) for backend controls and executable StarDist and Cellpose-SAM examples.

The [segmentation guide](../../docs/segmentation.md#cellpose-segmentation) explains qlivecell’s Cellpose methods. The [DINO tracking example](cellposeDINO.ipynb) and [four-checkpoint comparison](cellpose_comparison.ipynb) use Cellpose 4. Keep Cellpose 3 and Cellpose 4 in separate Python environments because they use the same `cellpose` distribution. The qlivecell extras are `cellpose3` and `cellpose`, respectively. Install DINOv3 separately for the DINO checkpoints.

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

The [volumetric APG example](microsam3D_APG.ipynb) uses the same validated
micro-SAM 2.0.2 profile with bioimage-py 0.2.2 and bioimage-cpp 0.10.0. It runs
the upstream APG video predictor through [`microsam3D`](../../docs/segmentation.md#micro-sam-3d-segmentation),
compares preprocessing and internal tiling, and reopens native masks without the
model. In the documented lateral-resampling case, direct upstream CPU inference
returned an extra mask covering about 86% of the native volume. It fell entirely
outside the synthetic reference objects. CUDA produced no such mask for the same
prepared image and settings. The cause of the extra CPU mask remains unidentified.
A separate gap example shows how refinement can remove false sections while
leaving one reference object split across two labels.

### Volumetric APG parameters

The default column gives the upstream settings for the tested `hvit_t_cells`
volume and identifies settings supplied by qlivecell. Other upstream models can
choose different generation defaults. These parameters refer to the prepared
working grid. Researchers select appropriate models and settings for their data.

Omitting `early_stop_patience` keeps the upstream default. An explicit `None`
requests full propagation within the available volume or tile. Omitting
`refinement` delegates to the model's `"default"`. With `hvit_t_cells` in 3D it
resolves to no refinement. Explicit `refinement=None` disables refinement for
any model. Other optional generation settings use their upstream defaults when left unset.

`density_threshold` remains an AIS setting. Upstream sparse AIS also uses
`n_iter` and `dt` internally. qlivecell exposes them here for APG and retains the
existing public AIS settings.

#### Shared volumetric settings

| qlivecell setting | Type and accepted values | Default and origin | Units | Effect and upstream argument |
| --- | --- | --- | --- | --- |
| `foreground_threshold` | Real in [0, 1], or omitted | Upstream APG `hvit_t_cells` 0.8 | Decoder foreground score | `foreground_threshold`. The strict `foreground > threshold` comparison selects voxels for flow integration and thus for generating candidate points. AIS also uses its foreground threshold to constrain segmentation. APG's propagated masks can extend outside the thresholded map. |
| `min_size` | Nonnegative integer, or omitted | Upstream APG `hvit_t_cells` 25 | Working-grid voxels | `min_size`. Tests the original candidate size and remaining unclaimed area at the final merge. In tiled APG the check operates per haloed block before stitching. Anchor candidates use the model's separate 2D size default, 25 pixels for the tested model. |
| `sigma` | Finite nonnegative real or upstream ZYX sequence of three such values, or omitted | Upstream APG `hvit_t_cells` 1.0 | Working-grid voxel units or μm | `sigma`. Smoothing of flow convergence density precedes component thresholding. It can change peak count, location and separation. The upstream flow backend also accepts a per-axis width and divides it by achieved spacing when supplied. The cited validation uses scalar sigma. Zero requests no Gaussian smoothing. This parameter does not smooth the intensity input or the output labels. |
| `sigma_units` | String `"px"` or `"um"` | qlivecell `"px"` | Unit selector | No upstream argument of this name. `"um"` supplies finite positive achieved working `spacing=(z, y, x)` in μm to the upstream density smoother. `"px"` omits `spacing`. Neither alters video slice indices or the stopping distance. |
| `tile_shape` | Positive integer `(Z, Y, X)` core shape, omitted, or all-zero tuple to disable explicit/automatic XY tiling | qlivecell omits this value. Upstream auto-tiles when Y or X exceeds 768. Upstream default XY core `(512, 512)` and Z core `min(4, Z)` | Working-grid voxels | Frontend `tile_shape`. The 2.0.2 implementation also accepts a YX pair and infers Z, although its volumetric API docs prescribe ZYX. An all-zero tuple with a nonzero halo gives an upstream error. Z chunking of the dense decoder can still occur during a full-volume APG call. |
| `halo` | Nonnegative integer `(Z, Y, X)` context per side, or omitted | qlivecell omits this value. Upstream uses XY halo `(128, 128)` when tiling. For inferred/default Z chunking the Z halo is 2 when chunks are needed. An explicit Z core with no Z halo is resolved as zero. | Working-grid voxels per side | Frontend `halo`. Supplies neighboring context for inference, anchor generation and propagation. Reconstructed masks in the halo supply seam-overlap evidence. Final writes use the tile core. A zero halo supplies no overlap on that axis. Upstream derives context geometry at borders. |

#### APG options in `microsam3D`

| qlivecell and upstream name | Type and accepted values | Default and origin | Units | Effect and interactions |
| --- | --- | --- | --- | --- |
| `candidate_threshold` | Nonnegative real or nonempty sequence of finite nonnegative reals | Upstream APG `hvit_t_cells` `(1.5, 10.0)` | Convergence-density units | Tests `density > threshold`. A sequence is converted to float32 and sorted highest first. Each connected peak yields an anchor unless the same location was already proposed. Higher thresholds can resolve peaks merged at lower levels. Changes follow the foreground mask, flow integration and calibrated or index-space smoothing. |
| `score_threshold` | Real threshold for predicted IoU, ordinarily [0, 1] | Upstream APG `hvit_t_cells` 0.7 | Dimensionless model-predicted IoU | Rejects anchor masks below the cutoff and filters final candidate records by their inherited score. The mask choice uses the highest predicted IoU when several are predicted. Ownership ordering also uses mask stability. The score is the model’s estimate of anchor-mask IoU. Reference IoU and volume accuracy require independent evaluation. |
| `max_overlap` | Real in [0, 1] | Upstream APG `hvit_t_cells` 0.3 | Fraction of candidate pixels or voxels | If more than this fraction of a candidate already belongs to accepted masks, reject it. Otherwise paint unclaimed pixels or voxels, subject to the size cutoff. Applied on each anchor plane and during final volume ownership. Multi-wave propagation also uses it to prune anchors covered by previously propagated masks. Separate from the metric used for halo stitching. |
| `n_objects_per_pass` | Positive integer | Upstream 16 | Objects per same-anchor pass | Caps the number of tracked objects in a video-predictor pass. It can change memory and wall time. It can also change the point at which a pass stops because stopping depends on all its objects. The patch does not validate batch size values. |
| `early_stop_patience` | Positive integer, explicit `None`, or omitted | Upstream 2 if omitted. The patch deliberately forwards explicit `None`. | Consecutive predicted-empty Z planes, per direction and pass | Stops the current direction once all objects of a pass are empty for this many visited slices. `None` disables this stop and requests propagation to the bounds of the current volume or block. Empty masks are decided from returned logits at threshold 0.0. A missing biological observation is not the stop signal. This does not link candidates from opposite sides of a gap. |
| `propagation_waves` | Positive integer | Upstream 1 | Candidate-processing rounds | One wave propagates all surviving anchors. More waves score-sort the proposals, propagate earlier high-scoring groups first, and can prune later candidates already covered. Tile halos protect edge candidates from this particular prune. The upstream docstring calls it tiled-only, but the installed full-volume `_propagate_candidates` actually uses `_candidate_waves` and `_is_claimed` on the same path. An untiled effect is possible by source inspection. The archived runs used the one-wave default and did not measure the effect of this control. |
| `n_iter` | Nonnegative integer, or `None` | Upstream APG `hvit_t_cells` 50 | Maximum advection iterations | `derive_volume_prompts()` converts with `int()` and the flow library rejects negative counts after conversion. Pass an integer to avoid truncation. Zero disables advection. Combined with `dt`, this determines how much the convergence peak can move before candidate thresholds are applied. Tracing can stop earlier on convergence or at the foreground boundary. This does not set the number of propagated planes. |
| `dt` | Finite real ≥ 0, or `None` | Upstream APG 0.5 | Multiplier of the predicted working-grid flow per tracing step | Changes displacement per integration step. Zero gives no movement. The n_iter × dt product gives the nominal integration budget and does not guarantee identical peaks for different step sizes because integration samples the field and tests for convergence at each step. This value has no time or physical spacing units. |
| `min_candidate_size` | Integer component size, or `None` | Upstream APG `hvit_t_cells` 1 | Working-grid voxels in a density component | Counts voxels in each thresholded density component before choosing its anchor. Values ≤ 0 skip this discard in the installed code. The comparison is strict `<`, so a component of exactly the specified size is kept. The final reconstructed mask cutoff is the separate `min_size`. |
| `multimasking` | Boolean | Upstream APG `True` | — | Enables multiple SAM2 mask alternatives for each first-round point. Only the highest predicted IoU alternative goes to thresholding and anchor ownership. `False` uses single-mask prediction. This setting is independent of `refinement_kwargs['multimasking']`. |
| `refinement` | `"default"`, `None`, or a valid mode string below | Upstream `"default"` resolves from the selected model and dimensionality. `hvit_t_cells` 3D resolves to `None`. | — | Chooses a second SAM2 pass on the anchor plane before video propagation. Explicit `None` skips that pass, including for upstream models whose default enables refinement. The accepted second round can change the video conditioning and merge rank. |
| `refinement_kwargs` | Dictionary of the keys valid for the selected mode, or `None` | Upstream `None` fills the per-key defaults | Per key | Configures only an active refinement stage. See the table below. Nested `None` is forwarded unchanged, including where it disables a threshold. A dictionary supplied with refinement disabled has no effect in the installed path. |
| `max_size_factor` | Finite positive real, or `None` | Upstream `None`, no relative maximum | Multiple of median candidate voxel count | Rejects a record with pre-ownership voxel count strictly greater than this factor × median candidate size within the final merge. Applies after propagation and before painting. In tiled APG the median is local to a haloed block. It can reject a genuinely large object. A value of `1` rejects records larger than the median. Upstream performs the comparison directly without scientific range validation. |

### Volumetric APG anchor refinement

The installed parser accepts exact lowercase tokens `points`, `boxes` and `masks` joined with `+`. Each token may appear once. The valid component sets are `points`, `boxes`, `points+boxes`, `points+masks`, `boxes+masks` and `points+boxes+masks`. Reordering unique components is accepted and does not change the assembly order. The standalone `masks` mode is rejected by upstream because a dense mask can condition a re-prompt but cannot drive it alone. These settings describe one joint **image** re-prompt per anchor. The later **video** conditioning is chosen separately.

| `refinement_kwargs` key | Allowed with | Type and accepted values | 3D upstream default | Units and effect |
| --- | --- | --- | --- | --- |
| `policy` | Any active mode | `"replace"` or `"keep-if-better"` | `"replace"` | `replace` accepts a nonempty second mask that passes the gates. `keep-if-better` also requires the second predicted IoU × stability to exceed the first combined score. |
| `multimasking` | Any active mode | Boolean | `False` | Multiple mask alternatives for the second image pass only. Highest predicted IoU wins before stability is applied to its score. |
| `min_consistency` | Any active mode | Fraction in [0, 1] or `None` | `0.85` | Lowest IoU with the original owned anchor mask. `None` disables the gate. |
| `max_foreign_overlap` | Any active mode | Fraction in [0, 1] or `None` | `0.15` | Upper fraction of second-round mask pixels on other first-round anchor instances. `None` disables the gate. This is separate from global `max_overlap`. |
| `conditioning` | Any active mode | `"mask"`, `"prompts"`, `"prompts-grouped"`, `"prompts-joint"` | `"prompts"` | Selects video conditioning after a second mask passes. See the four modes below. |
| `n_positives` | `points` | Positive integer | `1` | Maximum positive points including the original anchor. Extra points come from unused proposals lying within its owned anchor mask. Greedy farthest-point subsampling spreads them. |
| `n_negatives` | `points` | Nonnegative integer | `4` | Maximum nearby negative points. Zero selects none. Their source is restricted to this anchor plane. |
| `max_negative_distance` | `points` | Nonnegative real or `None` | `None` | Maximum XY distance from the anchor bounding box in working pixels. `None` allows candidates at any distance, with nearest selected first. |
| `negative_source` | `points` | `"prompts"` or `"interior"` | `"prompts"` | Take negatives from other first-round prompt locations, or from the deepest interior point of each other anchor mask. |
| `min_negative_distance` | `points` | Nonnegative real | `0` | Minimum XY distance from the first-round mask in working pixels. Zero leaves this exclusion off. |
| `box_extension` | `boxes` | Nonnegative integer | `0` | Grow the XY bounding box in each direction by this many working pixels, clipped to the image. |

The numeric domains in this table describe supported scientific inputs. The pinned upstream parser validates components, keys and enumerated options. Several numeric controls are used directly for comparisons or slicing. The candidate adds no independent type coercion or numerical validation. `masks` has no dedicated kwargs. It converts the first-round owned mask to a dense logit prior alongside the point or box prompts in the refinement **image** pass.

- `mask` supplies the accepted second-round binary mask to the video predictor as its conditioning mask without another refinement. This transfers the new geometry at the anchor plane directly.
- `prompts` supplies the box first when available, then the points through the sequential point-prompt API. The video predictor decodes them on the anchor with its prompt history.
- `prompts-grouped` supplies the box first when available, then appends all positive and negative points in one group.
- `prompts-joint` supplies the available points and box together in one prompt-set call.

The three prompt modes do not transfer the dense prior or the accepted second-round mask into the video predictor. They let video conditioning decode the box and points that were available in the second round. If the second mask is empty or fails a gate, all modes keep the original point-only video conditioning. When a new result is accepted, the second combined score supplies the candidate score used for later reconstruction.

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

### WNet3D semantic output selection

The [WNet3D notebook](cellseg3D_WNet.ipynb) uses the same `cellseg3D` method
and the Cellpose-family CellSeg3D add-on profile above. The real CPU and
CUDA comparisons used the two-output `wnet_latest.pth` checkpoint. Extract
it from `wnet_latest.tar.gz` in the official model collection. The notebook
accepts `CELLSEG3D_WNET_WEIGHTS` and `CELLSEG3D_PUBLIC_TIFF` or the two files
beside the notebook. Use the existing CellSeg3D profile and scikit-image
0.25.2 for the published reconstruction settings. The ITK package metadata
limitation above still applies. [Official WNet3D checkpoint](https://huggingface.co/C-Achard/cellseg3d/tree/09f946501deea177be59a7a2c4dc1c7ba36f3c94) · [Public example crop](https://github.com/AdaptiveMotorControlLab/CellSeg3D/blob/main/examples/c5image.tif)

`output_channel` is a nonnegative integer or `None`, default `None`.
Omission or `None` requires one output score field. For a multi-output
model, set an explicit zero-based semantic index. qlivecell validates the
index against the actual tensor output on each window. `input_channels`
selects the original microscopy channels. A model's output order depends
on its checkpoint, and the researcher chooses the semantic field of
interest. An explicit `0` also works for a single-output model.

The model computes all channels. CellSeg3D remaps scores using the joint
minimum and maximum of each window, then selects the requested field.
The remapped scores are relative intensities without probability calibration,
and the selected field depends on the extremes of the other outputs.
MONAI accumulates the selected field with Gaussian overlap weights. The
existing CellSeg3D watershed runs once on the merged working-grid volume.
`normalise=False` disables the adapter's input quantile clipping. WNet3D
still rescales its input, and that transform can yield nonfinite values on
constant tiles. The existing finite-score check remains before watershed.

The input to the notebook's WNet3D is a single fluorescence channel. On
that crop, output 0 had no surviving seeds and returned zero instances.
Output 1 had 100% foreground eligibility and 15 surviving seed components.
The resulting full-crop partition contains a region covering 76.365% of
the crop. Those results characterize the selected fields and thresholds.
The crop has no independent instance references for evaluating biological
accuracy. Saved native masks reopen without the model. Keep the checkpoint
and settings separately to reproduce inference, since model-specific
arguments such as `output_channel` are not stored in the experiment metadata.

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
the [main channel, reconstruction and checkpoint guide](../../docs/segmentation.md#omnipose-2d-segmentation).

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

## PanSeg 3D dependency profile

The [PanSeg 3D notebook](panseg3D.ipynb) uses a separate Linux x86-64 CPU
inference profile. PanSeg remains an optional dependency. The validated
profile uses Python 3.12.16 and PanSeg 2.3.0 from the unmodified upstream
source at `805efae6e344d4d0865ec03dc0b576cab1b6d133`. It uses NumPy 2.3.5,
Numba 0.63.1, llvmlite 0.46.0, SciPy 1.18.1, scikit-image 0.26.0,
CSBDeep 0.8.2, CPU PyTorch 2.13.0 and TorchVision 0.28.0. Compiled graph
and image packages include python-elf 0.9.2, bioimage-cpp 0.10.0, nifty
1.2.4 and vigra 1.12.3. [PanSeg 2.3.0 source](https://github.com/kreshuklab/panseg/tree/805efae6e344d4d0865ec03dc0b576cab1b6d133)

The official PanSeg Conda recipe pins NumPy 2.5.3. With that version,
Numba 0.68.1 does not expose `numba.np.extensions.cross2d`, which qlivecell
currently imports. The source-built profile uses compatible versions of
NumPy and Numba in the same environment. It omits `zmesh`, which the
upstream Python 3.12 Conda builds tie to NumPy 2.5.3 or later and which
PanSeg uses for optional mesh export. Validation covers CPU inference and
reconstruction through qlivecell. PanSeg desktop functionality and mesh
export are outside this profile's validation. [Upstream Conda recipe](https://github.com/kreshuklab/panseg/blob/805efae6e344d4d0865ec03dc0b576cab1b6d133/conda-recipe/meta.yaml)

With a separate environment containing the tested dependencies above active,
run the following from the qlivecell checkout. This installs the pinned PanSeg
source release and qlivecell with `PYTHONPATH` unset.

```bash
curl -fL https://codeload.github.com/kreshuklab/panseg/tar.gz/805efae6e344d4d0865ec03dc0b576cab1b6d133 \
    -o panseg-2.3.0-source.tar.gz
printf '%s\n' '3639b7cd0685b8bcbb6ac90cd69cd7a958444eaa6fb4e792734003a9e4cf79cd  panseg-2.3.0-source.tar.gz' \
    | sha256sum -c -
env -u PYTHONPATH python -m pip install --no-build-isolation \
    ./panseg-2.3.0-source.tar.gz . csbdeep==0.8.2
env -u PYTHONPATH python -m pip check
```

Select this Python as the notebook's kernel. To reproduce the focused test
run, also install `pytest==8.4.2`, `iniconfig==2.1.0` and `pluggy==1.6.0`
inside that environment, then run `python -m pytest -q tests/test_panseg.py`.
The ordinary qlivecell core tests use synthetic PanSeg stand-ins and do
not require PanSeg.

Use a zoo name such as `generic_confocal_3D_unet` in `segmentation_args`.
PanSeg downloads missing zoo files and caches them. It initializes its model
and loads the cached weights on every inference call. Use `PANSEG_HOME`
to select a separate upstream cache root before importing PanSeg. For the
validated checkpoint, the SHA-256 of `best_checkpoint.pytorch` is
`0f11cbd0608d12ef161892586408c6ec1a074f1f27ea6afef9d1ceece3dd3c1f` and
that of `config_train.yml` is
`224e7844dc6b2c7155be1f091721a92d2eac4e60298705450df454c3b1199f66`.
[PanSeg model zoo](https://kreshuklab.github.io/panseg/2.3.0/)

### PanSeg 3D parameter reference

Select source channels with `input_channels`. The adapter requires one
prepared channel in ZCYX order and at least two samples in each spatial
axis. The checkpoint must return one finite ZYX boundary score field.
Choose the checkpoint and settings for the intended modality and signal.
`analysis_channel` remains separate and refers to native intensities.

| Parameter | Type and default | Units and effect |
| --- | --- | --- |
| `patch` | Positive integer ZYX tuple or `None`, default `None` | Core dimensions in working voxels. Auto-sizing uses upstream model and device probes. Explicit cores must fit the input and model geometry. |
| `patch_halo` | Nonnegative integer ZYX tuple or `None`, default `None` | Context voxels per side. PanSeg derives it when omitted and mirrors data at outer faces. In auto mode it may adjust the effective halo. |
| `device` | String, default `"cpu"` | PyTorch device for the neural stage, such as `"cpu"` or `"cuda:0"`. Watershed and multicut run on CPU. |
| `amp` | `"off"`, `"auto"`, or Boolean alias, default `"off"` | `"off"` disables mixed-precision autocast. `"auto"` permits bfloat16 on supported CUDA devices. `False` and `True` are aliases, respectively. Scores are accumulated in float32. |
| `threshold` | Float, default `0.5` | Dimensionless membrane score cutoff for the distance transform. Scores strictly above it define membrane sites. |
| `sigma_seeds` | Nonnegative float, default `1.0` | Gaussian width in working voxels for the seed-distance field. Zero disables smoothing. |
| `sigma_weights` | Nonnegative float, default `2.0` | Gaussian width in working voxels for boundary scores in the watershed height map. Zero uses the original boundary field. |
| `min_size` | Nonnegative integer, default `100` | Superpixel cleanup cutoff in working voxels. Small markers are removed and their areas are reflooded. Zero disables cleanup. |
| `beta` | Float strictly between 0 and 1, default `0.5` | Dimensionless multicut bias. Increasing it generally favours cuts. Boundary evidence and interface size also contribute to the costs. |
| `post_minsize` | Nonnegative integer, default `50` | Final cleanup cutoff in working voxels. Zero disables cleanup. A sole compartment below the cutoff uses the same ELF reflooding as other undersized regions. |
| `distance_units` | `"px"` or `"um"`, default `"px"` | Unit voxel-index sampling or calibrated ZYX sampling in micrometres. Physical mode requires positive calibration and uses achieved spacing after spatial preprocessing. This controls the distance transform only. |
| `alpha` | Float in [0, 1], default `1.0` | Weight of boundary scores relative to the inverted normalized distance map in the watershed height map. Distance peaks still provide seeds at either extreme. |
| `apply_nonmax_suppression` | Boolean, default `False` | Enable upstream distance-based seed pruning before watershed. Its effect depends on the distance field and peak geometry. |

Use an explicit `patch=(32, 48, 48)` and `patch_halo=(8, 8, 8)` to reproduce
the notebook's tiled settings on its teaching data. Automatic geometry can
vary with input and device. Neural tiling reduces patch activation memory,
while the full continuous score field, watershed labels and graph still
require host memory. qlivecell applies explicit spatial preprocessing and
reconstructs labels on the native grid. PanSeg's model-specific spatial
preprocessing is outside this adapter. Physical distance sampling leaves
Gaussian widths and size cutoffs in voxels. [PanSeg prediction and reconstruction API](https://kreshuklab.github.io/panseg/2.3.0/chapters/python_api/functionals/segmentation/)

Valid complete partitions assign every voxel to one compartment. A mixed
background/positive watershed is rejected. An all-zero watershed is an empty
result. In the constant high-boundary demonstration, upstream distance
normalization emits an `invalid value encountered in divide` warning and
returns that empty raster. The `min_size` and `post_minsize` cutoffs govern
cleanup. If every region is removed, an upstream fallback can seed new
regions, so final sizes can be below the cutoff. The notebook demonstrates
an initial 330-voxel region that yields 276-, 27- and 27-voxel regions after
cleanup at `post_minsize=331`. It also demonstrates reopening saved native
masks without loading the model.

### Experimental PanSeg CUDA validation

The separate experimental CUDA profile used the official CUDA-enabled
PanSeg package with a compatible NumPy/Numba layer. The tested RTX 3060 ran
one eager FP32 `48 × 64 × 64` patch with PyTorch 2.13.0 built for CUDA 13.4
and linked to CUDA runtime 13.5. The diagnostic disabled TF32 via PyTorch
before prediction. qlivecell leaves the process precision settings alone.
The boundary scores and final qlivecell masks matched direct upstream
inference on the same device. Watershed and graph reconstruction ran on
CPU. The small test used 221.8 MiB peak live CUDA allocation. Automatic
CUDA patch selection, AMP, other GPU configurations and coexistence with
other learned backends remain unvalidated.

## CytoNucs dependency profile and examples

The optional `cytonucs2D` and `cytonucs3D` methods load local pretrained
checkpoints from the pinned upstream source and return a selected biological
layer. See the [CytoNucs guide](CYTONUCS.md) for the validated shared runtime,
CUDA 13 NVVM requirement, checkpoint conditions, input channel packing and
native-mask semantics. The [2D notebook](cytonucs2D.ipynb) demonstrates IF54
channel packing and an official HeLa prediction; the [3D notebook](cytonucs3D.ipynb)
uses native volumetric prediction on the official synthetic data.

## Exact instance overlaps

Two independent segmentations can be compared on their corresponding native
spatial coordinates with `compute_instance_overlaps`.

```python
from qlivecell import compute_instance_overlaps, compute_instance_overlaps_from_files

sizes_A, sizes_B, overlaps = compute_instance_overlaps(labels_A, labels_B)
sizes_A, sizes_B, overlaps = compute_instance_overlaps_from_files("A.npy", "B.npy")
```

The inputs must be aligned 2D YX or 3D ZYX integer label rasters of identical
shape. The caller must establish registration, calibration and correspondence
of axes; matching shapes alone are insufficient. Zero is background and each
positive ID identifies an instance, including disconnected regions of the
same ID. IDs in A and B are independent and are preserved through the full
uint64 range. Mixed integer dtypes, read-only arrays, noncontiguous NumPy
arrays and non-native byte order are supported for the resident-array API.

The size dictionaries map every foreground ID to its number of pixels or
voxels. The overlap dictionary maps each intersecting pair `(ID_A, ID_B)`
to four measurements, where `I` is the intersection count and `S_A` and
`S_B` are the respective complete instance sizes.

| Field | Definition |
|---|---|
| `intersection` | `I` |
| `iou` | `I / (S_A + S_B - I)` |
| `fraction_A` | `I / S_A` |
| `fraction_B` | `I / S_B` |

An instance without an intersecting counterpart still appears in its size
dictionary. Directional fractions describe how much of each instance is
covered. On ZYX volumes, counts cover the complete grid at corresponding Z
coordinates. To compare individual sections, supply corresponding YX slices.
The counts are exact Python integers and ratios are double-precision floats.
The functions return measurements without applying matching thresholds.

The file API reads single-array NPY files in C-order (versions 1.0 and 2.0)
using read-only memory-mapped windows of 1,048,576 positions per input by
default. Non-native byte order is converted within each window. Fortran-order
files, other NPY versions and noninteger dtypes are rejected. Both APIs accept
the optional positive integer `chunk_size` to change the window size. Input
working memory is bounded by the window size; sparse counts and returned
dictionaries also require memory proportional to actual instances and
intersecting pairs. The functions preserve the original rasters and files.

Run [instance_overlaps.py](instance_overlaps.py) for an example of partial,
one-to-many and unlinked instances, including equivalent file-based results.

## Complementary segmentation

[Combine aligned predictions](COMPLEMENTARY.md) with an explicit source priority and relative-overlap threshold. [Executable example](complementary_segmentation.py).

## Symmetric consensus

[Find mutually supported detections across all sources](SYMMETRIC_CONSENSUS.md),
including groups that do not contain the first source. The [executable example](symmetric_consensus.py)
compares both consensus modes and complementary segmentation.

## Reference-guided contraction

[Contract an explicitly paired 2D target mask](REFERENCE_CONTRACTION.md) against a reference
boundary. The [executable example](reference_contraction.py) shows the score curve and removed pixels.

[Contract a native 3D target volume](REFERENCE_CONTRACTION.md#volumetric-contraction) using
calibrated voxel spacing and automatic exact radius selection. The
[volumetric example](volume_contraction.py) shows XY and XZ sections and the full score curve.

[Refine a complete target instance raster](REFERENCE_REFINEMENT.md) with
explicit pairs or reciprocal matching and optional quality criteria.
The [executable comparison](reference_refinement.py) shows both failure policies.
The [volumetric example](volume_refinement.py) shows automatic and explicit pairs,
physical border QC and both failure policies on native ZYX rasters.

## Exact local thickness

Use `compute_local_thickness(mask, spacing=...)` on an aligned native binary
mask to measure the radius of the largest inscribed digital ball covering
each foreground site. Supply finite positive physical spacing in YX or ZYX
order, including singleton axes. For example, use `spacing=(0.6, 0.6)` for a 2D
mask or `spacing=(1.8, 0.6, 0.9)` for an anisotropic 3D volume, in micrometres.

The float64 result has the original shape. Foreground values are radii in
the supplied units and background is zero. Only distances strictly below a
ball radius count as coverage. The interior Euclidean distance transform
(EDT) gives the radius of a ball centered at each foreground voxel. Local
thickness also considers balls centered elsewhere that cover that voxel.
The mask stays on the native grid and remains unchanged.

Acquired background is the only constraint at acquisition edges. A nonempty
mask that fills the entire grid returns NaN because the radii are undefined.
An empty mask returns zeros. Temporary distance arrays are crop-local, while
the result covers the full input grid. Callers should account for the number
of distinct EDT radii when processing large volumes.

Run [local_thickness.py](local_thickness.py) for native 2D and anisotropic 3D
masks, calibrated EDT and radius maps, and foreground radius distributions.

## Protrusion candidates from exact thickness

Use `detect_protrusions(original_mask, reference_mask, spacing=...,
max_radius=..., min_body_distance=...)` on a pair of aligned native Boolean
YX or ZYX masks. Supply axis spacing and both thresholds in the same units.
The returned Boolean mask contains only original foreground with finite local
thickness strictly below `max_radius`. The threshold is a radius.

Use `min_body_distance=None` to skip reference screening. Zero selects only
foreground exterior to the reference. A positive value also requires at least
that calibrated Euclidean center-to-center distance to the nearest reference
site. Active screening requires a nonempty reference. Undefined thickness
cannot contribute a candidate. The report records the supplied settings and
native site counts. Neither input mask changes.

Run [protrusion_detection.py](protrusion_detection.py) for 2D and anisotropic
3D synthetic examples, maps and a sensitivity comparison across explicit
radius and distance settings. Width and distance evidence can select a
genuine branch or a geometrically similar artifact.

## Reconnect protrusion candidates

Apply recovery to one aligned native YX or ZYX instance mask at a time. Pass
the original mask, its contracted version and the candidate mask, for example
from `detect_protrusions()`. The contracted and candidate foreground must be
subsets of the original foreground.

```python
from qlivecell import recover_protrusions

recovered_mask, report = recover_protrusions(
    original_mask,
    contracted_mask,
    candidates,
    spacing=(1.8, 0.6, 0.9),  # Z, Y, X in micrometres
    max_bridge_length=2.8,   # micrometres
)
```

Search begins at the original contracted foreground and follows face neighbors
inside the original mask. Moves cost the spacing of the axis they traverse.
A candidate component is restored with its shortest connecting path when the
path length is at or below the supplied limit. This limits the bridge to the
component. A long protrusion can still qualify. Recovery does not use earlier
accepted protrusions as new starting points.

A zero limit accepts a component only when it already overlaps the core. The
entire overlapping component is retained. An exterior face neighbor costs
one axis step. Candidates with no path to the core remain unrestored. Therefore
a fully removed disconnected part of the original mask cannot reappear. A
candidate overlapping two core components can connect them. Inputs remain
unchanged and the output uses the original grid and foreground ownership.

The report distinguishes added candidate foreground from additional bridge
sites. Its per-component records give the nearest connection distance and
the reason for unsuccessful recovery. The masks alone cannot establish
whether a geometrically valid connection is a biologically correct attachment.
Choose the bridge length for the experiment using the same units as spacing.

Run [protrusion_recovery.py](protrusion_recovery.py) for a 2D and anisotropic
3D illustration of selected routes, long or disconnected candidates and
the final recovered masks.

## Named sources

Configure a single model with the ordinary dictionary or a [named singleton source](SEGMENTATION_SOURCES.md).
