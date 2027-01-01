# Examples and notebooks

Start with the [checkpoint-free quick start](../docs/quick-start.md), or
choose an example for your own data below. The package uses explicit channel
selection and native calibration. Some learned-model notebooks rely on
particular checkpoints and optional environments.

## Choose a workflow

| Task | Examples |
| --- | --- |
| Segment and track a synthetic 2D movie | [Generate](artifitial_data/generate_2D_agent_based_data.py) · [Run and curate](artifitial_data/segmentation_tracking_2D.py) |
| Track 3D identities from independently segmented planes | [Generate synthetic stacks](artifitial_data/generate_3D_agent_based_data.py) · [Run and curate](artifitial_data/segmentation_tracking_3D.py) |
| Import arrays or native labels from NPY, TIFF and directories | [Five import notebooks](import_segmentation/README.md) |
| Transform intensity, channels or sampling | [Preprocessing notebook index](preprocessing/README.md#notebook-index) |
| Learn temporal tracking | [Complete tracking notebook catalogue](tracking/README.md) |
| Track with mutual nearest neighbors | [Greedy](tracking/greedy.ipynb) |
| Inspect historical Hungarian cost matrices | [Historical Hungarian](tracking/hungarian.ipynb) |
| Compare Greedy, Hungarian and LAP on fixed masks | [Tracking comparison](tracking/tracking_comparison.ipynb) |
| Run native LAP tracking with explicit nonmatches | [Native LAP](tracking/native_assignment.ipynb) |
| Compare native LAP cost terms | [Notebook](tracking/assignment_costs.ipynb) |
| Compare calibrated LAP distance metrics | [Notebook](tracking/assignment_distance_metrics.ipynb) |
| Compare dense and connected-component LAP solvers | [Notebook](tracking/assignment_components.ipynb) |
| Predict native LAP positions with calibrated acquisition times | [Elapsed-time motion](tracking/elapsed_time_motion.ipynb) |
| Inspect conservative native LAP gap reconnection | [Notebook](tracking/gap_reconnection.ipynb) |
| Register native 2D images, 3D stacks or calibrated TIFF acquisitions | [Standalone registration guide and notebooks](registration/README.md) |
| Choose centers for temporal tracking | [Tracking centers notebook](tracking/tracking_centers.ipynb) |
| Choose an association or correction method across Z | [Cross-Z notebooks](concatenation3D/README.md) |
| Segment a field or volume with tiles | [Native and external tiling](tiling/README.md) |
| Run multiple named models and combine sequentially | [Named sources](segmentation/SEGMENTATION_SOURCES.md) · [Sequential operations](segmentation/sequential_segmentation.py) |
| Compare aligned label rasters | [Exact overlap example](segmentation/instance_overlaps.py) · [Overlap reference](segmentation/README.md#exact-instance-overlaps) |
| Combine or refine existing masks | [Complementary](segmentation/COMPLEMENTARY.md) · [Reference consensus](segmentation/REFERENCE_CONSENSUS.md) · [Symmetric consensus](segmentation/SYMMETRIC_CONSENSUS.md) · [Reference refinement](segmentation/REFERENCE_REFINEMENT.md) |
| Filter and edit masks during single-source segmentation | [Postprocessing notebook](analysis/workflow_postprocessing.ipynb) · [Workflow settings](../docs/segmentation.md#single-source-postprocessing) |
| Measure, filter or edit a native label raster | [Standalone analysis notebooks](analysis/README.md#run-the-examples) · [API reference](analysis/API_REFERENCE.md) |
| Analyze local thickness or protrusions | [Thickness calculation](segmentation/README.md#exact-local-thickness) · [Protrusion detection](segmentation/README.md#protrusion-candidates-from-exact-thickness) · [Protrusion recovery](segmentation/README.md#reconnect-protrusion-candidates) |

## Segmentation notebooks

| Method or family | 2D plane workflow | Direct 3D workflow |
| --- | --- | --- |
| Custom callable | [Custom2D](segmentation/custom2D.ipynb) | [Custom3D](segmentation/custom3D.ipynb) |
| Classical | [Watershed2D](segmentation/watershed2D.ipynb), [Sobel2D](segmentation/sobel2D.ipynb) | [Watershed3D](segmentation/watershed3D.ipynb) |
| StarDist | [StarDist2D](segmentation/stardist2D.ipynb) | [3D native tiling in the StarDist guide](tiling/native/README.md) |
| Cellpose | [Cellpose-SAM](segmentation/cellpose2D.ipynb), [DINO](segmentation/cellposeDINO.ipynb), [Checkpoint comparison](segmentation/cellpose_comparison.ipynb) | [3D isotropization with Cellpose](preprocessing/isotropization.ipynb) |
| micro-SAM | [AIS, AMG and APG](segmentation/microsam2D.ipynb) | [AIS](segmentation/microsam3D.ipynb), [Volumetric APG](segmentation/microsam3D_APG.ipynb) |
| InstanSeg and Omnipose | [InstanSeg](segmentation/instanseg2D.ipynb), [Omnipose](segmentation/omnipose2D.ipynb) | — |
| CellSeg3D | — | [SegResNet](segmentation/cellseg3D.ipynb), [WNet3D](segmentation/cellseg3D_WNet.ipynb) |
| PanSeg | — | [PanSeg3D](segmentation/panseg3D.ipynb) |
| CytoNucs | [CytoNucs2D](segmentation/cytonucs2D.ipynb) | [CytoNucs3D](segmentation/cytonucs3D.ipynb) |

Read the [model profiles and setup notes](segmentation/README.md) for
requirements and source instructions. The precomputed outputs illustrate
the data and settings used in the example. Your model version, acquisition
and sampling can change the result.

## Run examples

Open a notebook using Jupyter with the matching qlivecell checkout in the
kernel. Use the repository root or the working directory described in the
notebook. Read the input and checkpoint cells, then restart the kernel and
run the example. The synthetic and import notebooks can be used without
learned-model checkpoints. Several legacy preprocessing notebooks rely on
generated teaching TIFFs before execution. See their
[dataset and checkpoint instructions](preprocessing/README.md#notebook-index).
The weighted cross-Z notebook's final microscopy control requires an
optional zebrafish fixture. [Data preparation](concatenation3D/README.md#microscopy-fixture)

The original teaching script directory is spelled `artifitial_data` in
the repository. The tracking scripts use Cellpose-SAM v2, and the 3D script
segments planes before linking sections across Z. Adjust each script's
input and output locations before running it. Refer to the
[installation guide](../docs/installation.md) for CPU and GPU prerequisites.

Generate the separate challenging 2D teaching series from the repository root:

```bash
python examples/artifitial_data/generate_challenging_2D_agent_based_data.py
```

This requires a fresh destination at
`examples/artifitial_data/data/AGM_2Dexample_challenging`. It writes six
400 × 400 frames, geometric labels and overlap masks. Geometry and
fluorescence use fixed seeds 2026 and 2027, recorded with the other settings
in `dataset.json`. These data have no physical or temporal calibration.
The preprocessing comparisons describe which frame and model checkpoints
they use.
