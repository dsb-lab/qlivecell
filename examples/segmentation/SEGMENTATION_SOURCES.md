# Named segmentation sources

`cellSegTrack` accepts its ordinary segmentation dictionary or a list containing
one named source. Both forms use the same segmentation, tracking and reopening
workflow. The source name identifies the configuration in list mode. Saved
segmentations use the usual native labels, filenames and metadata.

```python
import numpy as np
from scipy import ndimage as ndi

from qlivecell import cellSegTrack


def segment_plane(image, *, threshold):
    foreground = image[0] > threshold
    return ndi.label(foreground)[0].astype(np.int32)


tracker = cellSegTrack(
    image_path,
    results_path,
    analysis_channel=1,
    segmentation_args=[
        {
            "name": "fluorescent_cells",
            "method": "custom2D",
            "model": segment_plane,
            "input_channels": [2],
            "threshold": 0.4,
            "preprocessing_args": [
                {"method": "minmax_normalizer", "scope": "plane"},
            ],
            "concatenation3D_args": {
                "distance_th_units": "px",
                "distance_th": 3.0,
            },
        },
    ],
)
tracker.run()
```

This example uses original source channel 2 for segmentation, original source
channel 1 for native intensity-weighted analysis, and plane-wise normalization.
The illustrative threshold is in the prepared intensity range of 0 to 1.
For the ordinary dictionary form, put the segmentation method, model and its
arguments in `segmentation_args` and pass the preprocessing and cross-Z settings
as separate constructor arguments.

In list mode, give each source a unique nonblank string name. Names are matched
exactly and are case-sensitive. Put `preprocessing_args` and
`concatenation3D_args` in the named dictionary. Put optional `tiling_args` inside the named source as well. Omit top-level
tiling. Empty top-level preprocessing and cross-Z settings can be omitted. A nonempty top-level setting conflicts with list mode, including when
its value agrees with the local setting. Direct 3D inference retains its
ordinary handling of cross-Z settings. Loaded models and custom callables are
used by reference. Existing dictionary-mode backend keywords remain available.

Keep analysis-channel selection, calibration, tracking, batch and display
settings at experiment level. The singleton's `compute_center_method` supplies
the experiment-wide convention through the existing segmentation setting.

## Combine named sources

With multiple named sources, specify a combination operation or a sequence of
operations. Pass a single operation directly as a dictionary or wrap it in a
one-element list. Put complementary and consensus inputs in explicit priority
order and supply a distinct output name and the standalone combination parameters.

```python
tracker = cellSegTrack(
    image_path,
    results_path,
    analysis_channel=1,
    calibration={"voxel_size_um": (1.8, 0.6, 0.9)},
    segmentation_args=[
        {
            "name": "planes",
            "method": "custom2D",
            "model": segment_plane,
            "threshold": 550,
            "input_channels": [0],
            "concatenation3D_args": {"distance_th_units": "um", "distance_th": 3.0},
        },
        {
            "name": "volume",
            "method": "custom3D",
            "model": segment_volume,
            "threshold": 550,
            "input_channels": [2],
        },
    ],
    combined_segmentation_args={
        "method": "complementary",
        "inputs": ["planes", "volume"],
        "output": "final",
        "overlap_threshold": 0.5,
    },
)
tracker.run()
```

For consensus, use `method="consensus"` with `mode="reference"` or
`mode="symmetric"` and an explicit `min_agreement`. The values and geometry
rules are those of the standalone combination methods. Distinct names can
use the same initialized model with different parameters. A consensus
operation cannot repeat a name. An empty successful prediction participates
as supplied and does not lower `min_agreement`. A backend error aborts the
experiment and includes the source name and acquisition index.

Source-local preprocessing and cross-Z settings are resolved against one
native acquisition and calibration. All sources use the same effective
center convention. An omitted `compute_center_method` uses the ordinary
weighted centroid default. Direct 3D sources already have volume identities.
Temporal backgrounds for every source are prepared before the first
inference. For each observation, models run in the declared source order.
The explicit `inputs` list controls the combination priority after native-grid
reconstruction and cross-Z association.

Combined segmentation requires an empty results directory apart from an
empty backup folder. It stages the final native raster for each observation
and publishes metadata last. It saves one uint16 raster per acquisition
index. Prediction rasters are released after their last consumer. Operation reports
are released after each operation. The output name identifies the operation in progress
messages. The ordinary final filenames and metadata format remain in use.

`segment()` writes the results and refreshes the experiment metadata. It
keeps the existing image and active-cell state. Call `load()` to initialize
the batch for visualization or `track()` to track the combined results.
`run()` performs segmentation, tracking where applicable, and loading.
A failed combined segmentation keeps the previous active state and discards
its staged results. Reopening requires the original acquisition and saved
results. Create the reopening tracker without segmentation models.

The [executable synthetic example](multi_model_segmentation.py) compares
complementary and both consensus methods, tracks the final results and
reopens them without the predictors.

### Sequential operations and reference-guided refinement

Pass operations as a list in execution order. Each operation references named
sources or earlier outputs. Every source and intermediate output must contribute
to the final output. The last operation supplies the saved raster regardless of
its name. The dictionary shorthand also accepts one refinement operation.

For a single-plane acquisition, this sequence refines the `sobel` prediction
against `cellpose` in native pixels before adding detections from `stardist`.
The final consensus prioritizes the complementary result and allows its inputs
to share source predictions. Agreement among related predictions is geometric
evidence and can reflect shared errors.

```python
combined_segmentation_args = [
    {
        "method": "refinement",
        "target": "sobel",
        "reference": "cellpose",
        "output": "refined_sobel",
        "overlap_threshold": 0.5,
        "max_erosion_px": 4,
        "boundary_tolerance_px": 1,
        "on_failure": "keep",
    },
    {
        "method": "complementary",
        "inputs": ["refined_sobel", "stardist"],
        "output": "filled",
        "overlap_threshold": 0.5,
    },
    {
        "method": "consensus",
        "inputs": ["filled", "cellpose", "stardist"],
        "output": "selected",
        "mode": "symmetric",
        "overlap_threshold": 0.5,
        "min_agreement": 2,
    },
]
```

Refinement uses unique reciprocal matches at the specified overlap threshold.
The standalone refinement QC and failure policies also apply in the workflow.
`on_failure="keep"` preserves unmatched or failed targets. `"reject"` removes
them. Time-dependent `pairs` are outside the workflow interface.

For a multi-plane acquisition, use `max_erosion_um` and `boundary_tolerance_um`.
Optional border screening uses `border_margin_um`. qlivecell obtains ZYX voxel
spacing from the experiment and requires complete native spatial calibration.
Supply manual calibration through the experiment's `calibration` argument when
it is missing from the TIFF. Refinement operates on volumetric instance masks
after native-grid reconstruction and any configured cross-Z association.

Optional `protrusion_recovery_args` uses the standalone geometry-based method.
Supply `max_radius_px`, `min_body_distance_px`, and `max_bridge_length_px` for
single-plane data, or the corresponding `_um` keys for volumetric data.
Recovery is limited to the current target's original ownership at that step.
Earlier removal of foreground from that target cannot be undone by this step.
Nested recovery `on_failure` controls whether a failed recovered proposal is
kept or the accepted contraction is retained. The standalone refinement guide
in the [segmentation README](README.md) defines the thresholds and QC.

The [Sobel–Cellpose–StarDist example](sequential_segmentation.py) uses the
repository's synthetic fluorescence teaching image and existing local
`cpsam_v2` and `2D_versatile_fluo` models. It displays the three source masks,
refinement, complementary result and final consensus. Separate diagnostic
predictions verify exact standalone composition. The workflow saves only the
final segmentation, which the example reopens without models. The instance
counts describe one crop and do not establish segmentation accuracy.
