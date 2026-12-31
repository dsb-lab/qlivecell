# Standalone segmentation analysis

Use `qlivecell.analysis` with integer YX or ZYX label rasters from any segmentation workflow. Background is zero. Retain the identity mapping by keeping the original label values in your working arrays.

```python
from qlivecell.analysis import filter_instances, measure_instances, select_instance_ids

measurements = measure_instances(labels, properties="area", spacing=(0.5, 0.5))
keep = select_instance_ids(measurements, {"area": (12, None)})
filtered = filter_instances(labels, keep)
```

This example keeps YX instances of at least 12 µm² when lateral samples are 0.5 µm apart. See the [API reference](API_REFERENCE.md) for ZYX measurements, statistics, calibrated morphology, shell ownership and ID edits.

## Run the examples

Open a notebook in a Python environment with qlivecell and Jupyter. Run it from this directory so it can load `teaching_data.py`. The first six notebooks generate synthetic tissue locally. Four also load included [public microscopy excerpts](data/README.md) to show measurements, threshold selection, morphology and ring geometry. No trained model is needed for these six notebooks. The cleanup notebook falls back to synthetic tissue. To reproduce its executed microscopy example, set `QLIVECELL_ANALYSIS_DATA` to the directory containing the frozen `mouse-stardist.npz` data with fields `image`, `whole` and `spacing`. The [NIS3D source dataset](https://zenodo.org/records/11456029) supplies the raw microscopy. The displayed crop uses Z index 34, Y 992:1312 and X 736:1056 at 1 µm lateral sampling. `whole` is the frozen aligned StarDist prediction used by the model-tiling comparison. A different prediction can change the demonstration cutoff and retained IDs.

Figures are displayed inline. Set `QLIVECELL_ANALYSIS_FIGURES` to save a second copy in a chosen output directory. By default they are saved in `qlivecell-analysis-figures` under the system temporary directory.

1. [Instance size and shape measurements](01_instance_measurements.ipynb)
2. [Manual, KDE and GMM debris thresholds](02_debris_thresholds.ipynb)
3. [Border and connectivity filtering](03_border_and_connectivity.ipynb)
4. [Calibrated morphological operations](04_morphology.ipynb)
5. [Fragment removal and hole filling](05_fragments_and_holes.ipynb)
6. [Rings, shells and cytoplasmic proxy regions](06_rings_and_shells.ipynb)
7. [Exploratory segmentation cleanup](07_exploratory_cleanup.ipynb)

## Postprocessing within segmentation

[Workflow postprocessing](workflow_postprocessing.ipynb) shows 2D and 3D native-grid filtering and morphology, including how source filters change multi-source combination. See [single-source settings](../../docs/segmentation.md#single-source-postprocessing) and [multi-source settings](../../docs/segmentation.md#multi-source-and-final-output-postprocessing).

## Explore thresholds on saved results

[Threshold exploration](threshold_exploration.ipynb) reads saved 2D and 3D results. Configure the original microscopy and result paths, measure and pool selected observations, then preview manual bounds on aligned fluorescence. The notebook can import the filtered masks into a separate experiment for model-free opening, tracking and curation. The included demos use synthetic input or the [existing microscopy excerpts](data/README.md).
