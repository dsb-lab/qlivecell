# qlivecell

qlivecell is open-source Python software for segmenting, tracking and curating individual cells and other biological structures in multichannel microscopy. It works with 2D images, 3D stacks and time-lapse acquisitions. Start with your images or import labels computed with another tool. The [tracking guide](docs/tracking-and-curation.md) covers Greedy, historical Hungarian and native Linear Assignment Problem (LAP) tracking.

![Original and reconstructed identities in a five-cell synthetic tissue](docs/figures/native-volume-reconstruction.png)

*Independent 2D tile predictions are stitched and linked into a native 3D segmentation in the [external tiling tutorial](examples/tiling/external_tiling_2D.ipynb). The figure uses synthetic tissue.*

## What you can do

- Prepare model inputs with intensity corrections, channel transforms and spatial resampling.
- Segment in 2D or 3D with Cellpose, StarDist and other supported methods. Link 2D sections across Z or use tiling on larger inputs. [Segmentation backend catalogue](docs/segmentation.md#select-a-source-and-method)
- Import external labels, compare native masks, combine predictions from multiple models and refine instances against a reference.
- Track instances across observations, inspect masks against the original images and manually correct positions, identities and event annotations.

Use `qlivecell.analysis` to measure and filter instances, explore size thresholds, edit masks and derive sampling regions on the native grid. [API reference](examples/analysis/API_REFERENCE.md) · [Educational notebooks](examples/analysis/README.md#run-the-examples)

Use `qlivecell.registration` to estimate subpixel translations on equal native 2D and 3D grids, compose pull maps and register calibrated TIFF acquisitions. Optional estimators include VT, SimpleITK and experimental deformable methods. Transform bundles can be saved independently of resampled images. [Registration guide and notebooks](examples/registration/README.md)

## Install from a checkout

Use Python 3.11 or later in a dedicated environment.

```bash
python -m pip install .
```

The example below runs with the base dependencies. See the [installation guide](docs/installation.md) for segmentation models, CPU and GPU profiles, and Qt or Napari.

## Segment and track a movie

This example starts with a single-channel TIFF movie arranged as TYX. Watershed uses an intensity cutoff of 60 in the image's units, and tracking distances are in native pixels. Set both for your acquisition.

```python
from qlivecell import cellSegTrack

experiment = cellSegTrack(
    "movie.tif",
    "results",
    batch_args={"axes": "TYX"},
    segmentation_args={"method": "watershed2D", "threshold": 60},
    tracking_args={"method": "greedy", "lateral_distance_units": "px"},
)
experiment.run()
```

Use `experiment.plot()` to inspect and curate the loaded results. To reopen saved masks without inference, construct a tracker with the same input TIFF and input settings, then call `load()`. See the [complete quick start](docs/quick-start.md).

## Learn and contribute

- [Documentation](docs/README.md) covers image axes and calibration, segmentation settings, saved experiments and troubleshooting.
- [Examples and notebooks](examples/README.md) provide model-free tutorials and learned-model comparisons.
- Report reproducible problems or discuss changes on the [issue tracker](https://github.com/dsb-lab/qlivecell/issues). See [AGENTS.md](AGENTS.md) for development and validation conventions.

**Citation.** Dynamical Systems Biology lab at UPF. *qlivecell* (software). Include the version or exact Git revision used in your analysis and cite any segmentation models or checkpoints separately. [Software repository](https://github.com/dsb-lab/qlivecell)

**License.** [MIT](LICENSE).
