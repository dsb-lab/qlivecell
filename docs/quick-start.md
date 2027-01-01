# Quick start

## Run a model-free movie

If you want a small reproducible input, run this code in a new working directory. It creates `movie.tif` with two 64 × 72 fluorescence images in TYX order. Counts are 100 inside the generated cells and zero outside. Each cell moves one native pixel along X. No physical calibration is assumed.

```python
from pathlib import Path

import numpy as np
from tifffile import imwrite

assert not Path("movie.tif").exists()
y, x = np.ogrid[:64, :72]
movie = np.zeros((2, 64, 72), dtype=np.uint16)
for t in range(2):
    for cy, cx in [(18, 19), (42, 48)]:
        mask = (y - cy)**2 + (x - cx - t)**2 <= 7**2
        movie[t][mask] = 100
imwrite("movie.tif", movie, metadata={"axes": "TYX"}, photometric="minisblack")
```

Select `watershed2D` with a threshold in the image's intensity units. Use native pixel-based tracking for these synthetic frames. A real multichannel acquisition also needs explicit source and analysis channels. Use a fresh results directory for a new run.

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

`run()` segments, tracks when the experiment has at least two observations, and loads the resulting experiment. Use `segment()` and `track()` independently to inspect segmentation before computing temporal associations. Keep the source TIFF and its results directory. A loaded experiment can be curated through [the Matplotlib interface](tracking-and-curation.md#inspect-and-correct).

## Reopen saved results

```python
reopened = cellSegTrack("movie.tif", "results", batch_args={"axes": "TYX"})
reopened.load()
```

Reopening uses saved labels, the original intensities and the recorded source association. It does not initialize a segmentation model. `plot()` starts the interactive correction view with save-on-close behavior. Use a separate copy of the results when learning corrections.

## Import native labels instead of running a model

For the synthetic example, use the generated foreground as an external mask source. The example labels each pair of disconnected objects independently in each observation.

```python
from scipy.ndimage import label

external = [label(frame > 60)[0] for frame in movie]
imported = cellSegTrack("movie.tif", "imported-results", batch_args={"axes": "TYX"})
mapping = imported.import_segmentation(external, axes="YX")
imported.load()
```

For arrays, NPY, TIFF and segmentation directories, use labels that already match the native image grid. Choose `label_scope="track"` when the external IDs already encode temporal identities. [Import guide](../examples/import_segmentation/README.md) · [Next examples](../examples/README.md)
