"""Small deterministic masks and display helpers for the analysis examples."""
import os
from pathlib import Path
import tempfile

import numpy as np


def output_directory():
    path = Path(os.environ.get("QLIVECELL_ANALYSIS_FIGURES",
                               Path(tempfile.gettempdir()) / "qlivecell-analysis-figures"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def extent(shape, spacing):
    height, width = shape
    dy, dx = spacing
    return (0, width * dx, height * dy, 0)


def overlay(ax, image, labels, spacing, *, alpha=.65):
    bounds = extent(image.shape, spacing)
    ax.imshow(image, cmap="gray", extent=bounds, interpolation="none")
    colors = labels % 20
    ax.imshow(np.ma.masked_where(labels == 0, colors), cmap="tab20", vmin=0, vmax=19,
              extent=bounds, alpha=alpha, interpolation="none")
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")


def tissue():
    """Six ellipsoidal cells and simulated heterogeneous fluorescence."""
    spacing = (1.25, .48, .55)
    shape = (19, 85, 95)
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    labels = np.zeros(shape, np.uint16)
    rng = np.random.default_rng(42)
    image = rng.normal(.1, .02, shape)
    cells = [(6, 24, 21, 4, 12, 13), (11, 24, 49, 5, 10, 11),
             (8, 24, 78, 4, 9, 10), (8, 53, 26, 6, 11, 13),
             (11, 55, 59, 5, 13, 10), (7, 67, 82, 4, 10, 9)]
    for label, (cz, cy, cx, rz, ry, rx) in enumerate(cells, start=1):
        radius_squared = ((z - cz) / rz)**2 + ((y - cy) / ry)**2 + ((x - cx) / rx)**2
        mask = (radius_squared <= 1) & (labels == 0)
        labels[mask] = label
        image[mask] += (.32 + .04 * label + .4 * np.exp(-3 * radius_squared[mask])
                        + .14 * np.sin(.35 * x + .2 * y)[0][np.nonzero(mask)[1:]])
    return image, labels, spacing


def debris_field():
    """Sixty ellipsoidal nuclei, thirty small detections and known identities."""
    spacing = (.5, .5)
    shape = (210, 270)
    rng = np.random.default_rng(86)
    y, x = np.ogrid[:shape[0], :shape[1]]
    labels = np.zeros(shape, np.uint16)
    image = rng.normal(.08, .02, shape)
    debris = set()
    order = rng.permutation(90)
    for position in range(90):
        row, column = divmod(position, 10)
        label = position + 1
        cy = 12 + row * 23 + rng.uniform(-1.5, 1.5)
        cx = 13 + column * 27 + rng.uniform(-1.5, 1.5)
        if order[position] < 30:
            ry, rx = rng.uniform(1.7, 3.8, 2)
            debris.add(label)
        else:
            ry, rx = rng.uniform(5.5, 8.6, 2)
        r2 = ((y - cy) / ry)**2 + ((x - cx) / rx)**2
        mask = r2 <= 1
        labels[mask] = label
        image[mask] += .35 + .38 * np.exp(-4 * r2[mask])
    return image, labels, spacing, debris


def irregular_plane():
    """Nearby nuclei with a fragment, a cavity, and an independent nested ID."""
    spacing = (.55, .55)
    y, x = np.ogrid[:90, :140]
    left = ((y - 43) / 22)**2 + ((x - 42) / 23)**2 <= 1
    right = ((y - 45) / 19)**2 + ((x - 90) / 20)**2 <= 1
    labels = np.zeros((90, 140), dtype=np.uint16)
    left &= ~((y - 43)**2 + (x - 41)**2 <= 9)
    right &= ~((y - 48)**2 + (x - 89)**2 <= 24)
    labels[left] = 3
    labels[right] = 9
    labels[(y - 48)**2 + (x - 89)**2 <= 4] = 18
    labels[(y - 74)**2 + (x - 31)**2 <= 4] = 3
    labels[(y - 17)**2 + (x - 128)**2 <= 12**2] = 25
    labels[44:46, 61:68] = 3
    rng = np.random.default_rng(42)
    image = rng.normal(.12, .02, labels.shape) + (labels > 0) * (.46 + .08 * np.sin(x / 4))
    return image, labels, spacing
