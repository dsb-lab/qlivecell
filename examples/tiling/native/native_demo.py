"""Teaching section and display geometry for the two native tiling notebooks."""

from pathlib import Path
import sys

import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "concatenation3D"))

from tissue_demo import draw_surface, display_ids, extent, COLORS, NORM, tissue


def teaching_section():
    """Sample the established five-cell scene and add a background margin."""
    image, truth, spacing = tissue()
    z = 10
    repeats = 4
    signal = np.repeat(np.repeat(image[z], repeats, axis=0), repeats, axis=1)
    reference = np.repeat(np.repeat(truth[z], repeats, axis=0), repeats, axis=1)
    margin = ((42, 42), (8, 8))
    signal = np.pad(signal, margin, constant_values=7)
    reference = np.pad(reference, margin)
    return truth, spacing, z, signal, reference, tuple(s / repeats for s in spacing[-2:])


def star_regions(model, prepared, n_tiles):
    """Read StarDist 0.9.2's own input and output-core slices for display."""
    setup = model._predict_setup(prepared, "YX", None, n_tiles, False, {})
    tile_generator, _, _ = setup[-1]()
    regions = []
    for tile, source, destination in tile_generator:
        core = [(s.start, s.stop) for s in destination[:2]]
        start_y = destination[0].start - source[0].start
        start_x = destination[1].start - source[1].start
        footprint = [(start_y, start_y + tile.shape[0]), (start_x, start_x + tile.shape[1])]
        regions.append((core, footprint))
    return regions


def cellpose_regions(shape, overlap):
    """Read overlapping windows from Cellpose 4.2.1.1 at scale one."""
    from cellpose.transforms import get_pad_yx, make_tiles

    side = 256
    y0, y1, x0, x1 = get_pad_yx(*shape, min_size=(side, side))
    blank = np.zeros((1, shape[0] + y0 + y1, shape[1] + x0 + x1), dtype=np.float32)
    _, ys, xs, _, _ = make_tiles(blank, bsize=side, tile_overlap=overlap)
    return [((y[0] - y0, y[1] - y0), (x[0] - x0, x[1] - x0)) for y, x in zip(ys, xs)]


def draw_region(ax, region, shape, spacing, color, linestyle, alpha=1):
    """Draw a pixel-boundary rectangle clipped to the acquired teaching image."""
    (y0, y1), (x0, x1) = region
    y0, y1 = max(0, y0), min(shape[0], y1)
    x0, x1 = max(0, x0), min(shape[1], x1)
    py, px = spacing
    ax.add_patch(Rectangle(((x0 - .5) * px, (y0 - .5) * py),
                           (x1 - x0) * px, (y1 - y0) * py,
                           fill=False, edgecolor=color, linestyle=linestyle,
                           linewidth=1.3, alpha=alpha))


def show_labels(ax, labels, reference, spacing, title):
    ax.imshow(display_ids(labels, reference), cmap=COLORS, norm=NORM, origin="lower",
              interpolation="nearest", extent=extent(reference.shape, spacing))
    ax.set(title=title, xlabel="X (µm)", ylabel="Y (µm)")
