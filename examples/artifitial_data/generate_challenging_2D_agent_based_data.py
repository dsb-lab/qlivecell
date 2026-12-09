"""Generate a small, reproducible fluorescence movie with geometric truth."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter
from tifffile import imwrite

from qlivecell import agentsim2D


def render_frame(frame, center, scale, brightness, shape, blur_sigma):
    """Render additive disk fluorescence and export unambiguous instance pixels.

    Parameters
    ----------
    frame : dict
        Simulator snapshot with X and Y coordinates and radii in model units.
        Array slots are stable simulated identities across snapshots.
    center : array-like of float
        XY center of the common field in model units.
    scale : float
        Isotropic rendering scale in pixels per model unit.
    brightness : numpy.ndarray
        Preblur fluorescence amplitudes in synthetic detector counts by slot.
    shape : tuple of int
        Output YX dimensions in pixels.
    blur_sigma : float
        Standard deviation of the optical blur in pixels.

    Returns
    -------
    image, labels, overlap : numpy.ndarray
        Aligned YX arrays. Image is uint8 rounded after float convolution
        with reflected boundaries. Labels are uint16 with slot + 1 on
        uniquely covered samples and zero elsewhere. Overlap is uint8
        with value 1 where two or more disks occupy the same pixel center.
    """
    x = (frame["x"] - center[0]) * scale + (shape[1] - 1) / 2
    y = (frame["y"] - center[1]) * scale + (shape[0] - 1) / 2
    radius = frame["r"] * scale
    signal = np.full(shape, 8, dtype=np.float32)
    coverage = np.zeros(shape, dtype=np.uint16)
    labels = np.zeros(shape, dtype=np.uint16)
    for i, (cx, cy, r) in enumerate(zip(x, y, radius)):
        x0, x1 = max(0, int(np.ceil(cx-r))), min(shape[1], int(np.floor(cx+r))+1)
        y0, y1 = max(0, int(np.ceil(cy-r))), min(shape[0], int(np.floor(cy+r))+1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (xx-cx)**2 + (yy-cy)**2 <= r**2
        signal[y0:y1, x0:x1][disk] += brightness[i]
        coverage[y0:y1, x0:x1][disk] += 1
        labels[y0:y1, x0:x1][disk] = i + 1
    overlap = coverage > 1
    labels[overlap] = 0
    image = np.rint(gaussian_filter(signal, blur_sigma)).clip(0, 255).astype(np.uint8)
    return image, labels, overlap.astype(np.uint8)


if __name__ == "__main__":
    path_save = Path(__file__).resolve().parent / "data" / "AGM_2Dexample_challenging"
    seed = 2026
    model = dict(Nmax=128, rinit=1., minit=1., rdiv=.86, sdiv=.52, tdiv=5., mu=2., b=.15, F0=.035)
    h = .03
    record_every = 20
    shape = (400, 400)
    blur_sigma = 1.8
    radius_fraction = .58
    # The force model permits disks to interpenetrate. Use a common smaller
    # fluorescent territory while preserving the simulated radius ratios.
    populations = (75, 88, 98, 108, 118, 128)

    if path_save.exists():
        raise FileExistsError(f"Choose a fresh dataset directory instead of {path_save}.")
    simulation_rng = np.random.default_rng(seed)
    # This simulator creates its own generator and has no seed argument.
    with patch.object(np.random, "default_rng", return_value=simulation_rng):
        simulation = agentsim2D(model, h=h, record_every=record_every)

    frames = simulation["frames"]
    indices = [next(i for i, frame in enumerate(frames) if frame["Ncells"] >= n) for n in populations]
    selected = [frames[i] for i in indices]
    positions = np.concatenate([np.column_stack((frame["x"], frame["y"])) for frame in selected])
    radii = np.concatenate([frame["r"] for frame in selected])[:, None]
    lower = np.min(positions - radii, axis=0)
    upper = np.max(positions + radii, axis=0)
    center = (upper + lower) / 2
    scale = np.min((np.array(shape)[::-1] - 36) / (upper - lower))

    fluorescence_rng = np.random.default_rng(seed + 1)
    brightness = np.exp(fluorescence_rng.uniform(np.log(12), np.log(156), model["Nmax"]))

    (path_save / "ground_truth").mkdir(parents=True, exist_ok=False)
    (path_save / "overlap").mkdir(exist_ok=False)
    observations = []
    for t, (index, frame) in enumerate(zip(indices, selected)):
        rendered_frame = dict(frame, r=frame["r"] * radius_fraction)
        image, labels, overlap = render_frame(rendered_frame, center, scale, brightness, shape, blur_sigma)
        if len(np.unique(labels[labels > 0])) != frame["Ncells"]:
            raise ValueError(f"Frame {t} contains a cell with no exclusively occupied pixels.")
        filename = f"t{t:04d}.ome.tif"
        for array, path in ((image, path_save), (labels, path_save / "ground_truth"),
                            (overlap, path_save / "overlap")):
            with (path / filename).open("xb") as output:
                imwrite(output, array, ome=True, photometric="minisblack", metadata={"axes": "YX"})
        observations.append(dict(filename=filename, simulation_snapshot=index, cells=frame["Ncells"],
                                 foreground_pixels=int(np.count_nonzero(labels) + overlap.sum()),
                                 overlap_pixels=int(overlap.sum()), x=frame["x"].tolist(),
                                 y=frame["y"].tolist(), radius=frame["r"].tolist()))
    info = dict(seed=seed, fluorescence_seed=seed+1, model=model, h=h, record_every=record_every,
                shape=shape, center=center.tolist(), scale_px_per_model_unit=float(scale),
                blur_sigma_px=blur_sigma, radius_fraction=radius_fraction, background_counts=8,
                amplitudes_counts=brightness.tolist(), observations=observations)
    with (path_save / "dataset.json").open("x") as output:
        json.dump(info, output, indent=2)
