"""Combine independent plane and volume predictions on a synthetic native grid."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy import ndimage as ndi
import tifffile

from qlivecell import cellSegTrack


def segment_plane(image, threshold):
    """Segment bright connected components in one prepared CYX plane."""
    return ndi.label(image[0] > threshold)[0]


def segment_volume(image, threshold):
    """Segment bright connected components in one prepared ZCYX volume."""
    return ndi.label(image[:, 0] > threshold)[0]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True, help="New directory for example data and results.")
args = parser.parse_args()
args.output.mkdir()
image = np.full((3, 3, 2, 45, 59), 25, dtype=np.uint16)
z, y, x = np.ogrid[:3, :45, :59]
for t in range(3):
    left = ((z - 1) / 1.65)**2 + ((y - 14) / 7)**2 + ((x - 16 - t) / 7)**2 <= 1
    right = ((z - 1) / 1.65)**2 + ((y - 30) / 6)**2 + ((x - 40 + t) / 7)**2 <= 1
    image[t, :, 0][left] = 1700
    image[t, :, 1][left | right] = 3300
source = args.output/"native.ome.tif"
tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})

configuration = [
    dict(name="planes", method="custom2D", model=segment_plane, input_channels=[0], threshold=750,
         concatenation3D_args={"distance_th_units": "um", "distance_th": 3.}),
    dict(name="volume", method="custom3D", model=segment_volume, input_channels=[1], threshold=750,
         preprocessing_args=[{"method": "gaussian", "scope": "volume", "sigma": .5, "sigma_units": "px"}]),
]
operation = dict(inputs=["planes", "volume"], output="final", overlap_threshold=.5)
results = []
for title, strategy in (
    ("Complementary", dict(method="complementary")),
    ("Reference consensus", dict(method="consensus", mode="reference", min_agreement=2)),
    ("Symmetric consensus", dict(method="consensus", mode="symmetric", min_agreement=2)),
):
    destination = args.output/title.lower().replace(" ", "-")
    tracker = cellSegTrack(source, str(destination), segmentation_args=configuration,
                           analysis_channel=1, calibration={"voxel_size_um": [1.8, .6, .9]},
                           combined_segmentation_args={**operation, **strategy})
    tracker.run()
    reopened = cellSegTrack(source, str(destination))
    reopened.load()
    assert reopened._seg_args["model"] is None
    labels = np.load(destination/"0.npy")
    results.append((title, labels[1]))
    print(f"{title} · {len(reopened.jitcells)} tracked instances reopened.")

fig, axes = plt.subplots(1, 5, figsize=(14, 3.1), layout="constrained")
for ch in range(2):
    axes[ch].imshow(image[0, 1, ch], cmap="gray")
    axes[ch].set_title(f"Native channel {ch}")
for ax, (title, labels) in zip(axes[2:], results):
    ax.imshow(labels, cmap=ListedColormap(["#efefef", "#4b8cb0", "#ce7e4c"]), vmin=0, vmax=2)
    ax.set_title(title)
for ax in axes:
    ax.set_axis_off()
fig.suptitle("First time point · native XY section through combined volume labels")
fig.savefig(args.output/"combined-native-section.png", dpi=150)
plt.show()
