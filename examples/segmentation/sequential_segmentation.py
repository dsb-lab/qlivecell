"""Run Sobel, Cellpose and StarDist on one synthetic fluorescence teaching crop."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from cellpose.models import CellposeModel
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import mark_boundaries
from stardist.models import StarDist2D
import tifffile

from qlivecell import cellSegTrack, combine_segmentations, refine_segmentation_to_reference


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--image", type=Path, default=Path(__file__).resolve().parents[1]
                    / "artifitial_data/data/AGM_2Dexample_challenging/t0005.ome.tif")
parser.add_argument("--cellpose-weights", type=Path, required=True, help="Existing Cellpose cpsam_v2 checkpoint.")
parser.add_argument("--stardist-model", type=Path, required=True, help="Existing StarDist 2D_versatile_fluo directory.")
parser.add_argument("--output", type=Path, required=True, help="New directory for example results and figure.")
args = parser.parse_args()

# Use the fixed central crop from the 2D fluorescence teaching image at observation 5.
original = args.image.read_bytes()
frame = tifffile.imread(args.image)
if frame.ndim != 2 or min(frame.shape) < 192:
    raise ValueError("The teaching example requires one YX image at least 192 pixels on each axis.")
y0, x0 = (frame.shape[0] - 192) // 2, (frame.shape[1] - 192) // 2
image = frame[y0:y0 + 192, x0:x0 + 192]
args.output.mkdir()
source = args.output / "teaching-crop.ome.tif"
tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "YX"})

cellpose = CellposeModel(gpu=False, pretrained_model=str(args.cellpose_weights), use_bfloat16=False)
stardist = StarDist2D(None, name=args.stardist_model.name, basedir=str(args.stardist_model.parent))
print("Cellpose device", cellpose.device)
sources = [
    dict(name="sobel", method="sobel2D", input_channels=[0], low_threshold=.01, high_threshold=.05,
         min_component_area=10, preprocessing_args=[dict(method="dtype_range_to_float32", scope="plane")]),
    dict(name="cellpose", method="cellpose2D", model=cellpose, input_channels=[0], min_size=15, batch_size=1),
    dict(name="stardist", method="stardist2D", model=stardist, input_channels=[0],
         preprocessing_args=[dict(method="stardist_normalizer", scope="plane")]),
]
operations = [
    dict(method="refinement", target="sobel", reference="cellpose", output="refined_sobel",
         max_erosion_px=4, boundary_tolerance_px=1, overlap_threshold=.5, on_failure="keep"),
    dict(method="complementary", inputs=["refined_sobel", "stardist"], output="filled", overlap_threshold=.5),
    dict(method="consensus", inputs=["filled", "cellpose", "stardist"], output="selected",
         mode="symmetric", overlap_threshold=.5, min_agreement=2),
]

# The public workflow saves the last result only. Reopen without models.
destination = args.output / "workflow"
tracker = cellSegTrack(source, str(destination), segmentation_args=sources, combined_segmentation_args=operations)
start = perf_counter()
tracker.run()
workflow_seconds = perf_counter() - start
reopened = cellSegTrack(source, str(destination))
reopened.load()
assert reopened._seg_args["model"] is None
saved = np.load(destination / "0.npy", allow_pickle=False)
assert {file.name for file in destination.iterdir()} == {"0.npy", "metadata.json", "backup"}
np.testing.assert_array_equal(reopened.hyperstack[0, 0, 0], image)

# For comparison, generate separate ordinary predictions and apply the standalone functions.
# These diagnostic copies are explicit example outputs, separate from the workflow directory.
labels = {}
for settings in sources:
    config = dict(settings)
    name = config.pop("name")
    preprocessing = config.pop("preprocessing_args", None)
    single = args.output / "independent" / name
    single.parent.mkdir(exist_ok=True)
    analysis = cellSegTrack(source, str(single), segmentation_args=config, preprocessing_args=preprocessing)
    analysis.segment()
    labels[name] = np.load(single / "0.npy", allow_pickle=False)[0]

refinement = dict(operations[0])
for key in ("method", "target", "reference", "output"):
    refinement.pop(key)
labels["refined_sobel"], refinement_report = refine_segmentation_to_reference(
    labels["sobel"], labels["cellpose"], **refinement,
)
for operation in operations[1:]:
    config = dict(operation)
    output = config.pop("output")
    inputs = [labels[name][None] for name in config.pop("inputs")]
    result, report = combine_segmentations(inputs, **config)
    labels[output] = result[0]
np.testing.assert_array_equal(saved[0], labels["selected"].astype(np.uint16), strict=True)
assert original == args.image.read_bytes()
assert len(reopened.jitcells) == np.count_nonzero(np.unique(saved))

names = ["sobel", "cellpose", "stardist", "refined_sobel", "filled", "selected"]
titles = ["Sobel", "Cellpose", "StarDist", "Refined Sobel", "Complementary", "Final consensus"]
counts = [np.count_nonzero(np.unique(labels[name])) for name in names]
for title, count in zip(titles, counts):
    print(f"{title} · {count} instances")
changed = sum(row["contraction_applied"] for row in refinement_report["instances"].values())
print(f"Positive-radius contractions {changed}; workflow and first load {workflow_seconds:.2f} s")
print(f"Native crop origin YX {(y0, x0)}; original SHA-256 {sha256(original).hexdigest()}")
print("Final raster reproduced by standalone composition and reopened without models.")
with (args.output / "stages.csv").open("w") as file:
    writer = csv.writer(file)
    writer.writerow(["stage", "instances", "foreground_pixels", "native_raster_sha256"])
    for name, count in zip(names, counts):
        writer.writerow([name, count, np.count_nonzero(labels[name]), sha256(labels[name].tobytes()).hexdigest()])

fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
limits = float(image.min()), float(image.max())
background = (image.astype(float) - limits[0]) / (limits[1] - limits[0]) if limits[1] > limits[0] else np.zeros(image.shape)
axes[0, 0].imshow(background, cmap="gray", vmin=0, vmax=1)
axes[0, 0].set_title("Original fluorescence")
positions = list(axes[0, 1:]) + list(axes[1, 1:])
for axis, name, title, count in zip(positions, names, titles, counts):
    color = (0.25, 0.82, 0.95) if name in names[:3] else (1., 0.68, 0.24)
    axis.imshow(mark_boundaries(background, labels[name], color=color, mode="inner"))
    axis.set_title(f"{title} · {count} instances")
for axis in axes.flat:
    axis.set_axis_off()
fig.suptitle("One synthetic fluorescence crop · source predictions and sequential operations")
fig.savefig(args.output / "sequential-native-section.png", dpi=150)
plt.show()
