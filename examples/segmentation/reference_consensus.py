"""Show reference-based consensus on planted labels or aligned predictions."""

import argparse
from pathlib import Path
from pprint import pprint

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from qlivecell import combine_segmentations, compute_instance_overlaps


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("paired_rasters", nargs="?", type=Path,
                    help="Saved NPZ containing Cellpose-SAM_usual and StarDist2D_usual")
parser.add_argument("--output", type=Path, default=Path("reference_consensus.png"))
args = parser.parse_args()
threshold = .5

if args.paired_rasters is None:
    # Each rectangle is one planted native-grid instance. Ref 40 is spurious
    # and truth 80 is missing from the reference. Ref 10 contains a hole.
    reference = np.zeros((68, 104), dtype=np.uint16)
    reference[8:24, 8:24] = 10
    reference[13:18, 13:18] = 0
    reference[8:24, 32:48] = 20
    reference[8:24, 56:72] = 30
    reference[8:24, 80:96] = 40
    reference[42:58, 8:24] = 50
    reference[42:58, 32:48] = 60
    reference[42:58, 56:72] = 70
    truth = reference.copy()
    truth[truth == 40] = 0
    truth[42:58, 80:96] = 80

    # Support 1 splits 50 and supplies a detection outside the reference.
    support1 = np.where(np.isin(reference, [10, 20]), reference, 0)
    support1[42:58, 8:16] = 5
    support1[42:58, 16:24] = 6
    support1[42:58, 80:96] = 1

    # Support 2 merges 60 and 70 into one instance.
    support2 = np.where(np.isin(reference, [10, 30]), reference, 0)
    support2[42:58, 32:72] = 2
    inputs = [reference, support1, support2]
else:
    # Both archived rasters describe the same 400 by 400 native teaching frame.
    with np.load(args.paired_rasters, allow_pickle=False) as data:
        reference = data["Cellpose-SAM_usual"]
        support1 = data["StarDist2D_usual"]
    print("Paired prediction input", args.paired_rasters)
    inputs = [reference, support1]

combined, report = combine_segmentations(
    inputs, method="consensus", mode="reference", overlap_threshold=threshold, min_agreement=2,
)

# Check exact reference geometry and mark each reference footprint by outcome.
decisions = np.zeros(reference.shape, dtype=np.uint8)
for label, record in report["reference_instances"].items():
    footprint = reference == label
    output_id = record["output_id"]
    if output_id is None:
        decisions[footprint] = 2
        assert np.all(combined[footprint] == 0)
    else:
        decisions[footprint] = 1
        np.testing.assert_array_equal(combined == output_id, footprint)
print("Method and mode", report["method"], report["mode"])
print("Overlap threshold", report["overlap_threshold"])
print("Reference and consensus counts", len(report["reference_instances"]), report["instance_count"])

if args.paired_rasters is None:
    unanimous, unanimous_report = combine_segmentations(
        inputs, method="consensus", overlap_threshold=threshold, min_agreement=3,
    )
    complementary, _ = combine_segmentations(inputs, method="complementary", overlap_threshold=threshold)
    print("Unanimous count", unanimous_report["instance_count"])
    pprint(report, sort_dicts=False)

    # Exact-mask scoring is possible because truth uses the planted footprints.
    # An equal nonzero mask is a one-to-one exact match on these exclusive rasters.
    for title, predicted in [
        ("Reference", reference), ("Consensus 2 of 3", combined),
        ("Consensus 3 of 3", unanimous), ("Complementary", complementary),
    ]:
        prediction_sizes, truth_sizes, pairs = compute_instance_overlaps(predicted, truth)
        true_positives = sum(pair["iou"] == 1 for pair in pairs.values())
        print(f"{title} · TP {true_positives} · precision {true_positives}/{len(prediction_sizes)} "
              f"· recall {true_positives}/{len(truth_sizes)}")

    rasters = [reference, support1, support2, truth, decisions, combined, unanimous, complementary]
    titles = ["Reference", "Support 1 · split", "Support 2 · merge", "Planted truth",
              "Reference decisions · 2 of 3", "Consensus · 2 of 3",
              "Consensus · 3 of 3", "Complementary"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
else:
    rasters = [reference, support1, decisions, combined]
    titles = ["Cellpose reference", "StarDist support", "Reference decisions", "Consensus · 2 of 2"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), layout="constrained")

decision_colors = ["#20232a", "#75bb99", "#dc7070"]
instance_colors = ["#20232a", *plt.colormaps["tab20"].colors]
for ax, raster, title in zip(axes.flat, rasters, titles):
    if raster is decisions:
        ax.imshow(raster, cmap=ListedColormap(decision_colors), vmin=0, vmax=2, interpolation="nearest")
    else:
        ids = np.unique(raster)
        ids = ids[ids != 0]
        display = np.zeros(raster.shape, dtype=np.uint8)
        foreground = raster != 0
        display[foreground] = np.searchsorted(ids, raster[foreground]) % 20 + 1
        ax.imshow(display, cmap=ListedColormap(instance_colors), vmin=0, vmax=20, interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
fig.legend(handles=[Patch(color=decision_colors[1], label="Accepted reference"),
                    Patch(color=decision_colors[2], label="Rejected reference")],
           loc="outside lower center", ncol=2)
fig.suptitle("Reference-based consensus · Relative overlap threshold 0.50")
fig.savefig(args.output, dpi=160)
plt.show()
