"""Combine planted labels or an archived aligned teaching-frame prediction pair."""

import argparse
from pathlib import Path
from pprint import pprint

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from qlivecell import combine_segmentations, compute_instance_overlaps


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("paired_rasters", nargs="?", type=Path,
                    help="Saved NPZ containing Cellpose-SAM_usual and StarDist2D_usual")
parser.add_argument("--output-dir", type=Path, default=Path("."))
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
threshold = .5

if args.paired_rasters is None:
    # Extend the planted reference-consensus example with support for truth 80.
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

    support1 = np.where(np.isin(reference, [10, 20]), reference, 0)
    support1[42:58, 8:16] = 5
    support1[42:58, 16:24] = 6
    support1[42:58, 80:96] = 1

    support2 = np.where(np.isin(reference, [10, 30]), reference, 0)
    support2[42:58, 32:72] = 2
    support2[42:58, 81:96] = 3
    inputs = [reference, support1, support2]
else:
    # Both rasters describe the same native 400 by 400 teaching frame.
    with np.load(args.paired_rasters, allow_pickle=False) as data:
        reference = data["Cellpose-SAM_usual"]
        support1 = data["StarDist2D_usual"]
    inputs = [reference, support1]

complementary, _ = combine_segmentations(inputs, overlap_threshold=threshold)
reference_consensus, _ = combine_segmentations(
    inputs, method="consensus", mode="reference", overlap_threshold=threshold, min_agreement=2,
)
symmetric_consensus, report = combine_segmentations(
    inputs, method="consensus", mode="symmetric", overlap_threshold=threshold, min_agreement=2,
)
print("Symmetric consensus instances", report["instance_count"])

if args.paired_rasters is None:
    unanimous, _ = combine_segmentations(
        inputs, method="consensus", mode="symmetric", overlap_threshold=threshold, min_agreement=3,
    )
    recovered, = [g for g in report["groups"] if g["members"] == ((1, 1), (2, 3))]
    np.testing.assert_array_equal(symmetric_consensus == recovered["output_id"], truth == 80)
    assert recovered["representative"] == (1, 1)
    assert not reference_consensus[truth == 80].any()
    print("Recovered missing reference instance")
    pprint(recovered, sort_dicts=False)

    # Planted truth permits strict one-to-one matching by exact mask equality.
    for title, predicted in [
        ("Source 0", reference), ("Source 1", support1), ("Source 2", support2),
        ("Complementary", complementary), ("Reference consensus", reference_consensus),
        ("Symmetric consensus 2 of 3", symmetric_consensus), ("Symmetric consensus 3 of 3", unanimous),
    ]:
        predicted_sizes, true_sizes, pairs = compute_instance_overlaps(predicted, truth)
        tp = sum(p["iou"] == 1 for p in pairs.values())
        precision = tp / len(predicted_sizes)
        recall = tp / len(true_sizes)
        f1 = 2 * tp / (len(predicted_sizes) + len(true_sizes))
        print(f"{title} · TP {tp}/{len(true_sizes)} · predictions {len(predicted_sizes)} "
              f"· precision {precision:.3f} · recall {recall:.3f} · F1 {f1:.3f}")

    rasters = [reference, support1, support2, truth,
               complementary, reference_consensus, symmetric_consensus, unanimous]
    titles = ["Primary source", "Source 1 · split", "Source 2 · merge", "Planted truth",
              "Complementary", "Reference consensus · 2 of 3",
              "Symmetric consensus · 2 of 3", "Symmetric consensus · 3 of 3"]
else:
    rasters = [reference, support1, complementary, reference_consensus, symmetric_consensus]
    titles = ["Cellpose-SAM", "StarDist2D", "Complementary", "Reference consensus", "Symmetric consensus"]
    np.testing.assert_array_equal(symmetric_consensus, reference_consensus)
    print("Exact symmetric/reference equality for these two sources")
    print("No independent ground truth available for the archived prediction pair")

instance_colors = ["#20232a", *plt.colormaps["tab20"].colors]
cmap = ListedColormap(instance_colors)

if args.paired_rasters is None:
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    filename = "symmetric_consensus.png"
else:
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.5), layout="constrained")
    filename = "symmetric_consensus_aligned.png"
for ax, raster, title in zip(axes.flat, rasters, titles):
    ids = np.unique(raster)
    ids = ids[ids != 0]
    display = np.zeros(raster.shape, dtype=np.uint8)
    foreground = raster != 0
    display[foreground] = np.searchsorted(ids, raster[foreground]) % 20 + 1
    ax.imshow(display, cmap=cmap, vmin=0, vmax=20, interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")
fig.suptitle("Consensus on aligned masks · Relative overlap threshold 0.50")
fig.savefig(args.output_dir / filename, dpi=160)
plt.show()

if args.paired_rasters is None:
    # A–B and B–C agree at 0.50. A and C are disjoint.
    chain = [
        np.array([[1, 1, 1, 1, 0, 0, 0, 0]]),
        np.array([[0, 0, 2, 2, 2, 2, 0, 0]]),
        np.array([[0, 0, 0, 0, 3, 3, 3, 3]]),
    ]
    # Representatives overlap the first two masks at 0.50 each, below 0.75.
    wide = np.array([[1, 1, 2, 2, 0], [1, 1, 2, 2, 0]])
    narrow = np.array([[3, 3, 3, 3, 3], [0, 0, 0, 0, 0]])
    trimming = [wide, narrow, narrow, wide]
    # The ambiguous source-0/source-1 matches do not create an edge.
    # Both representatives are backed by separate source-2 detections.
    high_overlap = [
        np.array([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]]),
        np.array([[0, 0, 0, 0, 2, 2, 2, 2, 2, 2], [0, 0, 3, 0, 0, 0, 2, 2, 0, 0]]),
        np.array([[4, 4, 0, 0, 0, 0, 0, 0, 5, 5], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(12, 6), layout="constrained")
    for row, (title, case, case_threshold) in enumerate([
        ("Competing chain", chain, .5), ("Trim lower mask", trimming, .75),
        ("Reject lower mask", high_overlap, .5),
    ]):
        combined, conflict_report = combine_segmentations(
            case, method="consensus", mode="symmetric", overlap_threshold=case_threshold, min_agreement=2,
        )
        print(f"{title} · threshold {case_threshold}")
        pprint(conflict_report, sort_dicts=False)
        axes[row, 0].set_ylabel(f"{title}\nthreshold {case_threshold:.2f}", fontsize=10)
        for column, ax in enumerate(axes[row]):
            raster = combined if column == 4 else case[column] if column < len(case) else None
            if row == 0:
                ax.set_title("Output" if column == 4 else f"Source {column}")
            ax.set_xticks([])
            ax.set_yticks([])
            if raster is None:
                ax.set_frame_on(False)
            else:
                ax.imshow(raster, cmap=cmap, vmin=0, vmax=20, interpolation="nearest",
                          aspect="auto")
    fig.suptitle("Distinct outcomes for scientific agreement and final mask ownership")
    fig.savefig(args.output_dir / "symmetric_consensus_conflicts.png", dpi=160)
    plt.show()
