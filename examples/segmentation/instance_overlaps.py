"""Measure overlaps of two independent segmentations, including saved rasters."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from qlivecell import compute_instance_overlaps, compute_instance_overlaps_from_files


# Each positive label is one instance; zero is background.
labels_A = np.array([
    [1, 1, 1, 1, 0, 0],
    [1, 1, 1, 1, 0, 3],
    [0, 0, 0, 0, 0, 3],
], dtype=np.uint16)
labels_B = np.array([
    [8, 8, 9, 9, 0, 0],
    [8, 0, 9, 9, 9, 0],
    [0, 0, 0, 0, 0, 0],
], dtype=np.uint16)

# Here A and B describe the same native YX grid.
sizes_A, sizes_B, overlaps = compute_instance_overlaps(labels_A, labels_B)
print("A instances (pixels)", sizes_A)
print("B instances (pixels)", sizes_B)
for pair, measurements in sorted(overlaps.items()):
    print(pair, measurements)

# A1 overlaps B8 and B9. Three of A1's eight pixels cover all of B8.
print("A1 covered by B8:", overlaps[1, 8]["fraction_A"])
print("B8 covered by A1:", overlaps[1, 8]["fraction_B"])
# B9 extends one pixel outside A1. A3 has no intersecting counterpart.
print("A1/B9 IoU:", overlaps[1, 9]["iou"])
print("Unlinked A instances:", set(sizes_A) - {a for a, _ in overlaps})

with TemporaryDirectory() as directory:
    path_A = Path(directory) / "A.npy"
    path_B = Path(directory) / "B.npy"
    np.save(path_A, labels_A)
    np.save(path_B, labels_B)
    file_result = compute_instance_overlaps_from_files(path_A, path_B)
    assert file_result == (sizes_A, sizes_B, overlaps)
    print("File comparison matches resident-array comparison.")
