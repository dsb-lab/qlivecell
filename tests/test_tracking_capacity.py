from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.dataclasses import LABEL_DTYPE, MAX_CELL_LABEL
from qlivecell.celltrack.core.tools.cell_tools import extract_jitcells_from_label_stack
from qlivecell.celltrack.core.tracking.tracking import (
    fill_tracking_args,
    greedy_tracking,
    hungarian_tracking,
)
from test_cell_discontinuities import observations


METHODS = ("greedy", "hungarian")
CAPACITY_ERROR = r"^Maximum cell label capacity exceeded\.$"


class TestTrackingCapacity(unittest.TestCase):
    def setUp(self):
        self.labels = [[LABEL_DTYPE(4)], [7, 8, 9], [12, 13, 14]]
        self.centers = [
            np.array([[0, 2, 3]]),
            np.array([[0, 2, 4], [0, 2, 20], [0, 2, 38]]),
            np.array([[0, 2, 5], [0, 2, 21], [0, 2, 39]]),
        ]
        self.outlines = [
            np.array([[[x, y], [x + 1, y], [x, y + 1]] for _, y, x in frame])
            for frame in self.centers
        ]
        self.masks = [frame.copy() for frame in self.outlines]

    def track(self, method, lab_max):
        args = fill_tracking_args({"method": method})
        if method == "greedy":
            return greedy_tracking(self.labels, self.centers, (1, 1), 7.5, 2, lab_max)
        return hungarian_tracking(
            self.labels, self.centers, self.outlines, self.masks, (1, 1), 2, args, lab_max
        )

    def test_allocates_up_to_limit_and_continues_existing_tracks(self):
        for method in METHODS:
            for seed, new in ((-1, 5), (0, 5), (LABEL_DTYPE(MAX_CELL_LABEL - 2), MAX_CELL_LABEL - 1)):
                with self.subTest(method=method, seed=seed):
                    labels, changes = self.track(method, seed)
                    self.assertEqual(labels, [[4], [4, new, new + 1], [4, new, new + 1]])
                    self.assertEqual(changes, [
                        [[4, 4]], [[7, 4], [8, new], [9, new + 1]],
                        [[12, 4], [13, new], [14, new + 1]],
                    ])

    def test_exhaustion_leaves_input_arrays_unchanged(self):
        inputs = (self.labels, self.centers, self.outlines, self.masks)
        before = deepcopy(inputs)
        for method in METHODS:
            for seed in (MAX_CELL_LABEL, MAX_CELL_LABEL - 1):
                with self.subTest(method=method, seed=seed):
                    with self.assertRaisesRegex(OverflowError, CAPACITY_ERROR):
                        self.track(method, LABEL_DTYPE(seed))
                    for frames, original in zip(inputs, before):
                        for frame, saved in zip(frames, original):
                            np.testing.assert_array_equal(frame, saved)

    def test_rejects_unsupported_source_labels_and_maximum_seed(self):
        for method in METHODS:
            with self.subTest(method=method, source="seed"):
                with self.assertRaisesRegex(OverflowError, CAPACITY_ERROR):
                    self.track(method, MAX_CELL_LABEL + 1)
            for t in (0, 1):
                with self.subTest(method=method, time=t):
                    old = self.labels[t][0]
                    self.labels[t][0] = LABEL_DTYPE(MAX_CELL_LABEL + 1)
                    try:
                        with self.assertRaisesRegex(OverflowError, CAPACITY_ERROR):
                            self.track(method, 0)
                    finally:
                        self.labels[t][0] = old

    def make_saved_movie(self, work, method, exhaust):
        raw = np.zeros((3, 1, 12, 48), dtype=LABEL_DTYPE)
        raw[0, 0, 2:5, 2:6] = MAX_CELL_LABEL
        raw[1:, 0, 2:5, 2:6] = 2
        raw[1:, 0, 2:5, 20:24] = 3
        if exhaust:
            raw[2, 0, 2:5, 38:42] = 4
        movie = work / "movie.tif"
        tifffile.imwrite(movie, np.full((3, 12, 48), 20, dtype=LABEL_DTYPE),
                         imagej=True, metadata={"axes": "TYX"})
        results = work / "results"
        results.mkdir()
        paths = [results / f"{t}.npy" for t in range(3)]
        for path, frame in zip(paths, raw):
            np.save(path, frame)
        tracking_args = {"method": method}
        if method == "greedy":
            tracking_args.update(distance_th=7.5, distance_th_units="px")
        else:
            tracking_args["distance_units"] = "px"
        tracker = cellSegTrack(str(movie), str(results), tracking_args=tracking_args)
        tracker.jitcells = extract_jitcells_from_label_stack(raw)
        return tracker, paths, raw

    def test_success_saves_high_labels_after_tracking_all_windows(self):
        for method in METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                tracker, paths, raw = self.make_saved_movie(Path(directory), method, exhaust=False)
                before = paths[0].read_bytes()
                tracker.track()
                paths = [Path(tracker.path_to_save) / path.name for path in paths]
                expected = raw.copy()
                expected[raw == 2] = MAX_CELL_LABEL
                expected[raw == 3] = MAX_CELL_LABEL + 1
                saved = np.stack([np.load(path) for path in paths])
                np.testing.assert_array_equal(saved, expected)
                self.assertEqual(paths[0].read_bytes(), before)

    def test_late_exhaustion_preserves_files_and_sparse_observations(self):
        for method in METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                tracker, paths, raw = self.make_saved_movie(Path(directory), method, exhaust=True)
                before = [path.read_bytes() for path in paths]
                sparse = [(cell.label, observations([cell])) for cell in tracker.jitcells]
                inputs = tracker.hyperstack.copy()
                with self.assertRaisesRegex(OverflowError, CAPACITY_ERROR):
                    tracker.track()
                self.assertEqual([path.read_bytes() for path in paths], before)
                np.testing.assert_array_equal(np.stack([np.load(path) for path in paths]), raw)
                np.testing.assert_array_equal(tracker.hyperstack, inputs)
                self.assertEqual(
                    [(cell.label, observations([cell])) for cell in tracker.jitcells], sparse
                )
