from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from numba.typed import List

from qlivecell.celltrack.core.dataclasses import LABEL_DTYPE, MAX_CELL_LABEL
from qlivecell.celltrack.core.tools.batch_tools import update_new_label_correspondance
from qlivecell.celltrack.core.tools.cell_tools import extract_jitcells_from_label_stack
from qlivecell.celltrack.core.tools.ct_tools import compute_labels_stack
from qlivecell.celltrack.core.tools.save_tools import (
    _sub_labs,
    read_split_times,
    save_cells_to_labels_stack,
    save_labels_stack,
    substitute_labels,
)
from qlivecell.celltrack.core.tracking.tracking_tools import (
    replace_labels_in_place,
    replace_labels_t,
)
from test_cell_discontinuities import observations


CAPACITY_ERROR = r"^Maximum cell label capacity exceeded\.$"


class TestLabelRasters(unittest.TestCase):
    def setUp(self):
        self.raster = np.zeros((2, 2, 8, 10), dtype=LABEL_DTYPE)
        self.raster[0, 0] = MAX_CELL_LABEL + 1
        self.raster[1, :, 1:4, 2:6] = 1
        self.raster[1, 1, 5:7, 6:9] = MAX_CELL_LABEL + 1
        self.info = SimpleNamespace(slices=2, stack_dims=(8, 10))

    def test_rasterization_and_reload_preserve_observations(self):
        cells = extract_jitcells_from_label_stack(self.raster)
        self.assertEqual({cell.label for cell in cells}, {0, MAX_CELL_LABEL})
        for cell in cells:
            visits = [(t, z) for tid, t in enumerate(cell.times) for z in cell.zs[tid]]
            self.assertEqual(visits, [(1, 0), (1, 1)] if cell.label == 0 else [(0, 0), (1, 1)])
            for tid, t in enumerate(cell.times):
                for zid, z in enumerate(cell.zs[tid]):
                    expected = np.argwhere(self.raster[t, z] == cell.label + 1)
                    np.testing.assert_array_equal(cell.masks[tid][zid][:, ::-1], expected)

        with tempfile.TemporaryDirectory() as directory:
            save_cells_to_labels_stack(cells, self.info, range(2), path=directory, split_times=True)
            restored = read_split_times(directory, range(2), extension=".npy")
            np.testing.assert_array_equal(restored, self.raster)
            reloaded = extract_jitcells_from_label_stack(restored)
            for cell in cells:
                other, = [old for old in reloaded if old.label == cell.label]
                self.assertEqual(observations([other]), observations([cell]))

        full = self.raster[:1, :1].copy()
        cell, = extract_jitcells_from_label_stack(full)
        self.assertEqual(cell.label, MAX_CELL_LABEL)
        np.testing.assert_array_equal(compute_labels_stack(np.zeros_like(full), List([cell])), full)

    def test_rejected_rasterization_preserves_destination_and_files(self):
        cells = extract_jitcells_from_label_stack(self.raster)
        dest = np.full_like(self.raster, 5)
        with tempfile.TemporaryDirectory() as directory:
            save_cells_to_labels_stack(cells, self.info, range(2), path=directory, split_times=True)
            files = sorted(Path(directory).glob("*.npy"))
            original = [file.read_bytes() for file in files]
            for label, error, message in ((MAX_CELL_LABEL + 1, OverflowError, CAPACITY_ERROR),
                                          (-1, ValueError, "label")):
                with self.subTest(label=label):
                    cells[-1].label = label
                    with self.assertRaisesRegex(error, message):
                        compute_labels_stack(dest, cells)
                    np.testing.assert_array_equal(dest, np.full_like(dest, 5))
                    with self.assertRaisesRegex(error, message):
                        save_cells_to_labels_stack(
                            cells, self.info, range(2), path=directory, split_times=True
                        )
                    self.assertEqual([file.read_bytes() for file in files], original)

    def test_import_preserves_native_and_wider_rasters(self):
        expected = observations(extract_jitcells_from_label_stack(self.raster))
        with tempfile.TemporaryDirectory() as directory:
            for dtype in (LABEL_DTYPE, np.int32, np.uint32, np.float32):
                with self.subTest(dtype=dtype):
                    wider = self.raster.astype(dtype)
                    for t, frame in enumerate(wider):
                        np.save(Path(directory) / f"{t}.npy", frame)
                    loaded = read_split_times(directory, range(2), extension=".npy")
                    self.assertEqual(loaded.dtype, LABEL_DTYPE)
                    np.testing.assert_array_equal(loaded, self.raster)
                    self.assertEqual(observations(extract_jitcells_from_label_stack(wider)), expected)

    def test_rejected_import_and_raster_save_preserve_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "0.npy"
            for value, dtype, error in ((MAX_CELL_LABEL + 2, np.uint32, OverflowError),
                                         (-1, np.int32, ValueError), (1.5, np.float32, ValueError)):
                with self.subTest(value=value):
                    invalid = self.raster.astype(dtype)
                    invalid[1, -1, -1, -1] = value
                    np.save(path, invalid[1])
                    original = path.read_bytes()
                    with self.assertRaises(error):
                        read_split_times(directory, [0], extension=".npy")
                    with self.assertRaises(error):
                        extract_jitcells_from_label_stack(invalid)
                    with self.assertRaises(error):
                        save_labels_stack(invalid, directory, range(2), split_times=True)
                    self.assertEqual(path.read_bytes(), original)
                    self.assertFalse((Path(directory) / "1.npy").exists())


class TestLabelSubstitutions(unittest.TestCase):
    def setUp(self):
        self.frame = np.array([[[0, 1, 2, 3, 4]]], dtype=LABEL_DTYPE)
        self.valid = np.array([[0, MAX_CELL_LABEL], [1, 2], [2, 1]], dtype=LABEL_DTYPE)

    def test_swaps_maximum_label_and_empty_tables(self):
        expected = np.array([[[0, MAX_CELL_LABEL + 1, 3, 2, 4]]], dtype=LABEL_DTYPE)
        np.testing.assert_array_equal(replace_labels_t(self.frame, self.valid), expected)
        np.testing.assert_array_equal(_sub_labs(self.frame, self.frame.copy(), self.valid), expected)
        inplace = self.frame.copy()
        np.testing.assert_array_equal(_sub_labs(inplace, inplace, self.valid), expected)
        empty = np.empty((0, 2), dtype=LABEL_DTYPE)
        tables = List([self.valid, empty])
        frames = np.stack([self.frame, self.frame])
        result = replace_labels_in_place(frames, tables)
        np.testing.assert_array_equal(result, np.stack([expected, self.frame]))
        with tempfile.TemporaryDirectory() as directory:
            save_labels_stack(frames, directory, range(2), split_times=True)
            substitute_labels(0, 2, directory + "/", tables, {"name_format_save": "{}"})
            np.testing.assert_array_equal(read_split_times(directory, range(2), extension=".npy"), result)

    def test_rejected_substitution_preserves_arrays_and_files(self):
        original = self.frame.copy()
        frames = np.stack([original, original])
        with tempfile.TemporaryDirectory() as directory:
            save_labels_stack(frames, directory, range(2), split_times=True)
            files = sorted(Path(directory).glob("*.npy"))
            saved = [file.read_bytes() for file in files]
            for source, dest, error in ((0, MAX_CELL_LABEL + 1, OverflowError),
                                         (MAX_CELL_LABEL + 1, 0, OverflowError),
                                         (-1, 0, ValueError), (0, 1.5, ValueError)):
                with self.subTest(source=source, destination=dest):
                    invalid = np.array([[0, 1], [source, dest]])
                    out = self.frame.copy()
                    with self.assertRaises(error):
                        _sub_labs(self.frame, out, invalid)
                    np.testing.assert_array_equal(out, original)
                    with self.assertRaises(error):
                        replace_labels_t(self.frame, invalid)
                    np.testing.assert_array_equal(self.frame, original)
                    tables = List([self.valid.astype(invalid.dtype), invalid])
                    with self.assertRaises(error):
                        replace_labels_in_place(frames, tables)
                    np.testing.assert_array_equal(frames, np.stack([original, original]))
                    with self.assertRaises(error):
                        substitute_labels(0, 2, directory + "/", tables, {"name_format_save": "{}"})
                    self.assertEqual([file.read_bytes() for file in files], saved)

            invalid_raster = np.array([[[MAX_CELL_LABEL + 2]]], dtype=np.uint32)
            np.save(files[1], invalid_raster)
            saved[1] = files[1].read_bytes()
            with self.assertRaisesRegex(OverflowError, CAPACITY_ERROR):
                substitute_labels(0, 2, directory + "/", List([self.valid, self.valid]),
                                  {"name_format_save": "{}"})
            self.assertEqual([file.read_bytes() for file in files], saved)

    def test_batch_correspondences_are_checked_before_narrowing(self):
        existing = np.array([[1, 3]], dtype=LABEL_DTYPE)
        targets = List([existing.copy(), existing.copy()])
        changes = List([np.array([[0, 1]]), np.array([[MAX_CELL_LABEL + 2, 1]])])
        with self.assertRaisesRegex(OverflowError, CAPACITY_ERROR):
            update_new_label_correspondance(0, 2, changes, targets)
        for target in targets:
            np.testing.assert_array_equal(target, existing)
