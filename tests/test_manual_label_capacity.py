from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import matplotlib.pyplot as plt
import numpy as np
from numba.typed import List

import qlivecell.config as cfg
from qlivecell.celltrack.core.analysis.debris_removal import remove_small_cells
from qlivecell.celltrack.core.dataclasses import LABEL_DTYPE, MAX_CELL_LABEL
from qlivecell.celltrack.core.tools.cell_tools import update_jitcell
from test_cell_discontinuities import make_tracker, observations, press


LIMIT = MAX_CELL_LABEL
CAPACITY_ERROR = r"^Maximum cell label capacity exceeded\.$"
ALL_PLANES = range(5)


class TestManualLabelCapacity(unittest.TestCase):
    def setUp(self):
        clearprints, progress = cfg.CLEARPRINTS, cfg.PROGRESS
        self.addCleanup(setattr, cfg, "CLEARPRINTS", clearprints)
        self.addCleanup(setattr, cfg, "PROGRESS", progress)
        self.addCleanup(plt.close, "all")
        cfg.CLEARPRINTS = cfg.PROGRESS = False
        directory = tempfile.TemporaryDirectory(prefix="qlivecell-manual-labels-")
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def tracker(self, cells, total_times=5, batch_size=10):
        work = self.work / str(len(list(self.work.iterdir())))
        obj = make_tracker(work, total_times=total_times, batch_size=batch_size)
        frames = np.zeros((total_times, 5, 16, 16), dtype=LABEL_DTYPE)
        for (label, times, planes), (x, y) in zip(cells, ((3, 3), (9, 9), (3, 9))):
            for t in times:
                frames[t, list(planes), y:y + 4, x:x + 4] = label + 1
        for t, frame in enumerate(frames):
            np.save(work / "labels" / f"{t}.npy", frame)
        # Load the actual high labels, bypassing the usual compaction of load().
        obj.init_batch()
        obj.update_label_attributes()
        return obj

    def rejected_without_changes(self, obj, edit):
        def state():
            return {
                "observations": [(cell.label, observations([cell])) for cell in obj.jitcells],
                "selected": [cell.label for cell in obj.jitcells_selected],
                "selection": list(map(tuple, obj.list_of_cells)),
                "plot_selection": list(map(tuple, obj.PACP.list_of_cells)),
                "mito_selection": list(map(tuple, obj.mito_cells)),
                "blocked": list(obj.blocked_cells),
                "apoptosis": list(map(tuple, obj.apoptotic_events)),
                "mitoses": [list(map(tuple, event)) for event in obj.mitotic_events],
                "maxima": (obj.max_label, list(obj.max_label_T)),
                "labels": (list(obj._labels), list(obj._labels_selected),
                           [list(frame) for frame in obj.unique_labels_T]),
                "cache": [[list(plane) for plane in frame] for frame in obj.ctattr.Labels],
                "pending": [table.tobytes() for table in obj.label_correspondance_T],
                "substitutions": [table.tobytes() for table in obj.label_correspondance_T_subs],
                "plot": (obj._masks_stack.tobytes(), obj._outlines_stack.tobytes()),
                "actions": (obj.nactions, list(map(tuple, obj._tz_actions))),
                "files": {p.name: p.read_bytes() for p in Path(obj.path_to_save).glob("*.npy")},
            }

        before = state()
        with self.assertRaisesRegex(OverflowError, CAPACITY_ERROR):
            edit()
        after = state()
        for name, value in before.items():
            self.assertTrue(after[name] == value, f"{name} changed on rejection")

    def test_all_append_paths_allocate_the_last_label_and_reject_the_next(self):
        for name in ("cell", "outlines", "outlines_t"):
            with self.subTest(append=name):
                obj = self.tracker([(0, range(5), ALL_PLANES), (LIMIT - 1, range(5), ALL_PLANES)])
                source = obj._get_cell(0)
                outline = np.array([[7, 3], [10, 3], [10, 6], [7, 6]], dtype=np.uint16)
                other_outline = np.array([[3, 7], [6, 7], [6, 10], [3, 10]], dtype=np.uint16)
                if name == "cell":
                    first = source.copy()
                    candidate = source.copy()
                    for cell, axis in ((first, 0), (candidate, 1)):
                        for masks, outlines in zip(cell.masks, cell.outlines):
                            for mask, boundary in zip(masks, outlines):
                                mask[:, axis] += 4
                                boundary[:, axis] += 4
                        update_jitcell(cell, obj.hyperstack[:, :, obj.channels_order[0]],
                                       obj._seg_args["compute_center_method"])
                    obj.append_cell_from_cell(first)
                    edit = lambda: obj.append_cell_from_cell(candidate)
                elif name == "outlines":
                    obj.append_cell_from_outlines([[outline]], [[0]], [0])
                    edit = lambda: obj.append_cell_from_outlines([[other_outline]], [[0]], [0])
                else:
                    obj.append_cell_from_outlines_t([outline], [0], 0)
                    edit = lambda: obj.append_cell_from_outlines_t([other_outline], [0], 0)
                self.assertEqual(obj.jitcells[-1].label, LIMIT)
                # The appended cell has not reached every cache yet. Capacity uses the live batch.
                self.rejected_without_changes(obj, edit)
                if name == "cell":
                    self.assertEqual(candidate.label, 0)

    def test_temporal_split_accepts_the_last_label_and_then_preserves_originals(self):
        obj = self.tracker([(0, range(5), ALL_PLANES), (LIMIT - 1, range(5), ALL_PLANES)])
        before = observations(obj.jitcells)
        obj.list_of_cells[:] = [[0, 0, 1], [0, 0, 2]]
        self.assertEqual(obj.separate_cells_t(return_new_label=True), LIMIT)
        self.assertEqual(list(obj._get_cell(0).times), [0, 1])
        self.assertEqual(list(obj._get_cell(LIMIT).times), [2, 3, 4])
        self.assertEqual(observations(obj.jitcells), before)
        obj.list_of_cells[:] = [[LIMIT, 0, 2], [LIMIT, 0, 3]]
        self.rejected_without_changes(obj, obj.separate_cells_t)

    def test_mitosis_split_preserves_lineage_and_selections_on_rejection(self):
        obj = self.tracker([(0, range(5), ALL_PLANES), (LIMIT, range(5), ALL_PLANES)])
        obj.apoptotic_events.append(List([0, 4]))
        obj.mitotic_events.append(List([List([0, 2]), List([0, 3]), List([LIMIT, 3])]))
        obj.blocked_cells.append(0)
        for daughters in ([[0, 0, 2], [LIMIT, 0, 2]], [[LIMIT, 0, 2], [0, 0, 2]]):
            obj.mito_cells[:] = [[0, 0, 1], *daughters]
            self.rejected_without_changes(obj, obj.mitosis)

    def test_compound_spatial_and_temporal_deletion_checks_both_fragments(self):
        for available in (1, 2):
            with self.subTest(available=available):
                high = LIMIT - available
                obj = self.tracker([(0, range(5), ALL_PLANES), (high, range(5), ALL_PLANES)])
                obj.apoptotic_events.append(List([high, 3]))
                obj.mitotic_events.append(List([List([high, 3]), List([0, 4]), List([high, 4])]))
                obj.blocked_cells.append(high)
                picked = [[0, 2, 1]] + [[high, z, 2] for z in ALL_PLANES]
                selection = SimpleNamespace(list_of_cells=picked)
                if available == 1:
                    self.rejected_without_changes(obj, lambda: obj.delete_cell(selection))
                else:
                    obj.delete_cell(selection)
                    self.assertEqual(sum(observations(obj.jitcells).values()), 44)
                    self.assertEqual(list(obj._get_cell(LIMIT).times), [3, 4])
                    self.assertEqual(list(obj.apoptotic_events[0]), [LIMIT, 3])
                    self.assertEqual(list(obj.blocked_cells), [LIMIT])

    def test_exhausted_gui_delete_keeps_picker_and_selection(self):
        obj = self.tracker([(0, range(5), ALL_PLANES), (LIMIT, range(5), ALL_PLANES)])
        press(obj.PACP, "d")
        obj.PACP.list_of_cells[:] = [[0, 2, 1]]
        picker = obj.PACP.CP
        self.rejected_without_changes(obj, lambda: press(obj.PACP, "enter"))
        self.assertIs(obj.PACP.CP, picker)
        self.assertEqual(obj.PACP.current_state, "del")

    def test_whole_cell_removals_check_all_reservations(self):
        obj = self.tracker([(0, range(5), ALL_PLANES), (LIMIT - 1, range(5), ALL_PLANES)])
        obj.apoptotic_events.append(List([0, 2]))
        selection = SimpleNamespace(list_of_cells=[[0, 0, 0], [LIMIT - 1, 0, 0]])
        self.rejected_without_changes(obj, lambda: obj.delete_cell_in_batch(selection))
        self.rejected_without_changes(obj, lambda: remove_small_cells(obj, 1000))
        obj = self.tracker([(0, range(5), ALL_PLANES), (LIMIT, range(5), ALL_PLANES)])
        self.rejected_without_changes(obj, lambda: obj._del_cell(0))
        selection = SimpleNamespace(list_of_cells=[[0, z, t] for t in range(5) for z in ALL_PLANES])
        self.rejected_without_changes(obj, lambda: obj.delete_cell(selection))

    def test_join_checks_fragments_and_the_merged_plane_together(self):
        high = LIMIT - 2
        obj = self.tracker([(0, range(5), ALL_PLANES), (high, range(5), ALL_PLANES)])
        selection = SimpleNamespace(list_of_cells=[[0, 2, 0], [high, 2, 0]])
        self.rejected_without_changes(obj, lambda: obj.join_cells(selection))

    def test_join_uses_exact_capacity_when_reservations_do_or_do_not_propagate(self):
        for future in (False, True):
            with self.subTest(future=future):
                high = LIMIT - 2
                cells = [(0, [0], [0]), (1, [0, 5] if future else [0], [0]),
                         (high, range(6), ALL_PLANES)]
                obj = self.tracker(cells, total_times=6, batch_size=4)
                selection = SimpleNamespace(list_of_cells=[[0, 0, 0], [1, 0, 0]])
                if future:
                    self.rejected_without_changes(obj, lambda: obj.join_cells(selection))
                else:
                    obj.join_cells(selection)
                    self.assertEqual({cell.label for cell in obj.jitcells}, {high, LIMIT - 1})

    def test_spatial_merge_with_retired_donor_checks_its_reservation(self):
        obj = self.tracker([(0, range(5), [0, 1]), (LIMIT, [0], [2, 3])])
        selection = SimpleNamespace(list_of_cells=[[0, 0, 0], [LIMIT, 2, 0]], t=0)
        self.rejected_without_changes(obj, lambda: obj.combine_cells_z(selection))

    def test_edits_that_reuse_labels_work_at_capacity(self):
        obj = self.tracker([(0, range(5), [0, 1]), (LIMIT, range(5), [2, 3])])
        selection = SimpleNamespace(list_of_cells=[[0, 0, 0], [LIMIT, 2, 0]], t=0)
        before = observations(obj.jitcells)
        obj.combine_cells_z(selection)
        self.assertEqual(observations(obj.jitcells), before)
        obj.delete_cell(SimpleNamespace(list_of_cells=[[0, 0, 0]]))
        self.assertEqual(sum(observations(obj.jitcells).values()), 19)
        self.assertEqual(obj.max_label, LIMIT)

        obj = self.tracker([(0, [0, 1], ALL_PLANES), (LIMIT, [2, 3, 4], ALL_PLANES)])
        before = observations(obj.jitcells)
        obj.list_of_cells[:] = [[0, 0, 1], [LIMIT, 0, 2]]
        obj.combine_cells_t()
        self.assertEqual(observations(obj.jitcells), before)
        self.assertEqual([cell.label for cell in obj.jitcells], [0])
