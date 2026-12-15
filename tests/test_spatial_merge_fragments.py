import numpy as np
from numba.typed import List
import pytest

from qlivecell.celltrack.core.dataclasses import MAX_CELL_LABEL
from test_annotation_compaction import split_in_time
from test_boundary_fragmentation import assert_effective_rasters
from test_cell_discontinuities import press
from test_empty_batch_propagation import assert_rasters, close_and_reopen, mark_apoptosis, pending
from test_join_cells import paint, rectangle, right_click, tracker
from test_spatial_merge import POINTS, pick, position, rejection_state
from test_temporal_merge import annotations


def spatial_movie(frames, planes=((1,), (2,), (3,), (4,))):
    rasters = np.zeros((len(frames), 5, 16, 16), dtype=np.uint16)
    for frame, identities in zip(rasters, frames):
        for geometry, label in identities.items():
            x, y = POINTS[geometry]
            for z in planes[geometry]:
                paint(frame, label, z, rectangle(x - 1, y - 1, 3, 3))
    return rasters


def merge_in_z(obj, time, selection):
    press(obj.PACP, "c")
    for geometry, plane in selection:
        pick(obj, geometry, time, plane)
    assert len(obj.PACP.list_of_cells) == len(selection)
    press(obj.PACP, "enter")
    assert obj.PACP.current_state is None


def assert_merge_rasters(obj, initial, expected):
    np.testing.assert_array_equal(expected != 0, initial != 0)
    assert_effective_rasters(obj, expected)


@pytest.mark.parametrize("method", ["weighted_centroid", "centroid"])
@pytest.mark.parametrize("time", [pytest.param(2, id="leading"),
                                  pytest.param(3, id="interior"),
                                  pytest.param(4, id="trailing")])
def test_spatial_merge_fragments_a_continuous_donor(tracker, time, method):
    initial = spatial_movie([{0: 0, 1: 1}] * 7)
    obj = tracker(initial, batch_size=3)
    obj._seg_args["compute_center_method"] = method
    obj.PACP.batch_scroll(1)
    assert obj.batch_times_list_global == [2, 3, 4]
    assert pending(obj.label_correspondance_T) == pending(obj.label_correspondance_T_subs) == {}
    # Keep a separate selected collection to check relabeling and fragment insertion.
    obj.jitcells_selected = List(obj.jitcells)
    obj.update_label_attributes()
    obj.PACP.reinit(obj)

    merge_in_z(obj, time, ((1, 2), (0, 1)))

    assert pending(obj.label_correspondance_T) == {5: [[1, 2]], 6: [[1, 2]]}
    assert sorted(obj._labels_selected) == sorted(obj._labels)
    assert_rasters(obj, initial)
    expected = spatial_movie([{0: 0, 1: 1}] * time + [{0: 0, 1: 0}] + [{0: 0, 1: 2}] * (6 - time))
    assert_merge_rasters(obj, initial, expected)
    close_and_reopen(obj, expected, ([], []))


@pytest.mark.parametrize("retire", [False, True], ids=["two-fragments", "fragment-and-retirement"])
def test_spatial_merge_transfers_complete_observations_from_multiple_donors(tracker, retire):
    time = 4 if retire else 3
    planes = ((1,), (2,), (3, 4))
    both_donors = {0: 0, 1: 1, 2: 2}
    before_merge = [{0: 0, 1: 1} if retire else both_donors] * time
    initial = spatial_movie(before_merge + [both_donors] * (7 - time), planes)
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(1)

    merge_in_z(obj, time, ((2, 3), (0, 1), (1, 2)))

    receiver = obj._get_cell(0)
    assert list(receiver.zs[receiver.times.index(time - 2)]) == [1, 2, 3, 4]
    rows = [[2, 3], [1, 4]] if retire else [[1, 3], [2, 4]]
    assert pending(obj.label_correspondance_T) == {5: rows, 6: rows}
    merged = before_merge + [{0: 0, 1: 0, 2: 0}]
    provisional = {0: 0, 1: 4, 2: 3} if retire else {0: 0, 1: 3, 2: 4}
    assert_merge_rasters(obj, initial, spatial_movie(merged + [provisional] * (6 - time), planes))
    compacted = {0: 0, 1: 2, 2: 3} if retire else provisional
    close_and_reopen(obj, spatial_movie(merged + [compacted] * (6 - time), planes), ([], []))


@pytest.mark.parametrize("start", [True, False], ids=["genuine-start", "genuine-end"])
def test_spatial_merge_can_trim_a_donor_without_fragmenting(tracker, start):
    time = 2 if start else 4
    donor_times = range(time, 7) if start else range(time + 1)
    frames = [{0: 0, 1: 1} if t in donor_times else {0: 0} for t in range(7)]
    initial = spatial_movie(frames)
    obj = tracker(initial, batch_size=3)
    obj.PACP.batch_scroll(1)

    merge_in_z(obj, time, ((0, 1), (1, 2)))

    assert pending(obj.label_correspondance_T) == {}
    assert obj._manual_max_label() == 1
    frames[time] = {0: 0, 1: 0}
    expected = spatial_movie(frames)
    assert_merge_rasters(obj, initial, expected)
    close_and_reopen(obj, expected, ([], []))


def test_spatial_merge_fragments_a_donor_with_a_pending_incoming_label(tracker):
    planes = ((1,), (2,), (2,))
    head = [{0: 0, 1: 1}] * 2
    initial = spatial_movie(head + [{0: 0, 1: 1, 2: 2}] * 6, planes)
    obj = tracker(initial, batch_size=4)
    split_in_time(obj, 1, 1, 2)
    press(obj.PACP, "C")
    pick(obj, 1, 1, 2)
    pick(obj, 2, 2, 2)
    press(obj.PACP, "enter")
    assert pending(obj.label_correspondance_T) == {t: [[1, 3], [2, 1]] for t in range(4, 8)}

    merge_in_z(obj, 3, ((0, 1), (2, 2)))

    assert pending(obj.label_correspondance_T) == {t: [[1, 3], [2, 4]] for t in range(4, 8)}
    live = [{0: 0, 1: 3, 2: 1}, {0: 0, 1: 3, 2: 0}]
    provisional = spatial_movie(head + live + [{0: 0, 1: 3, 2: 4}] * 4, planes)
    assert_merge_rasters(obj, initial, provisional)
    live = [{0: 0, 1: 2, 2: 1}, {0: 0, 1: 2, 2: 0}]
    expected = spatial_movie(head + live + [{0: 0, 1: 2, 2: 3}] * 4, planes)
    close_and_reopen(obj, expected, ([], []))


@pytest.mark.parametrize("leading", [True, False], ids=["deferred-past", "deferred-future"])
def test_spatial_merge_uses_deferred_identities_across_overlapping_batches(tracker, leading):
    time, total, batch_size = (6, 11, 3) if leading else (3, 8, 4)
    initial = spatial_movie([{0: 0, 1: 1}] * total)
    obj = tracker(initial, batch_size=batch_size)
    split_in_time(obj, 1, 1, 2)
    if leading:
        obj.PACP.batch_scroll(3)
        assert obj.batch_times_list_global == [6, 7, 8]
        assert obj.label_correspondance_T_subs[5].tolist() == [[1, 2]]
    else:
        press(obj.PACP, "u")
        assert obj.batch_times_list_global == [0, 1, 2, 3]
        assert obj.label_correspondance_T_subs[4].tolist() == [[1, 2]]

    merge_in_z(obj, time, ((0, 1), (1, 2)))

    future = range(obj.batch_times_list_global[-1] + 1, total)
    assert pending(obj.label_correspondance_T) == {t: [[2, 3]] for t in future}
    expected = spatial_movie([{0: 0, 1: 1}] * 2 + [{0: 0, 1: 2}] * (time - 2) +
                             [{0: 0, 1: 0}] + [{0: 0, 1: 3}] * (total - time - 1))
    assert_merge_rasters(obj, initial, expected)
    for _ in range(2):
        press(obj.PACP, "u")
        assert_effective_rasters(obj, expected)
    for delta in ((-1, 1) if leading else (1, -1, 1)):
        obj.PACP.batch_scroll(delta)
        assert_effective_rasters(obj, expected)
    close_and_reopen(obj, expected, ([], []))


def test_spatial_merge_moves_surviving_annotations_and_blocking(tracker):
    initial = spatial_movie([{0: 0, 1: 1}] * 6 + [{0: 0, 2: 2, 3: 3}] * 3)
    obj = tracker(initial, batch_size=3)
    mark_apoptosis(obj, 1, 1)
    obj.PACP.batch_scroll(1)
    mark_apoptosis(obj, 1, 3)
    mark_apoptosis(obj, 1, 4)
    obj.PACP.batch_scroll(1)
    press(obj.PACP, "M")
    for geometry, time, plane in ((1, 5, 2), (2, 6, 3), (3, 6, 4)):
        pick(obj, geometry, time, plane)
    press(obj.PACP, "enter")
    obj.PACP.batch_scroll(-1)

    press(obj.PACP, "c")
    pick(obj, 0, 3, 1)
    pick(obj, 1, 3, 2)
    # The picker excludes blocked cells, so block after selecting the donor.
    obj.block_cells([[1, 2, 1]])
    press(obj.PACP, "enter")

    assert annotations(obj) == ([[1, 1], [4, 4]], [[[4, 5], [2, 6], [3, 6]]])
    assert list(obj.blocked_cells) == [4]
    for time, label in ((2, 1), (3, 0), (4, 4)):
        color = obj._plot_args["labels_colors"][label] if label != 4 else (1, 1, 1)
        np.testing.assert_array_equal(obj._outlines_stack[time - 2, 2, 3, 9],
                                      np.rint(np.append(color, 1) * 255).astype(np.uint8))
    merged = [{0: 0, 1: 1}] * 3 + [{0: 0, 1: 0}]
    provisional = spatial_movie(merged + [{0: 0, 1: 4}] * 2 + [{0: 0, 2: 2, 3: 3}] * 3)
    assert_merge_rasters(obj, initial, provisional)
    expected = spatial_movie(merged + [{0: 0, 1: 2}] * 2 + [{0: 0, 2: 3, 3: 4}] * 3)
    close_and_reopen(obj, expected, ([[1, 1], [2, 4]], [[[2, 5], [3, 6], [4, 6]]]))
    assert list(obj.blocked_cells) == [2]


def test_spatial_merge_capacity_preflight_counts_retirement_and_fragmentation(tracker):
    high = MAX_CELL_LABEL - 1
    head = [{0: 0, 1: 1}] * 2
    initial = spatial_movie(head + [{0: 0, 1: 1, 2: high}] * 5)
    obj = tracker(initial, batch_size=3)
    assert obj._manual_max_label() == high
    mark_apoptosis(obj, 1, 2)
    press(obj.PACP, "c")
    for geometry, plane in ((0, 1), (1, 2), (2, 3)):
        pick(obj, geometry, 2, plane)
    before = rejection_state(obj)

    with pytest.raises(OverflowError, match="Maximum cell label capacity exceeded"):
        press(obj.PACP, "enter")

    assert rejection_state(obj) == before
    pick(obj, 2, 2, 3)
    press(obj.PACP, "enter")
    assert obj.PACP.current_state is None
    assert pending(obj.label_correspondance_T) == {t: [[1, MAX_CELL_LABEL]] for t in range(3, 7)}
    provisional = spatial_movie(head + [{0: 0, 1: 0, 2: high}] + [{0: 0, 1: MAX_CELL_LABEL, 2: high}] * 4)
    assert_merge_rasters(obj, initial, provisional)
    expected = spatial_movie(head + [{0: 0, 1: 0, 2: 2}] + [{0: 0, 1: 3, 2: 2}] * 4)
    close_and_reopen(obj, expected, ([], []))


def test_spatial_fragment_redraw_preserves_display_ownership(tracker):
    initial = np.zeros((7, 5, 16, 16), dtype=np.uint16)
    initial[:, 1, 4:6, 3:5] = 1
    initial[:, 2, 3:6, 9:12] = 2
    initial[:, 1, 4:6, 5:7] = 3
    initial[2, 1, 4:6, 5:7] = 0
    initial[2, 0, 4:6, 5:7] = 3
    obj = tracker(initial, batch_size=3)
    obj._plot_args["plot_scale"] = 0.5
    obj.PACP.batch_scroll(1)
    assert obj._plot_args["mask_scale_yx"] == (0.5, 0.5)

    press(obj.PACP, "c")
    position(obj, 3, 2)
    right_click(obj.PACP, (5, 2))
    position(obj, 3, 1)
    right_click(obj.PACP, (1, 2))
    assert obj.PACP.list_of_cells == [[1, 2, 1], [0, 1, 1]]
    layers = (obj._masks_stack, obj._outlines_stack)
    untouched = [layer[0].copy() for layer in layers]
    press(obj.PACP, "enter")

    assert list(obj.unique_labels) == [2, 0, 1, 3]
    palette = obj._plot_args["labels_colors"]
    for layer, before, alpha in zip(layers, untouched, (0, 1)):
        np.testing.assert_array_equal(layer[0], before)
        # At half resolution, columns 1 and 2 sample native columns 3 and 5.
        np.testing.assert_array_equal(layer[2, 1, 2, 1], np.rint(np.append(palette[0], alpha) * 255))
        np.testing.assert_array_equal(layer[2, 1, 2, 2], np.rint(np.append(palette[2], alpha) * 255))
        np.testing.assert_array_equal(layer[2, 2, 1, 4], np.rint(np.append(palette[3], alpha) * 255))
    expected = initial.copy()
    expected[3][initial[3] == 2] = 1
    expected[4:][initial[4:] == 2] = 4
    assert_merge_rasters(obj, initial, expected)
    close_and_reopen(obj, expected, ([], []))
