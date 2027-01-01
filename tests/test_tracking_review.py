import numpy as np
import pytest

from qlivecell.celltrack.core.tracking.lap import assignment_pairs
from qlivecell.tracking_review import (
    diagnose_lap_pair, diagnose_raster_pair, division_suggestions, hint_suggestions, rank_suggestions,
    temporal_suggestions,
)


SETTINGS = dict(method="lap", max_lateral_displacement=5., max_axial_displacement=2., unmatched_cost=.5)


def objective(cost, pairs, nonmatch):
    return sum(cost[i, j] / 2 - nonmatch for i, j in pairs)


def test_component_forbid_and_force_margins_equal_full_reference():
    left = np.array([[0, 0, 0], [0, 1, 0], [0, 30, 0], [0, 31, 1]], dtype=float)
    right = np.array([[0, .8, 0], [0, 1.6, 0], [0, 30.1, 0], [0, 31.7, 0]], dtype=float)
    cost = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2) / 5
    eligible = cost <= 1
    optimum = assignment_pairs(cost, eligible, .5)
    baseline = objective(cost, optimum, .5)
    for links in (optimum, [(0, 1), (1, 0), (2, 2), (3, 3)]):
        result = diagnose_lap_pair(range(4), left, range(4), right, observations=(4, 5),
                                   voxel_size_zyx=(1, 1, 1), tracking_args=SETTINGS, links=links)
        assert result["component_count"] == 2
        for row, (i, j) in zip(result["suggestions"], links):
            forbidden = eligible.copy()
            forbidden[i, j] = False
            forced = eligible.copy()
            forced[i] = forced[:, j] = False
            excluded = objective(cost, assignment_pairs(cost, forbidden, .5), .5) - baseline
            included = cost[i, j] / 2 - .5 + objective(cost, assignment_pairs(cost, forced, .5), .5) - baseline
            measurements = row["measurements"]
            assert measurements["global_exclusion_margin"] == pytest.approx(excluded)
            assert measurements["global_inclusion_penalty"] == pytest.approx(included)


def test_local_conflict_can_be_part_of_unique_global_optimum():
    left = [[0, 0, 0], [0, 2, 0]]
    right = [[0, 1.5, 0], [0, 4, 0]]
    result = diagnose_lap_pair([3, 4], left, [8, 9], right, observations=(0, 1),
                               voxel_size_zyx=(1, 1, 1), tracking_args=SETTINGS, links=[(3, 8), (4, 9)])
    row = result["suggestions"][0]
    assert row["measurements"]["local_margin"] < 0
    assert row["measurements"]["global_exclusion_margin"] > 0
    assert row["measurements"]["global_inclusion_penalty"] == 0


def test_component_bound_avoids_unrequested_full_solve():
    points = [[0, i, 0] for i in range(6)]
    options = dict(observations=(3, 4), voxel_size_zyx=(1, 1, 1), tracking_args=SETTINGS, max_component_vertices=4)
    result = diagnose_lap_pair(range(6), points, range(6), points, links=[(0, 0)], **options)
    row = result["suggestions"][0]
    assert row["measurements"]["global_status"] == "component_limit"
    assert row["measurements"]["global_exclusion_margin"] is None
    with pytest.raises(ValueError, match="solve limit"):
        diagnose_lap_pair(range(6), points, range(6), points, **options)


def test_native_raster_measures_explanation_navigation_and_elapsed_motion():
    previous = np.zeros((3, 13, 14), dtype=np.uint16)
    current = previous.copy()
    previous[0, 4:6, 4:6] = 4
    previous[2, 4:6, 4:6] = 4
    current[0, 4:6, 7:9] = 9
    current[2, 4:6, 7:9] = 9
    current[0, 4, 8] = 0
    previous.flags.writeable = current.flags.writeable = False
    result = diagnose_raster_pair(
        previous, current, observations=(4, 5), voxel_size_zyx=(2., .7, 1.2), tracking_args=SETTINGS,
        links=[(3, 8)], history={3: ((1., 4.5, 4.0), 0.)}, elapsed_times=(1., 2.5),
        review_limits={"min_iou": .1, "max_size_change": .1, "max_motion_lateral": .4},
    )
    row = result["suggestions"][0]
    assert row["navigation"][0][1] in (0, 2) and row["navigation"][1][1] in (0, 2)
    assert row["measurements"]["motion_elapsed_s"] == 1.5
    assert row["measurements"]["mask_iou"] == 0.
    assert row["measurements"]["relative_size_change"] == .125
    assert set(row["reasons"]) == {"low_native_mask_overlap", "abrupt_native_size_change", "motion_inconsistency"}


def test_gate_failures_and_unmatched_fragment_candidates_are_distinct():
    result = diagnose_lap_pair([2, 4], [[0, 0, 0], [0, 1, 0]], [3, 9], [[0, .1, 0], [0, 12, 0]],
                               observations=(1, 2), voxel_size_zyx=(1, 1, 1), tracking_args=SETTINGS, links=[(2, 9)])
    assert result["suggestions"][0]["reasons"] == ("outside_assignment_gate",)
    appearance = rank_suggestions(result["suggestions"], kind="appearance", measurement="gated_candidates")
    assert appearance[0]["endpoints"] == ((2, 3),)
    assert "possible_fragment_with_gated_neighbor" in appearance[0]["reasons"]


def test_shared_types_and_observation_specific_proposals():
    hinted = hint_suggestions([([2], []), ([], [3])], observations=[4, 9], planes={(4, 2): 5})
    assert [(row["type"], row["navigation"]) for row in hinted] == [("appearance", ((4, 5),)),
                                                                   ("disappearance", ((9, None),))]
    temporal = temporal_suggestions({2: [4, 8], 3: [10]}, inspected_observations=[4, 5, 8, 10],
                                     gap_links=[((8, 2), (10, 3))],
                                     elapsed_times_s={4: 1., 8: 8., 10: 12.5},
                                     gap_measurements={((8, 2), (10, 3)): {"gap_cost": .3}})
    assert temporal[0]["measurements"] == {"missing_observations": (5,), "uninspected_observations": (6, 7),
                                           "gap_elapsed_s": 7.}
    assert temporal[1]["type"] == "gap_reconnection"
    assert temporal[1]["measurements"] == {"skipped_count": 1, "gap_elapsed_s": 4.5, "gap_cost": .3}
    proposal = dict(mother_detection=(8, 3), daughter_detections=[(9, 3), (9, 7)], measurements={"separation_um": 3.})
    for source in ("geometric", "trackastra"):
        row = division_suggestions([proposal], source=source)[0]
        assert row["endpoints"] == ((8, 2), (9, 2), (9, 6))
        assert row["type"] == "division" and row["source"] == source


@pytest.mark.parametrize("links,match", [([(0, 2)], "absent"), ([(0, 0), (0, 1)], "one-to-one")])
def test_bad_provided_links_are_rejected(links, match):
    points = [[0, 1, 1], [0, 2, 2]]
    with pytest.raises(ValueError, match=match):
        diagnose_lap_pair([0, 1], points, [0, 1], points, observations=(0, 1), voxel_size_zyx=(1, 1, 1),
                           tracking_args=SETTINGS, links=links)


def test_reuses_actual_appearance_disappearance_hints_and_confirmed_suppression():
    from types import SimpleNamespace
    from numba.typed import List
    from qlivecell import cellSegTrack

    mitoses = List([List([List([2, 0]), List([5, 1]), List([6, 1])])])
    apoptosis = List([List([3, 0])])
    view = SimpleNamespace(hints=[], total_times=2, mitotic_events=mitoses, apoptotic_events=apoptosis,
                           unique_labels_T=[np.array([2, 3, 7]), np.array([5, 6, 8])])
    cellSegTrack._get_hints(view)
    items = hint_suggestions(view.hints)
    assert {(item["type"], item["endpoints"]) for item in items} == {
        ("disappearance", ((0, 7),)), ("appearance", ((1, 8),)),
    }


def test_explains_the_specific_local_competitor_and_preserves_input():
    before = [[0, 0, 0], [0, 0, 2]]
    after = [[0, 0, 1.5], [0, 0, 4]]
    links = [(0, 4), (1, 5)]
    report = diagnose_lap_pair([0, 1], before, [4, 5], after, observations=(7, 8),
                               tracking_args=SETTINGS, voxel_size_zyx=(1, 1, 1), links=links)
    measured = report["suggestions"][0]["measurements"]
    assert measured["best_local_alternative"] == ((7, 1), (8, 4))
    assert measured["local_alternative_kind"] == "association"
    assert links == [(0, 4), (1, 5)]


@pytest.mark.parametrize("solver", ["dense", "connected_components"])
@pytest.mark.parametrize("weights", [{"distance": 1.}, {"distance": 0., "overlap": 1., "size": 1.}])
def test_adjacent_motion_uses_actual_seconds_and_observed_masks(solver, weights):
    from qlivecell.celltrack.core.tracking.lap import lap_arguments, lap_distances, track_lap

    rasters = np.zeros((3, 1, 1, 24), dtype=np.uint16)
    rasters[0, 0, 0, 7:14] = 4
    rasters[1, 0, 0, 9:16] = 6
    rasters[2, 0, 0, 14:23] = 10
    rasters.flags.writeable = False
    stream = [([label], [[0., x, 0.]], raster, time)
              for label, x, raster, time in zip((3, 5, 9), (10., 12., 18.), rasters, (0., 2., 8.))]
    settings = dict(SETTINGS, max_lateral_displacement=2., max_axial_displacement=0.,
                    lateral_distance_units="px", axial_distance_units="planes",
                    unmatched_cost=.6, cost_weights=weights, solver=solver)
    options = dict(observations=(1, 2), voxel_size_zyx=(None, None, None),
                   history={5: ((0., 0., 10.), 0.)}, elapsed_times=(2., 8.), links=[(5, 9)])
    for model, eligible in (("constant_velocity", True), ("last", False)):
        args = lap_arguments(dict(settings, motion_model=model))
        distance_calibration = lap_distances((None, None, None), args, 1)
        actual = track_lap(stream, args, distance_calibration, n_z_planes=1)
        assert actual == [[], [[5, 3]], [[9, 3 if eligible else 4]]]
        report = diagnose_raster_pair(rasters[1], rasters[2], tracking_args=args, **options)
        measured = report["suggestions"][0]["measurements"]
        assert measured["eligible"] is eligible
        assert report["eligible_edge_count"] == int(eligible)
        assert measured["lateral_displacement"] == 6.
        assert measured["lateral_units"] == "px"
        assert measured["motion_lateral_residual"] == 0.
        assert measured["motion_elapsed_s"] == 6.
        assert measured["mask_iou"] == pytest.approx(1 / 7)
        assert (measured["previous_native_sites"], measured["current_native_sites"]) == (7, 9)
        expected = 0. if weights["distance"] else ((1 - 1 / 7) + (1 - 7 / 9)) / 2
        if eligible:
            assert measured["assignment_cost"] == pytest.approx(expected)
        else:
            assert measured["assignment_cost"] is None


@pytest.mark.parametrize("history", [None, {5: ((0., 0., 10.), None)}])
def test_motion_without_timed_history_uses_the_last_center(history):
    args = dict(SETTINGS, motion_model="constant_velocity", max_lateral_displacement=2.)
    result = diagnose_lap_pair(
        [5], [[0., 0., 12.]], [9, 10], [[0., 0., 14.], [0., 0., 18.]],
        observations=(1, 2), tracking_args=args, voxel_size_zyx=(1., 1., 1.),
        elapsed_times=(2., 8.), history=history, links=[(5, 9)],
    )
    measured = result["suggestions"][0]["measurements"]
    assert measured["eligible"] is True
    assert result["eligible_edge_count"] == 1
    assert measured["lateral_displacement"] == measured["motion_lateral_residual"] == 2.
    assert measured["motion_prediction_basis"] == "last_observed_center"


def test_point_diagnostics_keep_axial_sampling_when_only_history_leaves_plane_zero():
    args = dict(SETTINGS, motion_model="constant_velocity", max_axial_displacement=1.5)
    result = diagnose_lap_pair(
        [5], [[0., 0., 12.]], [9], [[0., 0., 12.]], observations=(1, 2),
        tracking_args=args, voxel_size_zyx=(2., .7, .4), history={5: ((1., 0., 12.), 0.)},
        elapsed_times=(2., 4.), links=[(5, 9)],
    )
    measured = result["suggestions"][0]["measurements"]
    assert measured["eligible"] is False
    assert measured["axial_displacement"] == 0.
    assert measured["motion_axial_residual"] == 2.


@pytest.mark.parametrize("elapsed_times,earlier_time", [
    (None, 0.), ((True, 8.), 0.), ((2., 8. + 0j), 0.), ((2., np.inf), 0.),
    ((2., 2.), 0.), ((-1.e308, 1.e308), None), ((2., 8.), 2.),
    ((2., 8.), np.bool_(False)), ((2., 8.), 10**400),
])
def test_motion_diagnostics_apply_native_elapsed_time_validation(elapsed_times, earlier_time):
    with pytest.raises(ValueError, match="elapsed acquisition times"):
        diagnose_lap_pair(
            [5], [[0., 0., 12.]], [], [], observations=(1, 2),
            tracking_args=dict(SETTINGS, motion_model="constant_velocity"), voxel_size_zyx=(1., 1., 1.),
            elapsed_times=elapsed_times, history={5: ((0., 0., 10.), earlier_time)},
        )


def test_confirmed_events_use_observation_and_tracked_id_and_hint_repeats_merge():
    from types import SimpleNamespace
    from numba.typed import List
    from qlivecell import cellSegTrack

    mitoses = List([List([List([10, 0]), List([50, 1]), List([60, 1])])])
    apoptosis = List([List([20, 0])])
    # The same local and tracked numeric labels recur in the second pair.
    # Local ID 50 is an unrelated detection, with tracked ID 70.
    left_ids, right_ids = (1, 2, 3, 4), (1, 2, 50, 4)
    left_tracked, right_tracked = (10, 20, 30, 40), (50, 60, 70, 80)
    view = SimpleNamespace(
        hints=[], total_times=4, mitotic_events=mitoses, apoptotic_events=apoptosis,
        unique_labels_T=list(map(np.array, (left_tracked, right_tracked) * 2)),
    )
    cellSegTrack._get_hints(view)
    local_to_tracked = {
        (time, local_label): tracked_label
        for time, (local_ids, tracked) in enumerate(((left_ids, left_tracked), (right_ids, right_tracked)) * 2)
        for local_label, tracked_label in zip(local_ids, tracked)
    }
    points = [[0., 0., x] for x in range(4)]
    for left_time, expected_left, expected_right in (
        (0, (3, 4), (50, 4)), (2, left_ids, right_ids),
    ):
        right_time = left_time + 1
        expected = {("disappearance", ((left_time, label),)) for label in expected_left}
        expected |= {("appearance", ((right_time, label),)) for label in expected_right}
        options = dict(
            observations=(left_time, right_time), tracking_args=SETTINGS, voxel_size_zyx=(1., 1., 1.),
            links=[], tracked_ids=local_to_tracked, mitotic_events=mitoses, apoptotic_events=apoptosis,
        )
        standalone = diagnose_lap_pair(left_ids, points, right_ids, points, **options)["suggestions"]
        assert {(item["type"], item["endpoints"]) for item in standalone} == expected
        adjacent_hints = [[list(appeared), list(disappeared)]
                          for appeared, disappeared in view.hints[left_time:right_time + 1]]
        if left_time == 0:
            # A hint already collected before those annotations still obeys them.
            adjacent_hints[0][1].extend([10, 20])
            adjacent_hints[1][0].extend([50, 60])
        combined = diagnose_lap_pair(
            left_ids, points, right_ids, points, hints=adjacent_hints, **options,
        )["suggestions"]
        assert len(combined) == len(expected)
        assert {(item["type"], item["endpoints"]) for item in combined} == expected
        assert all("existing_tracking_hint" in item["reasons"] for item in combined)
        assert all("gated_candidates" in item["measurements"] for item in combined)


def test_stale_hints_for_same_tracked_id_leave_only_the_supplied_continuation():
    report = diagnose_lap_pair(
        [1], [[0., 0., 2.]], [2], [[0., 0., 3.]],
        observations=(4, 5), tracking_args=SETTINGS, voxel_size_zyx=(1., 1., 1.),
        links=[(1, 2)], tracked_ids={(4, 1): 10, (5, 2): 10},
        hints=[([], [10]), ([10], [])],
    )
    assert [(item["type"], item["endpoints"]) for item in report["suggestions"]] == [
        ("association", ((4, 1), (5, 2))),
    ]


def test_hint_validation_preserves_unmatched_endpoints_and_one_sided_tracked_ids():
    report = diagnose_lap_pair(
        [1, 3], [[0., 0., 2.], [0., 0., 10.]], [2, 4], [[0., 0., 3.], [0., 0., 11.]],
        observations=(4, 5), tracking_args=SETTINGS, voxel_size_zyx=(1., 1., 1.),
        links=[(3, 4)], tracked_ids={(4, 1): 10, (5, 2): 10, (4, 3): 20, (5, 4): 30},
        hints=[([], [10, 20]), ([10, 30], [])],
    )
    endpoints = {(item["type"], item["endpoints"][0]): item for item in report["suggestions"]
                 if item["type"] != "association"}
    for kind, endpoint in (("disappearance", (4, 1)), ("appearance", (5, 2))):
        item = endpoints[kind, endpoint]
        assert item["reasons"] == ("unmatched_endpoint", "possible_fragment_with_gated_neighbor")
        assert item["measurements"]["gated_candidates"] == 1
    for kind, endpoint in (("disappearance", (4, 3)), ("appearance", (5, 4))):
        item = endpoints[kind, endpoint]
        assert item["reasons"] == ("existing_tracking_hint",)
        assert item["source"] == "qlivecell_hints"
    assert len(endpoints) == 4
