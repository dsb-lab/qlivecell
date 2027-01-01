"""Read-only tracking review items and component-wise LAP diagnostics.

The objective follows the native qlivecell adjacent LAP, with one nonmatch
term per unassigned endpoint. See Jaqaman et al. (2008), doi:10.1038/nmeth.1237.
"""
from collections import defaultdict
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np

from .analysis._labels import labels_array
from .celltrack.core.segmentation.overlap import compute_instance_overlaps
from .celltrack.core.tracking.lap import (
    _assignment_components, _improving_associations, _limit, _native_pair_costs,
    _spatial_assignment_edges, _validated_elapsed_time, assignment_arguments,
    assignment_distances, assignment_geometry, assignment_pairs, predict_tracking_center,
)
from .celltrack.core.tracking.tracking_tools import _tracking_observation_features


def _index(value):
    if (not isinstance(value, Integral) or isinstance(value, (bool, np.bool_, np.timedelta64))
            or value < 0):
        raise ValueError("Observation indices, logical labels and planes must be nonnegative integers.")
    return int(value)


def _endpoint(value):
    time, label = value
    return _index(time), _index(label)


def _confirmed_endpoint(event_cell):
    label, time = event_cell
    return _endpoint((time, label))


def _suggestion(kind, endpoints, reasons, measurements, *, source, planes=None):
    if planes is None:
        planes = (None,) * len(endpoints)
    return dict(type=kind, endpoints=tuple(endpoints), reasons=tuple(reasons), measurements=measurements,
                source=source, navigation=tuple((time, z) for (time, _), z in zip(endpoints, planes)))


def _planes_by_label(raster):
    if raster is None:
        return None
    planes = defaultdict(list)
    for plane, section in enumerate(raster):
        for value in np.unique(section):
            if value:
                planes[int(value) - 1].append(plane)
    return planes


def _sample_plane(planes, point, label):
    if planes is None:
        return int(np.floor(point[0] + .5))
    return min(planes[label], key=lambda z: abs(z - point[0]))


def rank_suggestions(suggestions, *, kind=None, measurement=None, ascending=True, limit=None):
    """Filter by suggestion type and rank a single measured quantity with stable ties."""
    if limit is not None:
        limit = _index(limit)
    rows = [row for row in suggestions if kind is None or row["type"] == kind]
    if measurement is not None:
        rows = [row for row in rows if row["measurements"].get(measurement) is not None]
        rows.sort(key=lambda row: row["measurements"][measurement], reverse=not ascending)
    return rows if limit is None else rows[:limit]


def _edge_arrays(previous, current, geometry):
    edges = _spatial_assignment_edges(previous, current, *geometry)
    if edges is not None:
        return edges
    # The production spatial search can decline extreme numeric inputs. Keep
    # its exact dense gates in this fallback without storing a full matrix.
    counts, columns, laterals, axials = [], [], [], []
    for before in previous:
        lateral, axial, eligible = assignment_geometry([before], current, *geometry, return_axial=True)
        allowed = eligible[0]
        columns.append(np.flatnonzero(allowed))
        laterals.append(lateral[0, allowed])
        axials.append(axial[0, allowed])
        counts.append(np.count_nonzero(allowed))
    return np.repeat(np.arange(len(previous)), counts), *map(np.concatenate, (columns, laterals, axials))


def _components(n, m, rows, columns, costs, nonmatch):
    improving = np.flatnonzero(_improving_associations(costs, nonmatch))
    groups = []
    edge_groups = {}
    if len(improving):
        for relative in _assignment_components(n, m, rows[improving], columns[improving]):
            group = improving[relative]
            for edge in group:
                edge_groups[int(edge)] = len(groups)
            groups.append(group)
    return groups, edge_groups


def _component_solution(group, rows, cols, costs, nonmatch, *, forbidden=None, forced=None):
    """Solve a restricted connected component with the production assignment primitive."""
    if forced is not None:
        remaining = group[(rows[group] != rows[forced]) & (cols[group] != cols[forced])]
        offset = costs[forced] / 2 - nonmatch
    elif forbidden is not None:
        remaining = group[group != forbidden]
        offset = 0.
    else:
        remaining = group
        offset = 0.
    if len(remaining) <= 1:
        if len(remaining) == 1:
            edge = remaining[0]
            return [(int(rows[edge]), int(cols[edge]))], float(offset + costs[edge] / 2 - nonmatch)
        return [], float(offset)
    left, row = np.unique(rows[remaining], return_inverse=True)
    right, col = np.unique(cols[remaining], return_inverse=True)
    matrix = np.zeros((len(left), len(right)))
    eligible = np.zeros(matrix.shape, dtype=bool)
    matrix[row, col] = costs[remaining]
    eligible[row, col] = True
    pairs = assignment_pairs(matrix, eligible, nonmatch)
    objective = offset + sum(matrix[i, j] / 2 - nonmatch for i, j in pairs)
    return [(int(left[i]), int(right[j])) for i, j in pairs], float(objective)


def _global_measurements(edge, groups, edge_groups, baselines, rows, columns, costs, nonmatch):
    if edge not in edge_groups:
        # Non-improving edges can join otherwise disconnected components.
        return dict(global_status="cannot_improve_nonmatch", global_exclusion_margin=0.,
                    global_inclusion_penalty=None)
    group_index = edge_groups[edge]
    if group_index not in baselines:
        return dict(global_status="component_limit", global_exclusion_margin=None, global_inclusion_penalty=None)
    group = groups[group_index]
    incumbent, base = baselines[group_index]
    pair = rows[edge], columns[edge]
    if pair in incumbent:
        _, constrained = _component_solution(group, rows, columns, costs, nonmatch, forbidden=edge)
        exclusion, inclusion = max(0., constrained - base), 0.
    else:
        _, constrained = _component_solution(group, rows, columns, costs, nonmatch, forced=edge)
        exclusion, inclusion = 0., max(0., constrained - base)
    return dict(global_status="evaluated", global_exclusion_margin=exclusion, global_inclusion_penalty=inclusion)


def _detections(ids, centers):
    ids = tuple(_index(label) for label in ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Detection labels must be unique within an observation.")
    if centers is None:
        raise ValueError("Supply the corresponding native centers in ZYX order.")
    centers = np.asarray(centers)
    if not len(ids) and centers.shape == (0,):
        centers = centers.reshape(0, 3)
    if centers.shape != (len(ids), 3) or centers.dtype.kind not in "iuf" or not np.isfinite(centers).all():
        raise ValueError("Supply one finite real ZYX center for each detection.")
    if np.any(centers < 0):
        raise ValueError("Native detection positions must be nonnegative.")
    return ids, centers.astype(float, copy=False)


def _elapsed(value):
    if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_, np.timedelta64))
            or not np.isfinite(float(value))):
        raise ValueError("Supply finite elapsed acquisition seconds.")
    return float(value)


def _motion_prediction(before_zxy, earlier, elapsed_times):
    start, stop = elapsed_times
    earlier_observation = None
    if earlier is not None and earlier[1] is not None:
        earlier_zyx, earlier_seconds = earlier
        earlier_seconds = _validated_elapsed_time(earlier_seconds, None, "Constant-velocity tracking")
        _validated_elapsed_time(start, earlier_seconds, "Constant-velocity tracking")
        earlier_observation = earlier_zyx[[0, 2, 1]], earlier_seconds
    return predict_tracking_center(before_zxy, stop, start, earlier_observation)


_THRESHOLDS = {
    "max_lateral_displacement": ("lateral_displacement", "large_lateral_displacement", np.greater),
    "max_axial_displacement": ("axial_displacement", "large_axial_displacement", np.greater),
    "min_iou": ("mask_iou", "low_native_mask_overlap", np.less),
    "max_size_change": ("relative_size_change", "abrupt_native_size_change", np.greater),
    "max_motion_lateral": ("motion_lateral_residual", "motion_inconsistency", np.greater),
    "max_local_margin": ("local_margin", "close_local_alternative", np.less_equal),
    "max_global_margin": ("global_exclusion_margin", "close_global_alternative", np.less_equal),
}


def _link_reasons(measured, limits):
    reasons = []
    if not measured["eligible"]:
        reasons.append("outside_assignment_gate")
    local = measured.get("local_margin")
    if local is not None and local < 0:
        reasons.append("cheaper_local_endpoint_alternative")
    inclusion = measured.get("global_inclusion_penalty")
    exclusion = measured.get("global_exclusion_margin")
    if measured.get("global_status") == "cannot_improve_nonmatch":
        reasons.append("link_cannot_improve_two_nonmatches")
    elif inclusion is not None and inclusion > 0:
        reasons.append("forcing_link_worsens_global_objective")
    elif exclusion == 0:
        reasons.append("globally_tied_alternative")
    for key, threshold in limits.items():
        field, reason, compare = _THRESHOLDS[key]
        value = measured.get(field)
        if value is not None and compare(value, threshold):
            reasons.append(reason)
    return reasons


def diagnose_lap_pair(previous_ids, previous_centers_zyx, current_ids, current_centers_zyx, *,
                      observations, tracking_args, voxel_size_zyx, links=None, rasters=None,
                      history=None, elapsed_times=None, review_limits=None, max_component_vertices=128,
                      tracked_ids=None, mitotic_events=(), apoptotic_events=(), hints=None):
    """Evaluate native LAP links or describe a hypothetical optimum when links is omitted.

    Each supplied link contains the previous and current frame-local logical
    labels. The entire evidence graph is defined by the supplied centers,
    native masks and LAP settings. Global margins cover the adjacent pair
    objective, with exact component re-solves up to the requested size.
    For constant velocity, supply the two elapsed acquisition times and any
    known earlier positions and seconds keyed by previous frame-local label.

    Confirmed events and the two optional qlivecell hint rows use tracked
    logical labels. Supply (observation, local label) to tracked label
    overrides in tracked_ids. Omitted entries use the same local and tracked
    label. Hints apply only to tracked labels present on one side of the
    pair. Returned endpoints remain frame-local.
    """
    t0, t1 = map(_index, observations)
    if t1 != t0 + 1:
        raise ValueError("LAP pair diagnostics require consecutive acquired observations.")
    previous_ids, previous = _detections(previous_ids, previous_centers_zyx)
    current_ids, current = _detections(current_ids, current_centers_zyx)
    args = assignment_arguments(tracking_args)
    if "method" in tracking_args and tracking_args["method"] not in ("lap", "assignment"):
        raise ValueError("These costs describe the native LAP objective.")
    use_motion = args.get("motion_model") == "constant_velocity"
    limit = _index(max_component_vertices)
    thresholds = {}
    for key, value in (review_limits or {}).items():
        if key not in _THRESHOLDS:
            raise ValueError(f"Unknown review limit {key!r}.")
        thresholds[key] = _limit(value, key, zero=True)
        if key in ("min_iou", "max_size_change") and thresholds[key] > 1:
            raise ValueError(f"{key} must lie in [0, 1].")
    if elapsed_times is not None:
        elapsed_times = tuple(elapsed_times)
        if len(elapsed_times) != 2:
            raise ValueError("Supply elapsed acquisition times for both observations.")
        start, stop = elapsed_times
        start = _validated_elapsed_time(start, None, "LAP pair diagnostics")
        elapsed_times = start, _validated_elapsed_time(stop, start, "LAP pair diagnostics")
    elif use_motion:
        raise ValueError("Constant-velocity tracking requires elapsed acquisition times for both observations.")
    if history is None:
        history = {}
    else:
        if not isinstance(history, Mapping):
            raise TypeError("History must map previous logical labels to (ZYX, elapsed seconds or None).")
        history = {label: (_detections([label], [value[0]])[1][0], value[1]) for label, value in history.items()}
    if rasters is None:
        previous_raster = current_raster = None
        if any(args["cost_weights"].get(name, 0) for name in ("overlap", "size")):
            raise ValueError("Native overlap and size costs require both native rasters.")
        axial_history = any(label in history and history[label][0][0] != 0 for label in previous_ids)
        slices = 2 if np.any(previous[:, 0]) or np.any(current[:, 0]) or axial_history else 1
    else:
        previous_raster, current_raster = map(labels_array, rasters)
        if previous_raster.ndim == 2:
            previous_raster = previous_raster[None]
        if current_raster.ndim == 2:
            current_raster = current_raster[None]
        if previous_raster.shape != current_raster.shape:
            raise ValueError("Paired rasters must share a native grid.")
        slices = previous_raster.shape[0]
        for raster, ids, centers in ((previous_raster, previous_ids, previous), (current_raster, current_ids, current)):
            if np.any(centers > np.asarray(raster.shape) - 1):
                raise ValueError("Detection centers must lie in the native grid.")
            values = set(map(int, np.unique(raster))) - {0}
            if values != {label + 1 for label in ids} or any(value > 65535 for value in values):
                raise ValueError("Logical detection labels must account for the positive native raster values.")
        previous_raster = previous_raster.astype(np.uint16, copy=False)
        current_raster = current_raster.astype(np.uint16, copy=False)
    spacing = tuple(None if v is None else _limit(v, "voxel spacing") for v in voxel_size_zyx)
    scale_yx, lateral_limit, axial_limit, z_scale = assignment_distances(spacing, args, slices)
    geometry = (scale_yx, lateral_limit, axial_limit, z_scale, args["max_displacement"])
    previous_zxy = previous[:, [0, 2, 1]]
    association_centers_zxy = previous_zxy
    if use_motion:
        association_centers_zxy = [
            _motion_prediction(center, history.get(label), elapsed_times)
            for label, center in zip(previous_ids, previous_zxy)
        ]
    rows, cols, lateral, axial = _edge_arrays(association_centers_zxy, current[:, [0, 2, 1]], geometry)
    nonmatch = args["unmatched_cost"]
    costs = _native_pair_costs(lateral, axial, args, previous_raster, current_raster,
                               previous_ids, current_ids, rows, cols, slices)
    groups, edge_groups = _components(len(previous), len(current), rows, cols, costs, nonmatch)
    baselines = {}
    for group_index, group in enumerate(groups):
        vertices = len(np.unique(rows[group])) + len(np.unique(cols[group]))
        if vertices > limit:
            if links is None:
                raise ValueError("Supply observed links for diagnostic components above the solve limit.")
            continue
        pairs, objective = _component_solution(group, rows, cols, costs, nonmatch)
        baselines[group_index] = set(pairs), objective
    if links is None:
        selected = sorted(pair for pairs, _ in baselines.values() for pair in pairs)
        selection_basis = "hypothetical_lap_optimum"
    else:
        before_index = {label: i for i, label in enumerate(previous_ids)}
        after_index = {label: j for j, label in enumerate(current_ids)}
        try:
            selected = [(before_index[_index(left)], after_index[_index(right)]) for left, right in links]
        except KeyError as error:
            raise ValueError("A supplied link references an absent detection.") from error
        if (len({i for i, _ in selected}) != len(selected)
                or len({j for _, j in selected}) != len(selected)):
            raise ValueError("Supplied links must be one-to-one.")
        selection_basis = "supplied_associations"
    lookup = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(rows, cols))}
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for k, (i, j) in enumerate(zip(rows, cols)):
        outgoing[int(i)].append(k)
        incoming[int(j)].append(k)
    if rasters is not None:
        before_sizes, after_sizes, overlaps = compute_instance_overlaps(previous_raster, current_raster)
    previous_planes = _planes_by_label(previous_raster)
    current_planes = _planes_by_label(current_raster)
    suggestions = []
    for i, j in selected:
        left, right = previous_ids[i], current_ids[j]
        edge = lookup.get((i, j))
        delta = current[j] - previous[i]
        measured = dict(eligible=edge is not None, lateral_displacement=float(np.linalg.norm(delta[1:] * scale_yx)),
                        axial_displacement=float(abs(delta[0]) * z_scale),
                        lateral_units=args.get("lateral_distance_units", args.get("distance_units")),
                        axial_units=args.get("axial_distance_units", args.get("z_th_units")),
                        assignment_cost=None, local_margin=None,
                        unmatched_pair_cost=2 * nonmatch, global_status="outside_gate",
                        global_exclusion_margin=None, global_inclusion_penalty=None)
        if edge is not None:
            alternatives = (k for k in outgoing[i] + incoming[j] if k != edge)
            best = min(alternatives, key=lambda k: (costs[k], previous_ids[rows[k]], current_ids[cols[k]]),
                       default=None)
            if best is not None and costs[best] < 2 * nonmatch:
                cheaper = costs[best]
                alternative = ((t0, previous_ids[rows[best]]), (t1, current_ids[cols[best]]))
                alternative_kind = "association"
            else:
                cheaper = 2 * nonmatch
                alternative = ((t0, left), (t1, right))
                alternative_kind = "two_nonmatches"
            measured.update(assignment_cost=float(costs[edge]), local_margin=float(cheaper - costs[edge]),
                            best_local_alternative=alternative, local_alternative_kind=alternative_kind,
                            **_global_measurements(edge, groups, edge_groups, baselines, rows, cols, costs, nonmatch))
        if rasters is not None:
            first, second = before_sizes[left + 1], after_sizes[right + 1]
            measured.update(mask_iou=float(overlaps.get((left + 1, right + 1), {}).get("iou", 0.)),
                            previous_native_sites=first, current_native_sites=second,
                            relative_size_change=1 - min(first, second) / max(first, second))
        earlier = history.get(left)
        if earlier is not None:
            step_residual = delta - (previous[i] - earlier[0])
            measured["step_lateral_change"] = float(np.linalg.norm(step_residual[1:] * scale_yx))
        timed_history = elapsed_times is not None and earlier is not None and earlier[1] is not None
        if use_motion or timed_history:
            prediction_zxy = (association_centers_zxy[i] if use_motion
                              else _motion_prediction(previous_zxy[i], earlier, elapsed_times))
            residual = current[j] - prediction_zxy[[0, 2, 1]]
            measured.update(motion_lateral_residual=float(np.linalg.norm(residual[1:] * scale_yx)),
                            motion_axial_residual=float(abs(residual[0]) * z_scale),
                            motion_elapsed_s=elapsed_times[1] - elapsed_times[0],
                            motion_prediction_basis="constant_velocity" if timed_history else "last_observed_center")
        planes = _sample_plane(previous_planes, previous[i], left), _sample_plane(current_planes, current[j], right)
        suggestions.append(_suggestion("association", ((t0, left), (t1, right)), _link_reasons(measured, thresholds),
                                       measured, source="native_lap_diagnostics", planes=planes))

    explained_disappearances = {_confirmed_endpoint(event) for event in apoptotic_events}
    explained_appearances = set()
    for mother, first_daughter, second_daughter in mitotic_events:
        explained_disappearances.add(_confirmed_endpoint(mother))
        explained_appearances.update(map(_confirmed_endpoint, (first_daughter, second_daughter)))
    hinted_endpoints = set()
    if hints is not None:
        hinted_endpoints = {(item["type"], item["endpoints"][0])
                            for item in hint_suggestions(hints, observations=(t0, t1))}
    tracked_ids = {} if tracked_ids is None else tracked_ids
    if not isinstance(tracked_ids, Mapping):
        raise TypeError("Tracked IDs must map (observation, local label) to tracked labels.")
    tracked_labels_by_observation = {
        time: [_index(tracked_ids.get((time, label), label)) for label in ids]
        for time, ids in ((t0, previous_ids), (t1, current_ids))
    }
    previous_tracked = set(tracked_labels_by_observation[t0])
    current_tracked = set(tracked_labels_by_observation[t1])
    if len(previous_tracked) != len(previous_ids) or len(current_tracked) != len(current_ids):
        raise ValueError("Tracked labels must be unique within an observation.")
    shared_tracked_labels = previous_tracked & current_tracked
    for kind, time, ids, centers, planes, used, neighbors, explained in (
        ("disappearance", t0, previous_ids, previous, previous_planes, {i for i, _ in selected},
         outgoing, explained_disappearances),
        ("appearance", t1, current_ids, current, current_planes, {j for _, j in selected},
         incoming, explained_appearances),
    ):
        tracked_labels = tracked_labels_by_observation[time]
        for index, (label, tracked_label) in enumerate(zip(ids, tracked_labels)):
            tracked_endpoint = time, tracked_label
            unmatched = index not in used
            hinted = tracked_label not in shared_tracked_labels and (kind, tracked_endpoint) in hinted_endpoints
            if tracked_endpoint in explained or not (unmatched or hinted):
                continue
            reasons, measured = [], {}
            if unmatched:
                count = len(neighbors[index])
                reasons.append("unmatched_endpoint")
                measured["gated_candidates"] = count
                if count:
                    reasons.append("possible_fragment_with_gated_neighbor")
                    edge = min(neighbors[index], key=lambda k: (costs[k], int(rows[k]), int(cols[k])))
                    neighbor = (t1, current_ids[cols[edge]]) if kind == "disappearance" else (t0, previous_ids[rows[edge]])
                    measured.update(best_gated_neighbor=neighbor, best_gated_cost=float(costs[edge]))
            if hinted:
                reasons.append("existing_tracking_hint")
            source = "native_lap_diagnostics" if unmatched else "qlivecell_hints"
            suggestions.append(_suggestion(kind, ((time, label),), reasons, measured, source=source,
                                           planes=(_sample_plane(planes, centers[index], label),)))
    return dict(suggestions=suggestions, links=[(previous_ids[i], current_ids[j]) for i, j in selected],
                selection_basis=selection_basis, eligible_edge_count=len(costs), component_count=len(groups))


def diagnose_raster_pair(previous, current, *, observations, tracking_args, voxel_size_zyx,
                         analysis_images=None, **options):
    """Measure production-default tracking centers directly from native rasters."""
    from .celltrack.core.tracking.tracking import _tracking_center_options, fill_tracking_args

    args = fill_tracking_args(tracking_args)
    center_options = _tracking_center_options(args)
    images = (None, None) if analysis_images is None else analysis_images
    frames = []
    for raster, image in zip((previous, current), images, strict=True):
        raster = labels_array(raster)
        if raster.ndim == 2:
            raster = raster[None, ...]
            if image is not None:
                image = np.asarray(image)[None, ...]
        if center_options[0] == "weighted" or center_options[2] == "maximum_fluorescence":
            if image is None or np.shape(image) != raster.shape or np.asarray(image).dtype.kind not in "iuf":
                raise ValueError("Fluorescence tracking centers require aligned real analysis images.")
            image = np.asarray(image)
        ids, _, _, centers = _tracking_observation_features(raster, image, None, center_options)
        centers = np.asarray(centers).reshape(-1, 3)[:, [0, 2, 1]]
        frames.append((raster, ids, centers))
    return diagnose_lap_pair(*frames[0][1:], *frames[1][1:], observations=observations,
                             tracking_args=args, voxel_size_zyx=voxel_size_zyx,
                             rasters=(frames[0][0], frames[1][0]), **options)


def hint_suggestions(hints, *, observations=None, planes=None):
    """Adapt qlivecell's existing [appeared, disappeared] hints without editing them."""
    indices = range(len(hints)) if observations is None else observations
    planes = {} if planes is None else planes
    items = []
    for index, (appeared, disappeared) in zip(indices, hints, strict=True):
        index = _index(index)
        for kind, labels in (("appearance", appeared), ("disappearance", disappeared)):
            for label in labels:
                endpoint = (index, _index(label))
                z = planes.get(endpoint)
                items.append(_suggestion(kind, (endpoint,), ("existing_tracking_hint",), {},
                                         source="qlivecell_hints", planes=(None if z is None else _index(z),)))
    return items


def temporal_suggestions(trajectories, *, inspected_observations, gap_links=(), elapsed_times_s=None,
                         gap_measurements=None):
    """Review interruptions and supplied gap links with optional acquisition times and evidence."""
    def elapsed_between(before, after):
        if elapsed_times_s is None or before not in elapsed_times_s or after not in elapsed_times_s:
            return None
        start, stop = elapsed_times_s[before], elapsed_times_s[after]
        if start is None or stop is None:
            return None
        duration = _elapsed(stop) - _elapsed(start)
        if duration <= 0 or not np.isfinite(duration):
            raise ValueError("Gap endpoint times must define a finite positive duration.")
        return duration

    gap_measurements = {} if gap_measurements is None else gap_measurements
    inspected = {_index(time) for time in inspected_observations}
    items = []
    known = {}
    for label, observations in trajectories.items():
        label = _index(label)
        positions = sorted({_index(time) for time in observations})
        if any(time not in inspected for time in positions):
            raise ValueError("Trajectory points must refer to inspected acquisition positions.")
        known[label] = set(positions)
        for before, after in zip(positions, positions[1:]):
            missing = tuple(t for t in range(before + 1, after) if t in inspected)
            unknown = tuple(t for t in range(before + 1, after) if t not in inspected)
            if missing:
                items.append(_suggestion("fragmented_trajectory", ((before, label), (after, label)),
                                         ("same_identity_missing_in_inspected_observations",),
                                         dict(missing_observations=missing, uninspected_observations=unknown,
                                              gap_elapsed_s=elapsed_between(before, after)),
                                         source="trajectory_observations"))
    for left, right in gap_links:
        left, right = _endpoint(left), _endpoint(right)
        if right[0] <= left[0] + 1 or any(t not in known.get(label, ()) for t, label in (left, right)):
            raise ValueError("Gap links must join supplied detections across at least one observation.")
        measures = dict(gap_measurements.get((left, right), {}))
        measures.update(skipped_count=right[0] - left[0] - 1, gap_elapsed_s=elapsed_between(left[0], right[0]))
        items.append(_suggestion("gap_reconnection", (left, right), ("supplied_gap_association",),
                                 measures, source="supplied_gap_links"))
    return items


def division_suggestions(proposals, *, source, planes=None):
    """Adapt detected mothers/daughters (observation, stored value) to review items."""
    if source not in ("geometric", "trackastra"):
        raise ValueError("Division proposals must declare geometric or trackastra provenance.")
    planes = {} if planes is None else planes
    output = []
    for proposal in proposals:
        if proposal.get("status", "proposed") not in ("proposed", "predicted"):
            raise ValueError("Only unconfirmed divisions may enter the review queue.")
        mother = _endpoint(proposal["mother_detection"])
        daughters = tuple(sorted(map(_endpoint, proposal["daughter_detections"])))
        if (len(daughters) != 2 or daughters[0] == daughters[1] or daughters[0][0] != daughters[1][0]
                or mother[0] >= daughters[0][0] or any(value < 1 for _, value in (mother, *daughters))):
            raise ValueError("A division requires a mother and two distinct foreground detections at a later observation.")
        endpoints = tuple((time, value - 1) for time, value in (mother, *daughters))
        z = tuple(None if planes.get(ep) is None else _index(planes[ep]) for ep in endpoints)
        measures = dict(proposal.get("measurements", {}))
        output.append(_suggestion("division", endpoints, ("proposed_binary_division",), measures,
                                  source=source, planes=z))
    return output
