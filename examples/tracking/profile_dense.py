"""One-process profile for a single method on the dense teaching pair."""
import json
import resource
import sys

from _tracking_examples import dense_pair, track_saved_masks


if __name__ == "__main__":
    method = sys.argv[1]
    settings = dict(method=method, center_scope="volume", center_method="geometric",
                    lateral_distance_units="px", axial_distance_units="planes")
    if method == "hungarian":
        settings.update(cost_weights={"distance": 1.}, axial_penalty_threshold=0.)
    else:
        settings.update(max_lateral_displacement=8., max_axial_displacement=0.)
    if method == "lap":
        settings.update(unmatched_cost=.5, distance_metric="lateral", distance_cost="linear")
    images, labels = dense_pair()
    track_saved_masks(images, labels, settings)
    _, seconds = track_saved_masks(images, labels, settings)
    print(json.dumps(dict(method=method, cells_per_observation=24, warm_track_seconds=seconds,
                          peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)))
