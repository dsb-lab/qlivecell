"""Hungarian cost vectors are checked before geometry or assignment is used."""

from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tracking import hungarian, tracking


@pytest.mark.parametrize("kwargs,message", [
    ({"cost_ratios": []}, "same length"),
    ({"cost_ratios": [1.]}, "same length"),
    ({"cost_ratios": [.6, .2, .2, 1.]}, "same length"),
    ({"cost_attributes": ["shape"]}, "same length"),
    ({"cost_attributes": ["distance", "size", "shape"]}, "Unknown Hungarian cost attribute 'size'"),
    ({"cost_attributes": ["distance", None, "shape"]}, "Unknown Hungarian cost attribute None"),
    ({"cost_attributes": np.array([["distance", "volume", "shape"]])}, "cost_attributes must be one-dimensional"),
    ({"cost_ratios": np.array([[.6, .2, .2]])}, "cost_ratios must be one-dimensional"),
    ({"cost_ratios": np.array(.6)}, "cost_ratios must be one-dimensional"),
])
def test_rejects_malformed_pairs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        tracking.fill_tracking_args(dict(method="hungarian", **kwargs))


@pytest.mark.parametrize("key,values", [
    ("cost_attributes", "distance"),
    ("cost_attributes", {"distance", "shape"}),
    ("cost_ratios", {"shape": .5}),
    ("cost_ratios", np.float64(1.0)),
    ("cost_ratios", None),
])
def test_rejects_unordered_or_scalar_cost_settings(key, values):
    with pytest.raises(TypeError, match=key + " must be an ordered vector"):
        tracking.fill_tracking_args({"method": "hungarian", key: values})


@pytest.mark.parametrize("weight", [np.nan, np.inf, -np.inf, np.float32(np.nan), "0.2",
                                   True, np.bool_(False), None, 1 + 2j, np.timedelta64(2, "s")])
def test_rejects_nonreal_or_nonfinite_weights(weight):
    with pytest.raises(ValueError, match="cost_ratios for 'volume' must contain finite real"):
        tracking.fill_tracking_args({"method": "hungarian", "cost_ratios": [.6, weight, .2]})


@pytest.mark.parametrize("attributes,ratios", [
    (["distance", "volume", "shape"], [.6, .2, .2]),
    (("shape",), (.75,)),
    (np.array(["volume", "shape"]), np.array([2., 0.])),
    (["distance", "shape"], [-1., 3.]),
    ([], []),
    (["shape", "distance", "distance"], [.5, 1., 0.]),
])
def test_resolved_cost_vectors_preserve_order_and_weight_values(attributes, ratios):
    args = tracking.fill_tracking_args({"method": "hungarian",
                                        "cost_attributes": attributes, "cost_ratios": ratios})
    assert args["cost_attributes"] == list(attributes)
    assert args["cost_ratios"] == list(ratios)
    observed = tracking._hungarian_cost_weights(args)
    assert observed == dict(zip(attributes, ratios))
    if not isinstance(ratios, np.ndarray):
        assert all(observed[key] is value for key, value in dict(zip(attributes, ratios)).items())


@pytest.mark.parametrize("value", [np.float32(.75), Fraction(3, 4)])
def test_resolver_rejects_nonserializable_legacy_weights(value):
    with pytest.raises(ValueError, match="cost_ratios must be representable as JSON"):
        tracking.fill_tracking_args(dict(method="hungarian", cost_attributes=["shape"], cost_ratios=[value]))


def test_late_vector_edits_are_revalidated_before_calibration_or_matching():
    args = tracking.fill_tracking_args({"method": "hungarian", "cost_attributes": ["distance"],
                                        "cost_ratios": [1.]})
    args["cost_ratios"].clear()
    with pytest.raises(ValueError, match="same length"):
        tracking.tracking_distances((1., 1., 1.), args, 4)
    with patch.object(hungarian.Munkres, "compute", side_effect=AssertionError("solver entered")):
        with pytest.raises(ValueError, match="same length"):
            tracking.hungarian_tracking([[5], [8]], None, None, None, (1., 1.), 0., args)


def test_public_configuration_fails_before_reading_or_creating_results(tmp_path):
    source = tmp_path / "source.tif"
    tifffile.imwrite(source, np.zeros((7, 9), dtype=np.uint16))
    destination = tmp_path / "results"
    with patch("qlivecell.celltrack.celltrack.read_split_times", side_effect=AssertionError("data read")):
        with pytest.raises(ValueError, match="cost_attributes and cost_ratios must have the same length"):
            cellSegTrack(source, str(destination), tracking_args={"method": "hungarian", "cost_ratios": []})
    assert not destination.exists()
