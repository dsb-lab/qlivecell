"""Exercise ordered native segmentation operations through cellSegTrack."""

from pathlib import Path
from types import MappingProxyType
import weakref
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack, combine_segmentations, refine_segmentation_to_reference
from qlivecell.celltrack import celltrack as workflow

from test_combined_segmentation_workflow import legacy_kwargs
from test_instance_protrusion_recovery import ASSIGNED, TARGET, qc_control


def plane(image):
    return image[0]


def volume(image):
    return image[:, 0]


def acquisition(tmp_path, ndim, *, empty=False, known_spacing=True):
    target, reference, _, spacing, contraction, recovery = qc_control(ndim)
    target = np.where(target == TARGET, 1, 0).astype(np.uint16)
    # The extra target is unmatched. The foreign reference tests post-recovery purity.
    target[..., 19:22, 33:37] = 2
    reference = np.where(reference == ASSIGNED, 1, np.where(reference > 0, 2, 0)).astype(np.uint16)
    # Dilute its relative overlap so the foreign instance cannot claim the target.
    reference[..., 0:7, 18:41] = 2
    extra = reference.copy()
    extra[..., 19:23, 16:21] = 3
    arrays = [target, reference, extra]
    if ndim == 2:
        arrays = [raster[None] for raster in arrays]
    frame = np.stack(arrays, axis=1)
    movie = np.stack([frame, np.roll(frame, 1, axis=-1), np.roll(frame, 2, axis=-1)])
    if empty:
        movie[1] = 0
    path = tmp_path/"movie.ome.tif"
    tifffile.imwrite(path, movie, ome=True, photometric="minisblack", metadata={"axes": "TZCYX"})
    configs = [dict(name=name, method="custom2D" if ndim == 2 else "custom3D",
                    model=plane if ndim == 2 else volume, input_channels=[channel])
               for channel, name in enumerate(("body", "reference", "extra"))]
    settings = dict(analysis_channel=0, batch_args=dict(batch_size=2, batch_overlap=1),
                    tracking_args=dict(method="greedy", distance_th_units="px", z_th_units="planes"))
    if ndim == 3 and known_spacing:
        settings["calibration"] = {"voxel_size_um": spacing}
    contraction.pop("voxel_spacing_um", None)
    refine = dict(method="refinement", target="body", reference="reference", output="trim",
                  overlap_threshold=.5, **contraction)
    return path, configs, settings, refine, recovery, spacing, movie


def standalone(sources, operations, spacing):
    """Use standalone functions on independent predictions to get each raster and report."""
    outputs = dict(sources)
    reports = {}
    for op in operations:
        args = dict(op)
        output = args.pop("output")
        if args["method"] == "refinement":
            args.pop("method")
            target = outputs[args.pop("target")]
            reference = outputs[args.pop("reference")]
            if target.shape[0] == 1:
                labels, reports[output] = refine_segmentation_to_reference(target[0], reference[0], **args)
                outputs[output] = labels[None]
            else:
                outputs[output], reports[output] = refine_segmentation_to_reference(
                    target, reference, voxel_spacing_um=spacing, **args,
                )
            assert np.all((outputs[output] == 0) | (outputs[output] == target))
        else:
            rasters = [outputs[name] for name in args.pop("inputs")]
            outputs[output], reports[output] = combine_segmentations(rasters, **args)
    return outputs, reports


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("strategy", ["complement-consensus", "consensus-refine", "refine-complement"])
def test_source_and_operation_parity(tmp_path, ndim, strategy):
    image, configs, options, refine, recovery, spacing, movie = acquisition(tmp_path, ndim, empty=True)
    original = image.read_bytes()
    combine = dict(method="complementary", overlap_threshold=.5)
    consensus = dict(method="consensus", min_agreement=2, overlap_threshold=.5)
    if strategy == "complement-consensus":
        operations = [dict(combine, inputs=["body", "extra"], output="mix"),
                      dict(consensus, inputs=["mix", "body", "reference"], mode="symmetric", output="chosen")]
    elif strategy == "consensus-refine":
        operations = [dict(consensus, inputs=["body", "reference"], mode="reference", output="confirmed"),
                      dict(refine, target="confirmed", reference="extra", output="chosen")]
    else:
        operations = [dict(refine, protrusion_recovery_args=recovery),
                      dict(combine, inputs=["trim", "extra", "body"], output="chosen", overlap_threshold=.8)]

    independent = {}
    for config in configs:
        name = config["name"]
        destination = tmp_path/"standalone"/name
        tracker = cellSegTrack(image, str(destination), **options, **legacy_kwargs(config))
        tracker.segment()
        independent[name] = [np.load(destination/f"{t}.npy") for t in range(3)]
        ch = config["input_channels"][0]
        for t in range(3):
            np.testing.assert_array_equal(independent[name][t] > 0, movie[t, :, ch] > 0)

    expected = [standalone({name: series[t] for name, series in independent.items()}, operations, spacing)
                for t in range(3)]
    actual_stages = []

    def compare(result, report, inputs, originals):
        t, step = divmod(len(actual_stages), len(operations))
        stage = operations[step]["output"]
        expected_labels, expected_reports = expected[t]
        actual = result if result.ndim == 3 else result[None]
        np.testing.assert_array_equal(actual, expected_labels[stage], strict=True)
        np.testing.assert_equal(report, expected_reports[stage])
        for array, before in zip(inputs, originals):
            np.testing.assert_array_equal(array, before, strict=True)
        actual_stages.append((t, stage))

    def check_combination(inputs, **args):
        originals = [array.copy() for array in inputs]
        result, report = combine_segmentations(inputs, **args)
        compare(result, report, inputs, originals)
        return result, report

    def check_refinement(target, reference, **args):
        originals = [target.copy(), reference.copy()]
        assert target.ndim == ndim
        if ndim == 3:
            assert tuple(args["voxel_spacing_um"]) == spacing
        else:
            assert "voxel_spacing_um" not in args
        result, report = refine_segmentation_to_reference(target, reference, **args)
        compare(result, report, [target, reference], originals)
        return result, report

    saved = tmp_path/"saved"
    ct = cellSegTrack(image, str(saved), **options, segmentation_args=configs, combined_segmentation_args=operations)
    metadata = ct.metadata
    active = ct.hyperstack
    with (patch.object(workflow, "combine_segmentations", new=check_combination),
          patch.object(workflow, "refine_segmentation_to_reference", new=check_refinement)):
        ct.segment()
    assert actual_stages == [(t, op["output"]) for t in range(3) for op in operations]
    assert ct.hyperstack is active and ct.metadata is not metadata and not hasattr(ct, "jitcells")
    assert sorted(p.name for p in saved.iterdir()) == ["0.npy", "1.npy", "2.npy", "backup", "metadata.json"]
    for t, (arrays, _) in enumerate(expected):
        expected_file = tmp_path/"expected.npy"
        np.save(expected_file, arrays["chosen"].astype(np.uint16), allow_pickle=False)
        assert expected_file.read_bytes() == (saved/f"{t}.npy").read_bytes()
    assert expected[0][0]["chosen"].any() and not np.load(saved/"1.npy").any()
    assert image.read_bytes() == original


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("contraction_policy", ["keep", "reject"])
@pytest.mark.parametrize("recovery_policy", ["keep", "reject"])
def test_recovery_qc_and_unmatched_targets(tmp_path, ndim, contraction_policy, recovery_policy):
    image, configs, options, refine, recovery, spacing, movie = acquisition(tmp_path, ndim)
    refine.update(on_failure=contraction_policy, min_overlap_purity=.85,
                  protrusion_recovery_args=MappingProxyType(dict(recovery, on_failure=recovery_policy)))
    destination = tmp_path/"results"
    ct = cellSegTrack(image, str(destination), **options, segmentation_args=configs[:2],
                      combined_segmentation_args=refine)
    ct.segment()
    target, reference = movie[0, :, 0], movie[0, :, 1]
    # The input raster and original instance IDs in this fixture are consecutive.
    arrays, reports = standalone({"body": target, "reference": reference}, [refine], spacing)
    report = reports["trim"]["instances"]
    assert report[1]["contraction_applied"]
    assert report[1]["protrusion_recovery"]["status"] == ("accepted" if recovery_policy == "keep" else "rejected")
    assert report[2]["decision"] == ("kept_on_failure" if contraction_policy == "keep" else "rejected_target")
    np.testing.assert_array_equal(np.load(destination/"0.npy"), arrays["trim"], strict=True)
    assert np.all((arrays["trim"] == 0) | (arrays["trim"] == target))


@pytest.mark.parametrize("ndim", [2, 3])
def test_recovery_cannot_restore_an_earlier_rejection(tmp_path, ndim):
    image, configs, options, refine, recovery, spacing, movie = acquisition(tmp_path, ndim)
    operations = [dict(refine, max_erosion_px=0, boundary_tolerance_px=12, on_failure="reject") if ndim == 2
                  else dict(refine, max_erosion_um=0, boundary_tolerance_um=12, on_failure="reject"),
                  dict(refine, target="trim", output="final", protrusion_recovery_args=recovery)]
    destination = tmp_path/"results"
    ct = cellSegTrack(image, str(destination), **options, segmentation_args=configs[:2],
                      combined_segmentation_args=operations)
    ct.segment()
    original = movie[0, :, 0]
    expected, _ = standalone({"body": original, "reference": movie[0, :, 1]}, operations, spacing)
    assert (original == 2).any() and set(np.unique(expected["trim"])) == {0, 1}
    np.testing.assert_array_equal(np.load(destination/"0.npy"), expected["final"], strict=True)
    assert np.all((expected["final"] == 0) | (expected["final"] == expected["trim"]))


@pytest.mark.parametrize("ndim, change, error, message", [
    (2, {"pairs": {1: 1}}, ValueError, "automatic matching"),
    (2, {"voxel_spacing_um": (1, 1, 1)}, ValueError, "experiment calibration"),
    (2, {"overlap_threshold": None}, ValueError, "overlap_threshold"),
    (2, {"overlap_threshold": -1}, ValueError, "overlap_threshold"),
    (2, {"max_erosion_px": None}, TypeError, "max_erosion_px"),
    (2, {"max_erosion_um": 1}, ValueError, "Physical"),
    (2, {"border_margin_px": 1.2}, TypeError, "border_margin_px"),
    (2, {"on_failure": "ignore"}, ValueError, "on_failure"),
    (2, {"fluorescence": True}, TypeError, "fluorescence"),
    (2, {"protrusion_recovery_args": {"max_radius_um": 3}}, ValueError, "max_radius_um"),
    (3, {"max_erosion_um": None}, TypeError, "max_erosion_um"),
    (3, {"boundary_tolerance_px": 1}, ValueError, "Pixel"),
    (3, {"border_margin_um": (1, 1)}, ValueError, "border_margin_um"),
    (3, {"protrusion_recovery_args": {"max_radius_px": 3}}, ValueError, "max_radius_px"),
    (3, {"min_overlap_purity": 1.1}, ValueError, "min_overlap_purity"),
])
def test_refinement_preflight_before_inference(tmp_path, ndim, change, error, message):
    image, configs, options, refine, _, _, _ = acquisition(tmp_path, ndim)

    def should_not_run(prepared):
        pytest.fail("Backend was called before configuration validation finished.")

    for config in configs:
        config["model"] = should_not_run
    output = tmp_path/"results"
    with pytest.raises(error, match=message):
        cellSegTrack(image, str(output), **options, segmentation_args=configs[:2],
                     combined_segmentation_args=dict(refine, **change))
    assert not output.exists()


def test_requires_calibrated_native_spacing(tmp_path):
    image, configs, options, refine, _, _, _ = acquisition(tmp_path, 3, known_spacing=False)
    with pytest.raises(ValueError, match="requires known native ZYX"):
        cellSegTrack(image, str(tmp_path/"results"), **options, segmentation_args=configs[:2],
                     combined_segmentation_args=refine)


@pytest.mark.parametrize("invalid, message", [("unused-source", "Every named"),
                                              ("unused-output", "Unused intermediate"),
                                              ("forward", "earlier operations"),
                                              ("duplicate", "distinct input"),
                                              ("overwriting", "new nonempty")])
def test_invalid_sequence_graph_rejected_before_opening_acquisition(tmp_path, invalid, message):
    sources = [dict(name=name, method="custom2D", model=plane) for name in ("a", "b", "c")]
    one = dict(method="complementary", inputs=["a", "b"], output="ab", overlap_threshold=.5)
    two = dict(method="consensus", inputs=["ab", "c"], output="chosen", overlap_threshold=.5, min_agreement=2)
    if invalid == "unused-source":
        two["inputs"] = ["ab", "a"]
    if invalid == "unused-output":
        two["inputs"] = ["a", "b", "c"]
    if invalid == "forward":
        one["inputs"] = ["a", "chosen"]
    if invalid == "duplicate":
        two["inputs"] = ["ab", "c", "ab"]
    if invalid == "overwriting":
        two["output"] = "ab"
    with pytest.raises(ValueError, match=message):
        cellSegTrack(tmp_path/"unavailable.tif", str(tmp_path/"results"), segmentation_args=sources,
                     combined_segmentation_args=[one, two])


@pytest.mark.parametrize("failure", ["operation", "capacity", "publication"])
def test_late_failure_preserves_active_state_and_cleans_stage(tmp_path, failure):
    image, configs, options, refine, _, _, _ = acquisition(tmp_path, 2)
    output = tmp_path/"results"
    operations = [refine, dict(method="complementary", inputs=["trim", "extra"], output="final",
                               overlap_threshold=.5)]
    ct = cellSegTrack(image, str(output), **options, segmentation_args=configs, combined_segmentation_args=operations)
    original_bytes = image.read_bytes()
    metadata = ct.metadata
    active = ct.hyperstack
    calls = []
    replace = workflow.os.replace

    def combine(rasters, **kwargs):
        calls.append(True)
        result, report = combine_segmentations(rasters, **kwargs)
        if len(calls) == 2:
            draft = Path(ct.path_to_save)
            assert draft != output
            assert len(list(draft.glob(".combined-*/*.npy"))) == 1
            assert not list(output.glob("*.npy"))
            if failure == "operation":
                raise RuntimeError("late operation failure")
            if failure == "capacity":
                result.flat[0] = 65536
        return result, report

    def publish(source, destination):
        if failure == "publication" and Path(destination).name == "metadata.json":
            raise OSError("publication interrupted")
        replace(source, destination)

    error = {"operation": RuntimeError, "capacity": OverflowError, "publication": OSError}[failure]
    with (patch.object(workflow, "combine_segmentations", new=combine),
          patch.object(workflow.os, "replace", new=publish), pytest.raises(error)):
        ct.segment()
    assert len(calls) == (3 if failure == "publication" else 2)
    assert list(output.iterdir()) == [output/"backup"]
    assert Path(ct.path_to_save) == output and not list(tmp_path.glob(".qlivecell-result-*"))
    assert ct.metadata is metadata and ct.hyperstack is active and image.read_bytes() == original_bytes


def test_last_consumer_releases_rasters_before_later_operations_and_reads(tmp_path):
    image, configs, options, refine, _, _, _ = acquisition(tmp_path, 2)
    mix = dict(method="complementary", inputs=["body", "extra"], output="mixed", overlap_threshold=.5)
    vote = dict(method="consensus", inputs=["mixed", "trim", "body"], output="chosen",
                min_agreement=2, mode="reference", overlap_threshold=.5)
    after = dict(method="refinement", target="chosen", reference="trim", output="final",
                 max_erosion_px=2, boundary_tolerance_px=1, overlap_threshold=.5)
    output = tmp_path/"results"
    ct = cellSegTrack(image, str(output), **options, segmentation_args=configs,
                      combined_segmentation_args=[refine, mix, vote, after])
    lifetime, steps = {}, []
    read = workflow.read_split_times
    rasterize = workflow._native_source_raster

    # Warm the standalone functions used by the measured loop, including uint32 refinement.
    a = np.zeros((5, 6), dtype=np.uint16)
    a[1:4, 1:4] = 1
    warm, _ = combine_segmentations([a[None], a[None]], overlap_threshold=.5)
    refine_segmentation_to_reference(warm[0], a, max_erosion_px=2, boundary_tolerance_px=1, overlap_threshold=.5)
    refine_segmentation_to_reference(a, a, max_erosion_px=2, boundary_tolerance_px=1, overlap_threshold=.5)

    def expect(*names):
        live = {name for name, array in lifetime.items() if array() is not None}
        assert live == set(names)

    def observe(*args, **kwargs):
        expect()
        lifetime.clear()
        return read(*args, **kwargs)

    def native(*args):
        raster = rasterize(*args)
        name = configs[len(lifetime)]["name"]
        lifetime[name] = weakref.ref(raster)
        return raster

    def refine_rasters(target, reference, **args):
        first = len(steps) % 4 == 0
        expect(*(("body", "reference", "extra") if first else ("trim", "chosen")))
        labels, report = refine_segmentation_to_reference(target, reference, **args)
        name = "trim" if first else "final"
        lifetime[name] = weakref.ref(labels)
        steps.append(name)
        return labels, report

    def combine_rasters(inputs, **args):
        first = args["method"] == "complementary"
        expect(*(("body", "extra", "trim") if first else ("body", "mixed", "trim")))
        labels, report = combine_segmentations(inputs, **args)
        name = "mixed" if first else "chosen"
        lifetime[name] = weakref.ref(labels)
        steps.append(name)
        return labels, report

    with (patch.object(workflow, "read_split_times", new=observe),
          patch.object(workflow, "_native_source_raster", new=native),
          patch.object(workflow, "refine_segmentation_to_reference", new=refine_rasters),
          patch.object(workflow, "combine_segmentations", new=combine_rasters)):
        ct.segment()
    expect()
    assert steps == ["trim", "mixed", "chosen", "final"] * 3


@pytest.mark.parametrize("tracking", ["greedy", "hungarian"])
def test_tracking_reopening_and_navigation_after_sequential_run(tmp_path, tracking):
    image, configs, options, refine, _, _, _ = acquisition(tmp_path, 3, empty=True)
    if tracking == "hungarian":
        options["tracking_args"] = dict(method="hungarian", distance_units="px", z_th_units="planes")
    output = tmp_path/"results"
    operations = [refine, dict(method="complementary", inputs=["trim", "extra"], output="chosen",
                               overlap_threshold=.5)]
    ct = cellSegTrack(image, str(output), **options, segmentation_args=configs, combined_segmentation_args=operations)
    ct.run()
    pre = np.load(output/"0.npy")
    empty = np.load(output/"1.npy")
    post = np.load(output/"2.npy")
    assert pre.any() and post.any() and not empty.any()
    assert set(np.unique(pre)) & set(np.unique(post)) == {0}
    reopened = cellSegTrack(image, str(output), batch_args=options["batch_args"])
    reopened.load()
    reopened.set_batch(1)
    assert reopened._seg_args["model"] is None and len(reopened.jitcells) > 0
    np.testing.assert_array_equal(np.load(output/"2.npy"), post)


def test_empty_consensus_can_feed_a_later_complement(tmp_path):
    image, configs, options, _, _, _, _ = acquisition(tmp_path, 2)

    def isolated_extra(prepared):
        return (prepared[0] == 3).astype(np.uint16)

    configs[2]["model"] = isolated_extra
    empty = dict(method="consensus", inputs=["body", "reference", "extra"], output="empty_vote",
                 min_agreement=3, overlap_threshold=1.)
    later = dict(method="complementary", inputs=["empty_vote", "extra"], output="result", overlap_threshold=.5)
    destination = tmp_path/"results"
    tracker = cellSegTrack(image, str(destination), **options, segmentation_args=configs,
                           combined_segmentation_args=[empty, later])
    tracker.segment()
    independent = {}
    for config in configs:
        name = config["name"]
        path = tmp_path/name
        cellSegTrack(image, str(path), **options, **legacy_kwargs(config)).segment()
        independent[name] = np.load(path/"0.npy")
        assert independent[name].any()
    stages, _ = standalone(independent, [empty, later], (1., 1.))
    assert not stages["empty_vote"].any()
    np.testing.assert_array_equal(np.load(destination/"0.npy"), stages["result"].astype(np.uint16), strict=True)
    np.testing.assert_array_equal(stages["result"] > 0, independent["extra"] > 0)


def test_final_input_order_changes_owned_geometry(tmp_path):
    image, configs, options, refine, _, _, _ = acquisition(tmp_path, 2)
    # The earlier output keeps its target's IDs. Choosing reference first in the
    # next operation instead gives its own shape priority on overlapping objects.
    operations = [refine, dict(method="complementary", inputs=["trim", "reference"],
                               output="chosen", overlap_threshold=.5)]
    masks = []
    for i, priority in enumerate((["trim", "reference"], ["reference", "trim"])):
        operations[1]["inputs"] = priority
        output = tmp_path/f"order-{i}"
        cellSegTrack(image, str(output), **options, segmentation_args=configs[:2],
                     combined_segmentation_args=operations).segment()
        masks.append(np.load(output/"0.npy"))
    assert np.count_nonzero(masks[0]) != np.count_nonzero(masks[1])
