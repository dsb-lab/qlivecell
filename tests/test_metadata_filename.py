import json
import os
import stat
from unittest.mock import patch

import numpy as np
import pytest

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools import save_tools
from test_saved_center_method import BATCH, assert_reference_centers, center_movie, saved_experiment


@pytest.mark.parametrize("filename", [None, "info.json", "metadata.json", "both"])
def test_resolve_metadata_states(saved_experiment, filename):
    _, results, _, _, expected = saved_experiment
    canonical = results / "metadata.json"
    legacy = results / "info.json"
    if filename is None:
        canonical.unlink()
        assert save_tools.load_metadata(results, missing_ok=True) is None
        with pytest.raises(FileNotFoundError):
            save_tools.load_metadata(results)
    elif filename == "both":
        legacy.write_bytes(canonical.read_bytes())
        with pytest.raises(ValueError, match=r"both metadata.json and info.json"):
            save_tools.load_metadata(results, missing_ok=True)
    else:
        if filename == "info.json":
            canonical.rename(legacy)
        saved = save_tools.load_metadata(results)
        assert saved.args == expected["args"]


@pytest.mark.parametrize("override", [None, "weighted_centroid"])
def test_reopening_migrates_metadata_and_preserves_results(saved_experiment, override):
    source, results, images, labels, expected = saved_experiment
    (results / "metadata.json").rename(results / "info.json")
    args = {"compute_center_method": override} if override else None
    tracker = cellSegTrack(source, str(results), segmentation_args=args, batch_args=BATCH)
    assert (results / "info.json").is_file()
    tracker.load()
    convention = override or "centroid"
    expected["args"]["seg_args"]["compute_center_method"] = convention
    assert not (results / "info.json").exists()
    assert json.loads((results / "metadata.json").read_text()) == expected
    for t, raster in enumerate(labels):
        np.testing.assert_array_equal(np.load(results / f"{t}.npy"), raster)
    assert_reference_centers(tracker.jitcells, images[tracker.batch_times_list_global, :, 0], convention)
    tracker.load()
    assert json.loads((results / "metadata.json").read_text()) == expected


@pytest.mark.parametrize("failure", ["serialize", "replace", "rename"])
def test_metadata_write_failures_and_retry(saved_experiment, failure):
    _, results, _, _, _ = saved_experiment
    canonical = results / "metadata.json"
    legacy = results / "info.json"
    canonical.rename(legacy)
    previous = legacy.read_bytes()
    metadata = save_tools.load_metadata(results)
    metadata.nactions = 12
    replace = save_tools.os.replace

    def fail(source, destination):
        if (failure == "replace" and destination == str(legacy)
                or failure == "rename" and destination == str(canonical)):
            raise OSError("injected replacement failure")
        return replace(source, destination)

    if failure == "serialize":
        def partial_dump(value, stream, **kwargs):
            stream.write("{")
            raise TypeError("injected serialization failure")

        with patch.object(save_tools.json, "dump", side_effect=partial_dump):
            with pytest.raises(TypeError, match="serialization failure"):
                save_tools.save_metadata(metadata, results)
    else:
        message = "migration.*incomplete" if failure == "rename" else "replacement failure"
        with patch.object(save_tools.os, "replace", side_effect=fail):
            with pytest.raises(OSError, match=message):
                save_tools.save_metadata(metadata, results)
    assert not canonical.exists()
    assert not list(results.glob(".metadata-*"))
    if failure == "rename":
        assert save_tools.load_metadata(results).nactions == 12
    else:
        assert legacy.read_bytes() == previous
    save_tools.save_metadata(metadata, results)
    assert not legacy.exists()
    assert save_tools.load_metadata(results).nactions == 12
    save_tools.save_metadata(metadata, results)
    assert not legacy.exists()


@pytest.mark.parametrize("source_legacy", [False, True])
@pytest.mark.parametrize("backup_name", [None, "info.json", "metadata.json"])
def test_backup_keeps_one_exact_metadata_copy(saved_experiment, source_legacy, backup_name):
    source, results, _, labels, _ = saved_experiment
    canonical = results / "metadata.json"
    tracker = cellSegTrack(source, str(results), batch_args=BATCH)
    tracker.load()
    active = canonical
    if source_legacy:
        active = results / "info.json"
        canonical.rename(active)
    original = active.read_bytes() + b"\n  \n"
    active.write_bytes(original)
    backup = results / "backup"
    if backup_name is not None:
        (backup / backup_name).write_bytes(b"old")
    tracker.update_labels()
    assert (backup / "metadata.json").read_bytes() == original
    assert not (backup / "info.json").exists()
    assert canonical.exists() and not (results / "info.json").exists()
    for t, raster in enumerate(labels):
        np.testing.assert_array_equal(np.load(backup / f"{t}.npy"), raster)


@pytest.mark.parametrize("where", ["source", "backup"])
def test_conflicts_are_rejected_before_save_or_backup(saved_experiment, where):
    source, results, _, _, _ = saved_experiment
    tracker = cellSegTrack(source, str(results), batch_args=BATCH)
    tracker.load()
    folder = results if where == "source" else results / "backup"
    for filename in ("info.json", "metadata.json"):
        (folder / filename).write_bytes(b"conflict")
    before = {p: p.read_bytes() for p in results.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match=r"both metadata.json and info.json"):
        tracker.update_labels()
    if where == "source":
        with pytest.raises(ValueError, match=r"both metadata.json and info.json"):
            tracker.load()
        with pytest.raises(ValueError, match=r"both metadata.json and info.json"):
            save_tools.save_metadata(tracker.metadata, results)
        with pytest.raises(ValueError, match=r"both metadata.json and info.json"):
            save_tools.save_cells_to_json([], tracker.metadata, str(results))
        with pytest.raises(ValueError, match=r"both metadata.json and info.json"):
            save_tools.save_cells_to_labels_stack([], tracker.metadata, [], str(results), write_metadata=True)
    assert {p: p.read_bytes() for p in results.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("filename", ["info.json", "metadata.json"])
def test_import_rejects_either_existing_metadata_filename(center_movie, filename):
    source, results, _, labels = center_movie
    tracker = cellSegTrack(source, str(results), analysis_channel=0)
    path = results / filename
    path.write_bytes(b"existing metadata")
    with pytest.raises(FileExistsError, match="fresh results directory"):
        tracker.import_segmentation(labels, axes="TZYX")
    assert path.read_bytes() == b"existing metadata"
    assert sorted(p.name for p in results.iterdir()) == sorted(["backup", filename])


def test_canonical_replacement_failure_preserves_previous_metadata(saved_experiment):
    _, results, _, _, _ = saved_experiment
    canonical = results / "metadata.json"
    previous = canonical.read_bytes()
    metadata = save_tools.load_metadata(results)
    metadata.nactions = 12
    with patch.object(save_tools.os, "replace", side_effect=OSError("cannot replace")):
        with pytest.raises(OSError, match="cannot replace"):
            save_tools.save_metadata(metadata, results)
    assert canonical.read_bytes() == previous
    assert not list(results.glob(".metadata-*"))


def test_import_rejects_late_legacy_metadata(center_movie):
    source, results, _, labels = center_movie
    tracker = cellSegTrack(source, str(results), analysis_channel=0)
    legacy = results / "info.json"

    def frames():
        yield from labels
        legacy.write_bytes(b"other writer")

    with pytest.raises(FileExistsError, match="fresh results directory"):
        tracker.import_segmentation(frames(), axes="ZYX")
    assert legacy.read_bytes() == b"other writer"
    assert sorted(p.name for p in results.iterdir()) == ["backup", "info.json"]


@pytest.mark.parametrize("filename", ["info.json", "metadata.json"])
def test_replace_metadata_preserves_existing_mode(saved_experiment, filename):
    _, results, _, _, _ = saved_experiment
    canonical = results / "metadata.json"
    active = results / filename
    if active != canonical:
        canonical.rename(active)
    active.chmod(0o664)
    metadata = save_tools.load_metadata(results)
    previous = os.umask(0o077)
    try:
        save_tools.save_metadata(metadata, results)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(canonical.stat().st_mode) == 0o664
    assert not (results / "info.json").exists()


@pytest.mark.parametrize("mask,expected", [(0o002, 0o664), (0o027, 0o640)])
def test_new_metadata_respects_umask(saved_experiment, mask, expected):
    _, results, _, _, _ = saved_experiment
    metadata = save_tools.load_metadata(results)
    canonical = results / "metadata.json"
    canonical.unlink()
    previous = os.umask(mask)
    try:
        save_tools.save_metadata(metadata, results)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(canonical.stat().st_mode) == expected
    assert not (results / "info.json").exists()


@pytest.mark.parametrize("existing", [None, "info.json", "metadata.json"])
def test_backup_metadata_preserves_mode_and_bytes(saved_experiment, existing):
    _, results, _, _, _ = saved_experiment
    source = results / "metadata.json"
    data = source.read_bytes() + b"\n  \n"
    source.write_bytes(data)
    source.chmod(0o664)
    backup = results / "backup"
    if existing is not None:
        active = backup / existing
        active.write_bytes(b"old")
        active.chmod(0o640)
    previous = os.umask(0o077)
    try:
        save_tools.backup_results(results, backup)
    finally:
        os.umask(previous)
    copied = backup / "metadata.json"
    assert stat.S_IMODE(copied.stat().st_mode) == (0o664 if existing is None else 0o640)
    assert copied.read_bytes() == data
    assert not (backup / "info.json").exists()
