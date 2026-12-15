from datetime import datetime
import json
from math import isclose, isfinite
from numbers import Real
from os.path import basename, join, lexists

import numpy as np

from .tiff_calibration import _physical_value
from .tools import printfancy


_DATASET_MANIFEST = "qlivecell_dataset.json"


def _normalize_elapsed_times(elapsed):
    start = elapsed[0]
    if start != 0:
        elapsed = [time - start for time in elapsed]
    previous = -1.
    for time in elapsed:
        if not isfinite(time) or time <= previous:
            raise ValueError("elapsed_times_s must be finite and strictly increasing after normalization.")
        previous = time
    return elapsed


def _manual_value(value, field, allow_zero=False):
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{field} must be a real number.")
    return _physical_value(value, 1., field, allow_zero=allow_zero)


def normalize_manual_calibration(calibration, total_times, *, saved=False):
    if calibration is None:
        calibration = {}
    if not isinstance(calibration, dict):
        raise ValueError("calibration must be a dictionary or None.")
    for key in calibration:
        if key not in ("voxel_size_um", "time_interval_s", "elapsed_times_s", "override_metadata"):
            raise ValueError(f"Unknown calibration parameter {key!r}.")

    voxel_size = calibration.get("voxel_size_um")
    if voxel_size is None:
        voxel_size = [None, None, None]
    if (not isinstance(voxel_size, (list, tuple, np.ndarray))
            or (isinstance(voxel_size, np.ndarray) and voxel_size.ndim != 1)
            or len(voxel_size) != 3):
        raise ValueError("voxel_size_um must contain three values in ZYX order.")
    voxel_size = [None if value is None else _manual_value(value, f"voxel_size_um ({axis})")
                  for axis, value in zip("ZYX", voxel_size)]

    interval = calibration.get("time_interval_s")
    elapsed = calibration.get("elapsed_times_s")
    if interval is not None and elapsed is not None:
        raise ValueError("Supply either time_interval_s or elapsed_times_s.")
    if interval is not None:
        interval = _manual_value(interval, "time_interval_s")
    if elapsed is not None:
        if (not isinstance(elapsed, (list, tuple, np.ndarray))
                or (isinstance(elapsed, np.ndarray) and elapsed.ndim != 1)
                or len(elapsed) != total_times):
            raise ValueError(f"elapsed_times_s must contain one value per observation ({total_times}).")
        if saved:
            for value in elapsed:
                _manual_value(value, "elapsed_times_s", allow_zero=True)
            if elapsed[0] != 0:
                raise ValueError("Saved elapsed_times_s must start at zero.")
        else:
            elapsed = [_manual_value(value, "elapsed_times_s", allow_zero=True) for value in elapsed]
        elapsed = _normalize_elapsed_times(elapsed)

    override = calibration.get("override_metadata")
    if override is not None and not isinstance(override, bool):
        raise ValueError("override_metadata must be True, False or None.")
    settings = {}
    if any(value is not None for value in voxel_size):
        settings["voxel_size_um"] = voxel_size
    if interval is not None:
        settings["time_interval_s"] = interval
    if elapsed is not None:
        settings["elapsed_times_s"] = elapsed
    if override and settings:
        settings["override_metadata"] = True
    return settings


def read_dataset_elapsed_times(folder, filenames):
    path = join(folder, _DATASET_MANIFEST)
    if not lexists(path):
        return None
    try:
        with open(path, encoding="utf-8") as file:
            fields = json.load(file, object_pairs_hook=tuple)
        if (not isinstance(fields, tuple) or len(fields) != 2
                or {key for key, _ in fields} != {"image_files", "elapsed_times_s"}):
            raise ValueError("Expected one image_files and one elapsed_times_s field.")
        manifest = dict(fields)
        if manifest["image_files"] != filenames:
            raise ValueError("image_files must match the discovered TIFF filenames in order.")
        elapsed = manifest["elapsed_times_s"]
        if not isinstance(elapsed, list) or len(elapsed) != len(filenames):
            raise ValueError("elapsed_times_s must contain one value per observation.")
        elapsed = [_manual_value(value, "elapsed_times_s", allow_zero=True) for value in elapsed]
        if elapsed[0] != 0:
            raise ValueError("elapsed_times_s must start at zero.")
        return _normalize_elapsed_times(elapsed)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def check_calibration_matches(calibration, saved, *, partial=False):
    for axis, value, expected in zip("ZYX", calibration.get("voxel_size_um", [None]*3),
                                     saved["voxel_size_um"]):
        if partial and value is None:
            continue
        if value is None or expected is None:
            matches = value is expected
        else:
            matches = isclose(value, expected, rel_tol=1e-6)
        if not matches:
            raise ValueError(f'Calibration voxel_size_um ({axis}) differs from saved metadata '
                             f'({value!r} vs {expected!r}). Use a separate results directory.')

    interval = calibration.get("time_interval_s")
    elapsed = calibration.get("elapsed_times_s")
    saved_interval = saved["time_interval_s"]
    saved_elapsed = saved["elapsed_times_s"]
    if interval is None and elapsed is None:
        matches = partial or (saved_interval is None and saved_elapsed is None)
    elif interval is not None and saved_interval is not None:
        matches = isclose(interval, saved_interval, rel_tol=1e-6)
    elif elapsed is not None and saved_elapsed is not None:
        matches = all(isclose(time, expected, rel_tol=0., abs_tol=1e-6)
                      for time, expected in zip(elapsed, saved_elapsed))
    elif interval is not None and saved_elapsed is not None:
        matches = _same_regular_timeline(saved_elapsed, interval)
    elif elapsed is not None and saved_interval is not None:
        matches = _same_regular_timeline(elapsed, saved_interval)
    else:
        matches = False
    if not matches:
        raise ValueError("Calibration timing (time_interval_s or elapsed_times_s) differs "
                         "from saved metadata. Use a separate results directory.")


def _same_regular_timeline(elapsed, interval):
    return len(elapsed) > 1 and all(isclose(time, t * interval, rel_tol=0., abs_tol=1e-6)
                                    for t, time in enumerate(elapsed))


def _resolve_shared(field, unit, names, values, manual, override, notes):
    reference = None
    conflict = None
    missing = 0
    for name, value in zip(names, values):
        if value is None:
            missing += 1
            continue
        if reference is None:
            reference = (name, value)
        if manual is not None:
            if conflict is None and not isclose(value, manual, rel_tol=1e-6):
                conflict = (name, value)
        elif not isclose(value, reference[1], rel_tol=1e-6):
            raise ValueError(
                f"Conflicting {field}. {reference[0]} declares {reference[1]:g} {unit}, "
                f"while {name} declares {value:g} {unit}."
            )

    if conflict is not None:
        name, value = conflict
        if not override:
            raise ValueError(
                f"Manual {field} {manual:g} {unit} conflicts with {name} ({value:g} {unit}). "
                "Set override_metadata=True to use the manual value."
            )
        notes.append(f"Manual {field} {manual:g} {unit} overrides TIFF metadata "
                     f"including {name} ({value:g} {unit}).")
    if manual is not None or reference is None:
        return manual
    name, value = reference
    if missing:
        notes.append(f"{field} is missing in {missing} of {len(names)} TIFFs. "
                     f"Using the shared {value:g} {unit} declared by {name}.")
    return value


def _matches_interval(elapsed, interval):
    return all(isclose(elapsed[t] - elapsed[t - 1], interval, rel_tol=1e-6, abs_tol=1e-6)
               for t in range(1, len(elapsed)))


def _timestamps(names, headers, notes):
    known = []
    first = previous = None
    for t, (name, header) in enumerate(zip(names, headers)):
        date = header["acquisition_datetime"]
        if date is None:
            continue
        date = datetime.fromisoformat(date)
        if previous is not None and date <= previous:
            return [], f"AcquisitionDate is not strictly increasing from {names[known[-1][0]]} to {name}."
        if first is None:
            first = date
        known.append((t, (date - first).total_seconds()))
        previous = date
    if known and len(known) < len(names):
        notes.append(f"AcquisitionDate is missing in {len(names) - len(known)} of {len(names)} TIFFs. "
                     "The available timestamps do not establish a complete timeline.")
    return known, None


def _nominal_conflict(names, headers, elapsed):
    # Compare each nominal declaration with the observed range of intervals once.
    if len(elapsed) < 2:
        return None
    shortest = longest = elapsed[1] - elapsed[0]
    for t in range(2, len(elapsed)):
        interval = elapsed[t] - elapsed[t - 1]
        shortest = min(shortest, interval)
        longest = max(longest, interval)
    for name, header in zip(names, headers):
        interval = header["time_interval_s"]
        if interval is not None and (
            not isclose(shortest, interval, rel_tol=1e-6, abs_tol=1e-6)
            or not isclose(longest, interval, rel_tol=1e-6, abs_tol=1e-6)
        ):
            return f"the {interval:g} s interval in {name}"
    return None


def _resolve_timing(names, headers, manual_interval, manual_elapsed, override, notes, manifest_elapsed):
    explicit = headers[0]["elapsed_times_s"] if len(names) == 1 else None
    known = []
    if len(names) > 1:
        known, conflict = _timestamps(names, headers, notes)
        if conflict is not None:
            if manifest_elapsed is not None:
                raise ValueError(f"{_DATASET_MANIFEST} conflicts with TIFF timing. {conflict}")
            if override and (manual_interval is not None or manual_elapsed is not None):
                notes.append(f"Manual timing overrides TIFF metadata. {conflict}")
                return manual_interval, manual_elapsed
            raise ValueError(conflict)
        if len(known) == len(names) and manifest_elapsed is None:
            explicit = [time for _, time in known]

    if manifest_elapsed is not None:
        if known:
            start = manifest_elapsed[known[0][0]]
            for t, time in known:
                if not isclose(manifest_elapsed[t] - start, time, rel_tol=0., abs_tol=1e-6):
                    raise ValueError(f"{_DATASET_MANIFEST} conflicts with AcquisitionDate in {names[t]}.")
        explicit = manifest_elapsed

    if ((explicit is not None and len(explicit) == 1)
            or (manual_elapsed is not None and len(manual_elapsed) == 1)):
        interval = _resolve_shared("time interval", "s", names,
                                   (header["time_interval_s"] for header in headers),
                                   manual_interval, override, notes)
        if interval is not None:
            return interval, None
        return None, [0.]

    if explicit is not None:
        if manifest_elapsed is None:
            explicit = _normalize_elapsed_times(explicit)
            source = names[0] if len(names) == 1 else f"{names[0]} through {names[-1]}"
        else:
            source = _DATASET_MANIFEST
        if manual_elapsed is not None and any(
            not isclose(manual, recorded, rel_tol=0., abs_tol=1e-6)
            for manual, recorded in zip(manual_elapsed, explicit)
        ):
            conflict = f"elapsed_times_s conflicts with recorded acquisition times from {source}"
        elif manual_interval is not None and not _matches_interval(explicit, manual_interval):
            conflict = f"time_interval_s conflicts with recorded acquisition times from {source}"
        else:
            conflict = _nominal_conflict(names, headers, explicit)
            if conflict is not None:
                notes.append(f"Using recorded acquisition times from {source} in place of {conflict}.")
            return None, explicit
        if not override:
            raise ValueError(f"Manual {conflict}. Set override_metadata=True to use manual timing.")
        notes.append(f"Manual timing overrides TIFF metadata. {conflict}.")
        return manual_interval, manual_elapsed

    interval_notes = []
    if manual_elapsed is not None:
        conflict = _nominal_conflict(names, headers, manual_elapsed)
        if conflict is not None:
            if not override:
                raise ValueError(f"Manual elapsed_times_s conflicts with {conflict}. "
                                 "Set override_metadata=True to use manual timing.")
            notes.append(f"Manual elapsed_times_s overrides {conflict}.")
        interval = None
    else:
        interval = _resolve_shared("time interval", "s", names,
                                   (header["time_interval_s"] for header in headers),
                                   manual_interval, override, interval_notes)

    for (t1, time1), (t2, time2) in zip(known, known[1:]):
        if manual_elapsed is not None:
            expected = manual_elapsed[t2] - manual_elapsed[t1]
        elif interval is not None:
            expected = (t2 - t1) * interval
        else:
            break
        if isclose(time2 - time1, expected, rel_tol=1e-6, abs_tol=1e-6):
            continue
        message = (f"AcquisitionDate implies {time2 - time1:g} s from {names[t1]} to {names[t2]}, "
                   f"compared with {expected:g} s from the proposed timing.")
        if manual_interval is not None or manual_elapsed is not None:
            if not override:
                raise ValueError(f"Manual timing conflicts with TIFF metadata. {message} "
                                 "Set override_metadata=True to use manual timing.")
            notes.append(f"Manual timing overrides TIFF metadata. {message}")
        else:
            notes.append(f"{message} Leaving acquisition timing unknown.")
            interval = None
        break
    if interval is not None:
        notes.extend(interval_notes)
    return interval, manual_elapsed


def resolve_experiment_calibration(paths, headers, manual_calibration, *, manifest_elapsed=None):
    manual_voxel = manual_calibration.get("voxel_size_um", [None, None, None])
    interval = manual_calibration.get("time_interval_s")
    elapsed = manual_calibration.get("elapsed_times_s")
    override = manual_calibration.get("override_metadata", False)
    names = [basename(path) for path in paths]
    notes = []
    voxel_size = []
    for i, axis in enumerate("ZYX"):
        voxel_size.append(_resolve_shared(
            f"{axis} spacing", "µm", names, (header["voxel_size"][i] for header in headers),
            manual_voxel[i], override, notes,
        ))
    if (voxel_size[1] is None) != (voxel_size[2] is None):
        missing, known = (1, 2) if voxel_size[1] is None else (2, 1)
        voxel_size[missing] = voxel_size[known]
        notes.append(f"{'ZYX'[missing]} spacing is missing. Assuming it equals {'ZYX'[known]}. "
                     f"Resulting voxel_size_um (ZYX) = {voxel_size}.")
    interval, elapsed = _resolve_timing(names, headers, interval, elapsed, override, notes, manifest_elapsed)
    for note in notes:
        printfancy(f"Calibration warning. {note}")
    return {"voxel_size_um": voxel_size, "time_interval_s": interval, "elapsed_times_s": elapsed}
