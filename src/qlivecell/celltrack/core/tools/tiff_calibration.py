from datetime import datetime, timezone
from math import isclose, isfinite
import re
from xml.etree import ElementTree


_LENGTH_TO_UM = {
    "nm": 0.001, "nanometer": 0.001, "nanometre": 0.001,
    "um": 1., "µm": 1., "micron": 1., "micrometer": 1., "micrometre": 1.,
    "mm": 1000., "cm": 10000., "m": 1000000., "in": 25400., "inch": 25400.,
    "Å": 0.0001, "angstrom": 0.0001, "inches": 25400.,
}
_TIME_TO_S = {
    "us": 0.000001, "µs": 0.000001, "ms": 0.001, "msec": 0.001,
    "s": 1., "sec": 1., "second": 1.,
    "min": 60., "minute": 60., "h": 3600., "hr": 3600., "hour": 3600.,
    "d": 86400., "day": 86400.,
}
_TIFF_LENGTH_TO_UM = {2: 25400., 3: 10000.}


def _unit_scale(unit, scales, field):
    if unit is None:
        return None
    if isinstance(unit, str):
        # ImageJ writes non-ASCII units as Java properties escapes.
        if r"\u" in unit:
            unit = re.sub(r"\\u([0-9a-fA-F]{4})", lambda match: chr(int(match[1], 16)), unit)
        unit = unit.strip().replace("μ", "µ")
        if unit in ("", "pixel", "pixels", "px", "reference frame", "frame", "frames"):
            return None
        if unit in scales:
            return scales[unit]
        if len(unit) > 2 and unit.lower().removesuffix("s") in scales:
            return scales[unit.lower().removesuffix("s")]
    raise ValueError(f"{field} uses unsupported unit {unit!r}.")


def _physical_value(value, scale, field, allow_zero=False):
    if value is None or scale is None:
        return None
    try:
        if isinstance(value, bool):
            raise ValueError
        value = float(value) * scale
    except (TypeError, ValueError, OverflowError):
        value = float("nan")
    if not isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        requirement = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{field} must be finite and {requirement}.")
    return value


def _lateral_spacing(tags, kind, description, ome_pixels):
    resolution_unit = tags.get("ResolutionUnit")
    code = None if resolution_unit is None else resolution_unit.value
    if code not in (None, 1, 2, 3):
        raise ValueError(f"Unsupported TIFF ResolutionUnit {code!r}.")
    tiff_scale = _TIFF_LENGTH_TO_UM.get(code)
    unit = description.get("unit")
    software = tags.get("Software")
    tifffile_written = software is not None and software.value == "tifffile.py"

    # qlivecell's shaped splits supply XY resolution in the description's unit.
    # tifffile writes INCH by default when given resolution without resolutionunit.
    if (kind == "shaped" and tifffile_written and code == 2
            and description.get("axes") == "ZCYX" and "spacing" in description):
        tiff_scale = None

    resolutions = [tags.get("YResolution"), tags.get("XResolution")]
    if (kind == "imagej" and code == 2
            and all(tag is not None and tag.value == (72, 1) for tag in resolutions)):
        # ImageJ treats 72 dpi as a display default.
        resolutions = [None, None]

    # ImageJ interprets this pair of fields as XY rationals in centimetres.
    # The description still sets the default Z unit.
    if kind == "imagej" and code == 3 and unit == "um":
        unit = "cm"
    x_scale = None
    if kind == "imagej" and tiff_scale is not None and "yunit" in description:
        x_scale = _unit_scale(unit, _LENGTH_TO_UM, "ImageJ unit")
    # tifffile inserts 1/1 for both axes when no resolution is supplied.
    if (tiff_scale is None and code != 2 and tifffile_written
            and all(tag is not None and tag.value == (1, 1) for tag in resolutions)):
        resolutions = [None, None]

    lateral = []
    for axis, tag in zip("YX", resolutions):
        field = f"{axis}Resolution"
        axis_unit = description.get("yunit", unit) if axis == "Y" else unit
        description_scale = None
        if tag is not None:
            description_scale = _unit_scale(axis_unit, _LENGTH_TO_UM, field)
        if (kind == "imagej" and axis == "Y" and "yunit" in description
                and tiff_scale is not None and x_scale in (None, tiff_scale)):
            # ImageJ uses the X unit for the TIFF tag and records Y's override separately.
            scale = description_scale
        else:
            if (description_scale is not None and tiff_scale is not None
                    and description_scale != tiff_scale):
                raise ValueError(f"{field} has conflicting TIFF and {kind} units.")
            scale = description_scale if description_scale is not None else tiff_scale

        size = None
        if tag is not None and scale is not None:
            numerator, denominator = tag.value
            if numerator <= 0 or denominator <= 0:
                raise ValueError(f"{field} must be finite and positive.")
            size = _physical_value(denominator / numerator, scale, field)

        field = f"PhysicalSize{axis}"
        if field in ome_pixels:
            ome_scale = _unit_scale(ome_pixels.get(f"{field}Unit", "µm"), _LENGTH_TO_UM, field)
            ome_size = _physical_value(ome_pixels[field], ome_scale, field)
            if (ome_size is not None and size is not None
                    and not isclose(ome_size, size, rel_tol=1e-6)):
                raise ValueError(f"{field} conflicts with TIFF {axis}Resolution.")
            size = ome_size
        lateral.append(size)
    return lateral


def _ome_elapsed_times(pixels, shape):
    times, slices, channels = shape[:3]
    elapsed = {}
    references = {}
    ambiguous = False
    for plane in pixels.iterfind("{*}Plane"):
        fields = plane.attrib
        if "DeltaT" not in fields:
            continue
        scale = _unit_scale(fields.get("DeltaTUnit", "s"), _TIME_TO_S, "DeltaT")
        value = _physical_value(fields["DeltaT"], scale, "DeltaT", allow_zero=True)
        if value is None:
            continue
        try:
            t, z, c = (int(fields[name]) for name in ("TheT", "TheZ", "TheC"))
        except (KeyError, ValueError):
            raise ValueError("OME DeltaT requires integer TheT, TheZ and TheC.") from None
        if not (0 <= t < times and 0 <= z < slices and 0 <= c < channels):
            raise ValueError("OME DeltaT plane indices are outside the TIFF shape.")
        planes = references.setdefault(t, set())
        if (z, c) in planes:
            raise ValueError("OME DeltaT has duplicate plane indices.")
        planes.add((z, c))
        if t not in elapsed:
            elapsed[t] = value
        elif not isclose(elapsed[t], value, rel_tol=0., abs_tol=1e-9):
            ambiguous = True

    # Require coverage of all observations with at least one common plane reference.
    if ambiguous or len(elapsed) != times:
        return None
    common_planes = references[0].copy()
    for t in range(1, times):
        common_planes.intersection_update(references[t])
        if not common_planes:
            return None
    elapsed = [elapsed[t] for t in range(times)]
    if any(elapsed[t] <= elapsed[t - 1] for t in range(1, times)):
        raise ValueError("OME DeltaT must be strictly increasing in TheT order.")
    return elapsed


def _acquisition_datetime(image):
    date = image.findtext("{*}AcquisitionDate")
    if date is None:
        return None
    date = date.strip()
    if date.endswith("Z"):
        date = date[:-1] + "+00:00"
    try:
        value = datetime.fromisoformat(date)
    except ValueError:
        raise ValueError("Invalid OME AcquisitionDate.") from None
    if value.tzinfo is None:
        return None
    return value.astimezone(timezone.utc).isoformat()


def extract_tiff_calibration(tif, kind, shape):
    """Read ZYX µm and timing in seconds from an already open TIFF."""
    description = {}
    ome_pixels = {}
    elapsed = date = interval = None
    if kind == "ome":
        images = ElementTree.fromstring(tif.ome_metadata).findall("{*}Image")
        if len(images) != 1 or images[0].find("{*}Pixels") is None:
            raise ValueError("OME calibration requires one Image with Pixels metadata.")
        image = images[0]
        pixels = image.find("{*}Pixels")
        ome_pixels = pixels.attrib
        if "TimeIncrement" in ome_pixels:
            scale = _unit_scale(ome_pixels.get("TimeIncrementUnit", "s"), _TIME_TO_S,
                                "TimeIncrement")
            interval = _physical_value(ome_pixels["TimeIncrement"], scale, "TimeIncrement")
        # The experiment resolver decides between nominal and recorded times.
        elapsed = _ome_elapsed_times(pixels, shape)
        date = _acquisition_datetime(image)
    elif kind == "imagej":
        description = tif.imagej_metadata
        if "finterval" in description:
            scale = _unit_scale(description.get("tunit", "sec"), _TIME_TO_S, "finterval")
            interval = _physical_value(description["finterval"], scale, "finterval")
    elif kind == "shaped":
        description = tif.shaped_metadata[0]

    z_size = None
    if shape[1] > 1:
        if "PhysicalSizeZ" in ome_pixels:
            scale = _unit_scale(ome_pixels.get("PhysicalSizeZUnit", "µm"),
                                _LENGTH_TO_UM, "PhysicalSizeZ")
            z_size = _physical_value(ome_pixels["PhysicalSizeZ"], scale, "PhysicalSizeZ")
        elif "spacing" in description:
            scale = _unit_scale(description.get("zunit", description.get("unit")),
                                _LENGTH_TO_UM, "spacing")
            z_size = _physical_value(description["spacing"], scale, "spacing")

    lateral = _lateral_spacing(tif.pages[0].tags, kind, description, ome_pixels)
    return {"voxel_size": [z_size, *lateral], "time_interval_s": interval,
            "elapsed_times_s": elapsed, "acquisition_datetime": date}


def tiff_spatial_tags(voxel_size):
    """Return writer options and metadata for representable physical dimensions."""
    tags, metadata = {}, {}
    if voxel_size is None:
        return tags, metadata
    z_size, y_size, x_size = voxel_size
    if y_size is not None and x_size is not None:
        tags = {"resolution": (10000. / x_size, 10000. / y_size),
                "resolutionunit": "CENTIMETER"}
        metadata["unit"] = "cm"
    if z_size is not None:
        metadata.update(spacing=z_size, zunit="um")
    return tags, metadata
