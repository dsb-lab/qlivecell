from unittest.mock import PropertyMock, patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tools.input_tools import (
    inspect_tiff_source, separate_times_hyperstack, tif_reader_5D,
)
from qlivecell.celltrack.core.tools.save_tools import read_split_times, save_metadata


UUIDS = [f"urn:uuid:00000000-0000-4000-8000-00000000000{t}" for t in range(3)]


def write_movie(path, pixels, references, local_uuid=UUIDS[0], bigtiff=False):
    uuid = f' UUID="{local_uuid}"' if local_uuid is not None else ""
    planes = "".join(f'<Plane TheT="{t}" TheZ="0" TheC="0" DeltaT="{time}"/>'
                     for t, time in enumerate([0, 7, 17]))
    description = (
        f'<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"{uuid}>'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" '
        'Type="uint16" SizeX="7" SizeY="4" SizeZ="1" SizeC="1" SizeT="3" '
        'PhysicalSizeX="0.2" PhysicalSizeY="0.3">'
        '<Channel ID="Channel:0:0" SamplesPerPixel="1"/>'
        f'{references}{planes}</Pixels></Image></OME>'
    )
    tifffile.imwrite(path, pixels, ome=False, bigtiff=bigtiff, metadata=None,
                     photometric="minisblack", description=description)


def write_linked(folder, missing=()):
    references = "".join(
        f'<TiffData IFD="0" FirstT="{t}" PlaneCount="1">'
        f'<UUID FileName="{t}.ome.tif">{uuid}</UUID></TiffData>'
        for t, uuid in enumerate(UUIDS)
    )
    for t, uuid in enumerate(UUIDS):
        if t not in missing:
            pixels = np.full((4, 7), t + 1, dtype=np.uint16)
            write_movie(folder / f"{t}.ome.tif", pixels, references, uuid)
    return folder / "0.ome.tif"


@pytest.mark.parametrize("missing", [(), (1,), (2,), (1, 2)])
def test_linked_tiff_is_rejected_before_series_discovery(tmp_path, missing):
    source = write_linked(tmp_path, missing)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}

    operations = [
        lambda: inspect_tiff_source(source, None),
        lambda: tif_reader_5D(source),
        lambda: read_split_times(source, [0, 1, 2]),
        lambda: separate_times_hyperstack(str(tmp_path) + "/", source.name, folder_name="split"),
        lambda: cellSegTrack(source, str(tmp_path / "results")),
    ]
    open_tiff = tifffile.TiffFile.__init__
    for operation in operations:
        with patch.object(tifffile.TiffFile, "__init__", autospec=True, side_effect=open_tiff) as opened, \
                patch.object(tifffile.TiffFile, "series", new_callable=PropertyMock,
                             side_effect=AssertionError("discovered the TIFF series")) as series, \
                patch.object(tifffile.TiffFile, "asarray") as decoded:
            with pytest.raises(ValueError, match=r"0\.ome\.tif: linked multifile OME-TIFF.*1\.ome\.tif"):
                operation()
        assert opened.call_count == 1
        series.assert_not_called()
        decoded.assert_not_called()

    assert {path: path.read_bytes() for path in tmp_path.glob("*.tif")} == before
    assert not (tmp_path / "split").exists()
    assert not list((tmp_path / "results").glob("*"))


@pytest.mark.parametrize("reference", [
    f"<UUID>{UUIDS[1]}</UUID>",
    f'<UUID FileName="movie.ome.tif">{UUIDS[1]}</UUID>',
])
def test_external_uuid_is_rejected_even_without_an_external_filename(tmp_path, reference):
    path = tmp_path / "movie.ome.tif"
    write_movie(path, np.zeros((3, 4, 7), dtype=np.uint16), f"<TiffData>{reference}</TiffData>")
    with pytest.raises(ValueError, match="linked multifile OME-TIFF"):
        tif_reader_5D(path)


def test_binary_only_ome_metadata_is_rejected(tmp_path):
    path = tmp_path / "binary.ome.tif"
    description = ('<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
                   f'<BinaryOnly MetadataFile="companion.ome.xml" UUID="{UUIDS[0]}"/></OME>')
    tifffile.imwrite(path, np.zeros((4, 7), dtype=np.uint16), ome=False,
                     metadata=None, description=description)
    with pytest.raises(ValueError, match=r"external OME metadata.*companion\.ome\.xml"):
        tif_reader_5D(path)


@pytest.mark.parametrize("bigtiff, local_uuid, filename, relocate", [
    (False, UUIDS[0], "movie.ome.tif", True),
    (True, UUIDS[0], None, True),
    (False, None, "movie.ome.tif", False),
])
def test_internal_ome_references_preserve_native_pixels(tmp_path, bigtiff, local_uuid, filename, relocate):
    source = tmp_path / "movie.ome.tif"
    image = np.full((3, 4, 7), 1200, dtype=np.uint16)
    image[1] = 0
    name = f' FileName="{filename}"' if filename is not None else ""
    reference = f'<TiffData PlaneCount="3"><UUID{name}>{UUIDS[0]}</UUID></TiffData>'
    write_movie(source, image, reference, local_uuid, bigtiff)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    source = source.rename(elsewhere / ("renamed.ome.tif" if relocate else source.name))

    open_tiff = tifffile.TiffFile.__init__
    decode_tiff = tifffile.TiffFile.asarray
    with patch.object(tifffile.TiffFile, "__init__", autospec=True, side_effect=open_tiff) as opened, \
            patch.object(tifffile.TiffFile, "asarray", autospec=True, side_effect=decode_tiff) as decoded:
        actual, calibration = tif_reader_5D(source)
    assert (opened.call_count, decoded.call_count) == (1, 1)
    assert actual.dtype == image.dtype
    np.testing.assert_array_equal(actual[:, 0, 0], image)
    assert calibration["elapsed_times_s"] == [0, 7, 17]
    assert calibration["voxel_size"] == [None, 0.3, 0.2]


def test_linked_input_cannot_reopen_saved_results(tmp_path):
    independent = tmp_path / "independent"
    independent.mkdir()
    source = independent / "0.ome.tif"
    image = np.full((3, 4, 7), 1, dtype=np.uint16)
    write_movie(source, image, '<TiffData PlaneCount="3"/>')
    results = tmp_path / "results"
    tracker = cellSegTrack(source, str(results))
    tracker.metadata.apo_cells = [[0, 1]]
    tracker.metadata.mito_cells = [[[0, 0], [1, 1], [2, 1]]]
    tracker.metadata.blocked_cells = [0]
    save_metadata(tracker.metadata, str(results))
    for t in range(3):
        np.save(results / f"{t}.npy", image[t:t+1])
    (results / "backup" / "1.npy").write_bytes((results / "1.npy").read_bytes())
    saved = {path: path.read_bytes() for path in results.rglob("*") if path.is_file()}

    linked = tmp_path / "linked"
    linked.mkdir()
    source = write_linked(linked)
    source_bytes = {path: path.read_bytes() for path in linked.iterdir()}
    with patch.object(np, "load", side_effect=AssertionError("read saved raster")), \
            patch.object(np, "save", side_effect=AssertionError("wrote saved raster")):
        with pytest.raises(ValueError, match="linked multifile OME-TIFF"):
            cellSegTrack(source, str(results)).load()
    assert {path: path.read_bytes() for path in results.rglob("*") if path.is_file()} == saved
    assert {path: path.read_bytes() for path in linked.iterdir()} == source_bytes
