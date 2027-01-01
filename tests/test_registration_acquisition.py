import json
from hashlib import sha256

import numpy as np
import pytest
import tifffile

from qlivecell.registration.acquisition import (
    TiffAcquisition, export_registered, fit_acquisition, iter_registered,
    load_acquisition_registration, map_acquisition_points, save_acquisition_registration,
)


def acquisition_fixture(tmp_path, layout="TZCYX", planes=2):
    shape = (4, planes, 2, 24, 32)
    pixels = np.zeros(shape, dtype=np.uint16)
    rng = np.random.default_rng(8)
    base = np.zeros(shape[-2:], dtype=np.uint16)
    base[6:17, 7:20] = rng.integers(10, 500, size=(11, 13))
    for observation in range(shape[0]):
        shifted = np.roll(base, observation, axis=1)
        for z in range(planes):
            pixels[observation, z, 0] = 3*shifted + 1000*z + 3000
            pixels[observation, z, 1] = shifted // (z + 1)
    elapsed = [0., 2., 4.5, 8.]
    metadata = dict(axes=layout, PhysicalSizeX=.7, PhysicalSizeY=.5, PhysicalSizeZ=1.5,
                    AcquisitionDate="2026-03-19T13:21:09+00:00",
                    Plane={"DeltaT": np.repeat(elapsed, planes*2).tolist(), "DeltaTUnit": ["s"]*(4*planes*2)})
    destination = tmp_path / "source.ome.tif"
    source = pixels if layout == "TZCYX" else pixels.transpose(0, 2, 1, 3, 4)
    tifffile.imwrite(destination, source, ome=True, photometric="minisblack", compression="deflate",
                     metadata=metadata)
    return destination, pixels, elapsed


@pytest.mark.parametrize("layout", ["TZCYX", "TCZYX"])
@pytest.mark.parametrize("reference,mode,anchor", [
    ("first", None, 0), ("previous", None, 0), (1, "consecutive", 1),
    (2, "reference", 2), (2, "consecutive", 2), (3, "consecutive", 3), (3, "reference", 3),
])
def test_compressed_equal_c_z_registration_does_not_decode_or_warp_channels_as_z(tmp_path, monkeypatch, layout, reference, mode, anchor):
    source, pixels, elapsed = acquisition_fixture(tmp_path, layout)
    native = sha256(source.read_bytes()).digest()

    def forbid_series(*args, **kwargs):
        raise AssertionError("Full-series pixel decoder used")

    monkeypatch.setattr(tifffile.TiffFile, "asarray", forbid_series)
    pages = []
    original = tifffile.TiffPage.asarray

    def count_pages(self, *args, **kwargs):
        pages.append(self.index)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", count_pages)
    experiment = TiffAcquisition(source)
    reg, diagnostics = fit_acquisition(experiment, channel=1, reference=reference, mode=mode, normalization=None)
    assert reg is not None, diagnostics
    assert len(pages) == 8   # 4 times × 2 Z × 1 selected channel
    assert experiment.calibration["elapsed_times_s"] == elapsed
    assert reg["reference_index"] == anchor
    assert diagnostics[anchor]["origin"] == "explicit_identity"
    for index, detail in enumerate(diagnostics):
        expected = anchor
        if reg["mode"] == "consecutive" and index != anchor:
            expected = index - 1 if index > anchor else index + 1
        assert detail["reference_index"] == expected
    observed = list(iter_registered(experiment, reg))
    assert len(pages) == 8 + 4*2*2  # one original decode per time, plane and channel
    for index, frame, support in observed:
        assert frame.shape == pixels[index].shape and support.shape == (2, 24, 32)
        np.testing.assert_array_equal(frame.transpose(1, 0, 2, 3)[:, support],
                                      pixels[anchor].transpose(1, 0, 2, 3)[:, support])
    assert sha256(source.read_bytes()).digest() == native


def test_previous_support_and_single_final_intensity_interpolation(tmp_path):
    source, _, _ = acquisition_fixture(tmp_path, planes=1)
    acq = TiffAcquisition(source)
    assert acq.spatial_shape == (24, 32)
    matrices = np.repeat(np.eye(3)[None], 4, axis=0)
    matrices[1:, 1, -1] = [.5, .5, -1.]
    reg = dict(kind="affine", shape=acq.spatial_shape, moving_shape=acq.spatial_shape,
               scale=acq.scale, frames=len(acq), mode="consecutive", reference_index=0,
               accumulate=False, matrix=matrices)
    _, (_, warped, good), (_, single, valid), (_, cancelled, retained) = list(iter_registered(acq, reg))
    assert warped.dtype == np.float32
    assert not good[:, :, -1].any()
    np.testing.assert_array_equal(single[..., :-1], acq.read(2)[..., 1:])
    assert valid[:, :, :-1].all() and not valid[:, :, -1].any()
    np.testing.assert_array_equal(cancelled[..., :-1], acq.read(3)[..., :-1])
    assert not retained[:, :, -1].any()


def test_detached_roundtrip_export_and_no_overwrite(tmp_path):
    path, source_pixels, elapsed = acquisition_fixture(tmp_path, layout="TCZYX")
    acq = TiffAcquisition(path)
    reg, diagnostics = fit_acquisition(acq, channel=1, reference="previous", normalization=None)
    saved = tmp_path / "maps"
    save_acquisition_registration(saved, acq, reg, channel=1, diagnostics=diagnostics)
    assert {file.name for file in saved.iterdir()} == {"manifest.json", "transforms.npz"}
    reopened, meta = load_acquisition_registration(saved, acq)
    assert meta["channel"] == 1 and meta["source_indices"] == [0, 1, 2, 3]
    assert meta["original_source"] == str(path)
    assert meta["coordinate_order"] == "ZYX" and meta["direction"] == "reference_to_moving"
    assert meta["estimation"]["method"] == "translation"
    assert meta["estimation"]["parameters"]["normalization"] is None
    assert meta["estimation"]["software"]["scikit-image"]
    assert meta["diagnostics"][0]["origin"] == "explicit_identity"
    np.testing.assert_array_equal(reopened["matrix"], reg["matrix"])
    export = tmp_path / "export"
    export_registered(export, acq, reopened, channel=1, diagnostics=diagnostics)
    derived = TiffAcquisition(export / "registered.ome.tif")
    assert derived.calibration["elapsed_times_s"] == elapsed
    assert derived.calibration["voxel_size_um"] == acq.calibration["voxel_size_um"]
    assert derived.acquisition_dates == acq.acquisition_dates
    assert derived.dtype == np.float32 and derived.shape == source_pixels.shape
    support = np.load(export / "support.npy", mmap_mode="r")
    for index, frame, valid in iter_registered(acq, reg):
        np.testing.assert_array_equal(derived.read(index), frame)
        np.testing.assert_array_equal(support[index], valid)
    with pytest.raises(FileExistsError):
        export_registered(export, acq, reg, channel=1)
    with pytest.raises(ValueError, match="declared channel"):
        export_registered(tmp_path / "wrong-channel", acq, reg, channel=0)


def test_same_shape_other_source_and_invalid_channel_are_rejected(tmp_path):
    source, pixels, _ = acquisition_fixture(tmp_path, planes=1)
    acq = TiffAcquisition(source)
    with pytest.raises(IndexError, match="channel"):
        fit_acquisition(acq, channel=2)
    reg, _ = fit_acquisition(acq, channel=1)
    maps = tmp_path / "maps"
    save_acquisition_registration(maps, acq, reg, channel=1)
    other = tmp_path / "copy.ome.tif"
    other.write_bytes(source.read_bytes())
    other_acquisition = TiffAcquisition(other)
    with pytest.raises(ValueError, match="source acquisition"):
        load_acquisition_registration(maps, other_acquisition)
    with pytest.raises(ValueError, match="different source acquisition"):
        list(iter_registered(other_acquisition, reg))
    raw = maps / "transforms.npz"
    raw.write_bytes(raw.read_bytes() + b"mismatch")
    with pytest.raises(ValueError, match="manifest"):
        load_acquisition_registration(maps, acq)


def test_split_numeric_positions_and_source_indices(tmp_path):
    folder = tmp_path / "split"
    folder.mkdir()
    image = np.random.default_rng(5).integers(0, 300, size=(18, 19), dtype=np.uint16)
    for position, identifier in enumerate([8, 9, 10]):
        tifffile.imwrite(folder / f"t{identifier:03d}.tif", np.roll(image, position, axis=1))
    experiment = TiffAcquisition(folder, name_format="t{:03d}", calibration={"voxel_size_um": [None, .5, .7],
                                                                           "elapsed_times_s": [0., 2., 5.]})
    reg, diagnostics = fit_acquisition(experiment, channel=0, normalization=None)
    assert experiment.source_indices == [8, 9, 10]
    assert reg is not None, diagnostics
    np.testing.assert_array_equal(reg["matrix"][:, 1, -1], [0, 1, 2])


def test_missing_lateral_spacing_requires_explicit_calibration(tmp_path):
    source = tmp_path / "missing.ome.tif"
    image = np.arange(60, dtype=np.uint16).reshape(6, 10)
    tifffile.imwrite(source, image, ome=True, photometric="minisblack",
                     metadata={"axes": "YX", "PhysicalSizeX": .7})
    with pytest.raises(ValueError, match="independently measured"):
        fit_acquisition(TiffAcquisition(source), channel=0)
    calibrated = TiffAcquisition(source, calibration={"voxel_size_um": [None, .5, .7]})
    reg, _ = fit_acquisition(calibrated, channel=0)
    assert reg["scale"] == (.5, .7)


def test_coarse_nonlinear_route_persists_support_and_native_point_mapping(tmp_path):
    source, pixels, _ = acquisition_fixture(tmp_path, planes=1)
    acq = TiffAcquisition(source)
    shape = acq.spatial_shape
    # The left route shifts laterally by 4 to 8 samples and then returns.
    # Endpoint validity alone would miss the excursion at the right boundary.
    fields = np.zeros((4, 2, 2, 2), dtype=np.float64)
    fields[1, :, :, 1] = [[4., 4.], [8., 8.]]
    fields[0] = -fields[1]
    fields[3, ..., 1] = -3.
    route = dict(kind="field", shape=shape, moving_shape=shape, scale=acq.scale, field=fields,
                 frames=4, mode="consecutive", reference_index=2, accumulate=False)
    save_acquisition_registration(tmp_path / "maps", acq, route, channel=1)
    reopened, _ = load_acquisition_registration(tmp_path / "maps", acq)
    assert reopened["field"].dtype == np.float64
    np.testing.assert_array_equal(reopened["field"], fields)
    points = [[0., 10.], [shape[0]-1., shape[1]-4.]]
    mapped, acquired = map_acquisition_points(acq, reopened, 0, points)
    np.testing.assert_array_equal(mapped, points)
    np.testing.assert_array_equal(acquired, [True, False])
    index, frame, support = next(iter_registered(acq, reopened))
    assert index == 0
    assert support[0, 0].sum() == shape[1] - 4
    assert support[0, -1].sum() == shape[1] - 8
    for channel in range(2):
        np.testing.assert_allclose(frame[0, channel][support[0]], pixels[0, 0, channel][support[0]], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(acq.read(0), pixels[0])


def test_central_reference_with_one_hundred_observations(tmp_path, monkeypatch):
    from qlivecell.registration import acquisition

    class IndexedImages:
        shape = (100, 1, 1, 2, 8)
        dtype = np.dtype("float32")
        scale = (.5, .7)
        spatial_shape = (2, 8)
        source_indices = list(range(100, 200))
        sources = []
        calibration = {"elapsed_times_s": (np.arange(100)**1.2).tolist()}
        acquisition_dates = []

        def __len__(self):
            return 100

        def read(self, index, *, channel):
            return np.full(self.spatial_shape, index, dtype=self.dtype)

        def verify_sources(self):
            pass

    def estimate(reference, moving, scale, backend, options):
        matrix = np.eye(3)
        matrix[1, -1] = (float(moving[0, 0]) - float(reference[0, 0])) / 16
        return dict(kind="affine", matrix=matrix, transformation="translation", backend="sitk"), {"status": "estimated"}

    monkeypatch.setattr(acquisition, "_estimate_pair", estimate)
    acq = IndexedImages()
    registration, diagnostics = fit_acquisition(acq, channel=0, reference=50, mode="consecutive", backend="sitk")
    assert [diagnostics[t]["reference_index"] for t in (0, 49, 50, 51, 99)] == [1, 50, 50, 50, 98]
    for index in (0, 99):
        points, support = map_acquisition_points(acq, registration, index, [[0., 3.5]])
        np.testing.assert_array_equal(points, [[0., 3.5 + (index - 50) / 16]])
        assert support[0]


@pytest.mark.parametrize("backend,options,dependency", [
    ("vt", {"transformation": "rigid", "pyramid_levels": 1}, "vt"),
    ("sitk", {"transformation": "affine", "pyramid_levels": 1}, "SimpleITK"),
    ("tvl1", {"normalization": "joint01"}, None),
    ("ilk", {"normalization": "joint01"}, None),
    ("elastix", {"model": "translation", "resolutions": 2}, "itk"),
])
def test_actual_pair_backends_fit_and_apply_consecutively(tmp_path, backend, options, dependency):
    from scipy.ndimage import shift

    if dependency:
        package = pytest.importorskip(dependency)
        if backend in ("vt", "sitk"):
            pytest.importorskip("registration_tools")
        if backend == "elastix" and not hasattr(package, "elastix_registration_method"):
            pytest.skip("itk-elastix is unavailable")
    coordinates = np.moveaxis(np.indices((56, 60), dtype=np.float32), 0, -1)
    image = np.zeros((56, 60), dtype=np.float32)
    for i, center in enumerate(((18, 19), (38, 27), (24, 43))):
        image += (i + 1) * np.exp(-np.sum((coordinates - center)**2, axis=-1) / (10.*(i + 2)))
    source = tmp_path / "microscopy-phantom.ome.tif"
    planes = np.stack([shift(image, (0., 2.*i), order=1) for i in range(3)])
    tifffile.imwrite(source, planes, ome=True, photometric="minisblack",
                     metadata={"axes": "TYX", "PhysicalSizeY": .42, "PhysicalSizeX": .69})
    acq = TiffAcquisition(source)
    registration, diagnostics = fit_acquisition(acq, channel=0, reference=1, mode="consecutive",
                                                backend=backend, **options)
    assert [info["status"] for info in diagnostics] == ["estimated", "reference", "estimated"]
    assert registration["estimation"]["method"] == backend
    assert registration["estimation"]["parameters"] == options
    for index, frame, valid in iter_registered(acq, registration):
        assert valid[0, 20:40, 20:40].all()
        point, acquired = map_acquisition_points(acq, registration, index, [[27., 27.]])
        assert acquired[0]
        np.testing.assert_allclose(point[0], [27, 27 + (index-1)*2], atol=.85)
        np.testing.assert_allclose(frame[0, 0, 20:40, 20:40], planes[1, 20:40, 20:40], atol=.22)


def test_reference_must_have_explicit_identity(tmp_path):
    source, _, _ = acquisition_fixture(tmp_path, planes=1)
    acq = TiffAcquisition(source)
    registration, _ = fit_acquisition(acq, channel=0, reference=2, mode="consecutive")
    registration["matrix"][2, 0, -1] = 1.
    with pytest.raises(ValueError, match="explicit identity"):
        map_acquisition_points(acq, registration, 2, [[1., 1.]])


@pytest.mark.parametrize("backend,options,error,match", [
    ("translation", {"upsample_factor": True}, ValueError, "upsample_factor"),
    ("vt", {"pyramid_levels": True}, ValueError, "pyramid_levels"),
    ("sitk", {"transformation": "unsupported"}, ValueError, "transformation"),
    ("tvl1", {"normalization": "unsupported"}, ValueError, "normalization"),
    ("ilk", {"unknown_option": 7}, TypeError, "unknown_option"),
    ("elastix", {"iterations": 0}, ValueError, "iterations"),
])
def test_acquisition_validates_adapter_options_before_first_read(backend, options, error, match):
    class Singleton:
        shape = (1, 1, 1, 6, 8)
        scale = (.5, .7)

        def __len__(self):
            return 1

        def read(self, index, *, channel):
            pytest.fail("Read a pixel before validating registration options.")

    with pytest.raises(error, match=match):
        fit_acquisition(Singleton(), channel=0, backend=backend, **options)


@pytest.mark.parametrize("split", [False, True])
def test_registration_bundle_rejects_different_source_axis_interpretation(tmp_path, split):
    pixels = np.arange(2 * 2 * 12 * 16, dtype=np.uint16).reshape(2, 2, 12, 16)
    if split:
        source = tmp_path / "split"
        source.mkdir()
        for index in range(2):
            tifffile.imwrite(source / f"t{index:03d}.tif", np.roll(pixels, index, axis=-1),
                             photometric="minisblack", metadata={"axes": "QQYX"})
    else:
        source = tmp_path / "ambiguous.tif"
        tifffile.imwrite(source, pixels, photometric="minisblack", metadata={"axes": "QQYX"})
    calibration = {"voxel_size_um": [1.5, .5, .7]}
    settings = {"calibration": calibration, "name_format": "t{:03d}"}
    intended = TiffAcquisition(source, axes="ZCYX", **settings)
    incompatible = TiffAcquisition(source, axes="CZYX", **settings)
    assert intended.shape == incompatible.shape
    assert intended.calibration == incompatible.calibration
    assert [record["sha256"] for record in intended.sources] == [
        record["sha256"] for record in incompatible.sources
    ]
    np.testing.assert_array_equal(intended.read(0), pixels)
    np.testing.assert_array_equal(incompatible.read(0), pixels.swapaxes(0, 1))

    registration, diagnostics = fit_acquisition(intended, channel=0, normalization=None)
    assert registration is not None, diagnostics
    bundle = tmp_path / "bundle"
    save_acquisition_registration(bundle, intended, registration, channel=0)
    reopened, manifest = load_acquisition_registration(bundle, TiffAcquisition(source, axes="ZCYX", **settings))
    np.testing.assert_array_equal(reopened["matrix"], registration["matrix"])
    with pytest.raises(ValueError, match="source acquisition"):
        load_acquisition_registration(bundle, incompatible)
    with pytest.raises(ValueError, match="source acquisition"):
        list(iter_registered(incompatible, reopened))
    assert manifest["axes"] == "TZCYX"
    assert [record["axes"] for record in manifest["sources"]] == ["ZCYX"] * len(intended.files)


def test_manifest_records_each_resolved_layout_in_a_split_acquisition(tmp_path):
    source = tmp_path / "split"
    source.mkdir()
    pixels = np.arange(2 * 2 * 12 * 16, dtype=np.uint16).reshape(2, 2, 12, 16)
    for index, layout in enumerate(("ZCYX", "CZYX")):
        frame = pixels if layout == "ZCYX" else pixels.swapaxes(0, 1)
        tifffile.imwrite(source / f"t{index:03d}.ome.tif", frame, ome=True, photometric="minisblack",
                         metadata={"axes": layout, "PhysicalSizeZ": 1.5,
                                   "PhysicalSizeY": .5, "PhysicalSizeX": .7})
    acq = TiffAcquisition(source, name_format="t{:03d}")
    np.testing.assert_array_equal(acq.read(0), pixels)
    np.testing.assert_array_equal(acq.read(1), pixels)
    registration, diagnostics = fit_acquisition(acq, channel=0, normalization=None)
    assert registration is not None, diagnostics
    bundle = tmp_path / "bundle"
    save_acquisition_registration(bundle, acq, registration, channel=0)
    _, manifest = load_acquisition_registration(bundle, acq)
    assert [record["axes"] for record in manifest["sources"]] == ["ZCYX", "CZYX"]

    # A preview manifest without one layout cannot establish the source association.
    manifest["sources"][1].pop("axes")
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="source acquisition"):
        load_acquisition_registration(bundle, acq)
