import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D, fill_segmentation_args


class AIS:
    initialize = generate = Mock()


class VideoPredictor:
    propagate_in_video = Mock()


class APG(AIS):
    _video_predictor = VideoPredictor()


class TiledAPG:
    initialize = generate = Mock()
    _predictor = VideoPredictor()


def upstream(infer):
    return patch.dict(sys.modules, {
        'micro_sam.v2.automatic_segmentation': SimpleNamespace(automatic_instance_segmentation=infer),
        'micro_sam.v2.automatic_prompt_generation': SimpleNamespace(
            AutomaticPromptGenerator=APG, TiledAutomaticPromptGenerator=TiledAPG),
        'micro_sam.v2.instance_segmentation': SimpleNamespace(
            UniSAM2InstanceSegmentation=AIS, TiledUniSAM2InstanceSegmentation=type('TiledAIS', (AIS,), {})),
    })


@pytest.mark.parametrize('segmenter', [APG, TiledAPG])
def test_apg_forwards_controls_and_achieved_spacing(segmenter):
    model = (VideoPredictor(), segmenter())
    stack = np.arange(2*2*5*6, dtype=np.float32).reshape(2, 2, 5, 6)
    original = stack.copy()
    prep = check_preprocessing_args([dict(method='spatial_resampling', scope='plane', scale=2)],
                                    spatial_shape=(2, 5, 6), segment3D=True, voxel_size=(2., 1., 1.))
    args, kwargs = fill_segmentation_args(dict(method='microsam3D', model=model, sigma_units='um', sigma=.5,
        input_channels=[1], candidate_threshold=[5., 8.], score_threshold=.6, tile_shape=(2, 6, 6),
        halo=(0, 2, 2), max_overlap=.7, early_stop_patience=None, propagation_waves=2, n_objects_per_pass=4))

    def infer(predictor, segmenter, volume, **options):
        assert predictor is model[0] and segmenter is model[1]
        assert volume.shape == (2, 10, 12)
        assert options == dict(ndim=3, verbose=False, spacing=(2., .5, .5), sigma=.5,
                               candidate_threshold=[5., 8.], score_threshold=.6, tile_shape=(2, 6, 6),
                               halo=(0, 2, 2), max_overlap=.7, early_stop_patience=None,
                               propagation_waves=2, n_objects_per_pass=4)
        raster = np.zeros(volume.shape, dtype=np.uint32)
        raster[:, 2:8, 2:8] = 9
        raster[0, 4:6, 4:6] = 0
        volume.fill(0)
        return raster

    with upstream(infer):
        _, masks, labels = cell_segmentation3D(stack, args, kwargs, channel_selection=[1],
                                               voxel_size=(2., 1., 1.), preprocessing_args=prep)
    assert labels == [[8], [8]] and len(masks[0][0]) == 8 and len(masks[1][0]) == 9
    np.testing.assert_array_equal(stack, original)


@pytest.mark.parametrize('engine, options, message', [(APG, {'density_threshold': 60}, 'candidate_threshold'),
    (AIS, {'candidate_threshold': 12}, 'APG parameters')])
def test_apg_and_ais_specific_arguments_do_not_cross(engine, options, message):
    args, kwargs = fill_segmentation_args(dict(method='microsam3D', model=(VideoPredictor(), engine()), **options))
    with upstream(Mock()), pytest.raises(ValueError, match=message):
        cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)


def test_apg_reopens_without_microsam(tmp_path):
    source = tmp_path / 'source.ome.tif'
    tifffile.imwrite(source, np.arange(2*3*8*9, dtype=np.uint16).reshape(2, 3, 8, 9), ome=True,
                     photometric='minisblack', metadata={'axes': 'TZYX'})
    raster = np.zeros((3, 8, 9), dtype=np.uint32)
    raster[[0, 2], 2:5, 2:5] = 7
    path = tmp_path / 'results'
    tracker = cellSegTrack(source, str(path), segmentation_args=dict(method='microsam3D', model=(VideoPredictor(), APG())))
    with upstream(Mock(side_effect=[raster, np.zeros_like(raster)])):
        tracker.cell_segmentation()
    with patch.dict(sys.modules, {'micro_sam': None}):
        reopened = cellSegTrack(source, str(path))
        reopened.load()
    assert reopened._seg_args['model'] is None
    cell, = reopened.jitcells
    assert list(cell.zs[0]) == [0, 2] and not np.load(path / '1.npy').any()
    np.testing.assert_array_equal(np.load(path / '0.npy'), (raster > 0).astype(np.uint16))


@pytest.mark.parametrize('engine', [APG, TiledAPG])
def test_apg_forwards_proposal_and_refinement_options(engine):
    model = (VideoPredictor(), engine())
    options = dict(n_iter=24, dt=.25, min_candidate_size=8, multimasking=False,
                   refinement='points+boxes+masks', refinement_kwargs=dict(conditioning='mask', n_negatives=2),
                   max_size_factor=1.5)
    args, kwargs = fill_segmentation_args(dict(method='microsam3D', model=model, **options))
    infer = Mock(return_value=np.zeros((2, 4, 5), dtype=np.uint32))
    with upstream(infer):
        _, masks, labels = cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    assert infer.call_args.kwargs == dict(ndim=3, verbose=False, **options)
    assert masks == labels == [[], []]


@pytest.mark.parametrize('options, forwarded', [
    ({}, {}),
    ({'early_stop_patience': None}, {'early_stop_patience': None}),
    ({'refinement': None, 'n_iter': None, 'dt': None, 'min_candidate_size': None,
      'refinement_kwargs': None, 'max_size_factor': None}, {'refinement': None}),
    ({'refinement': 'default'}, {'refinement': 'default'}),
])
def test_apg_omission_and_explicit_disable(options, forwarded):
    args, kwargs = fill_segmentation_args(dict(method='microsam3D', model=(VideoPredictor(), APG()), **options))
    infer = Mock(return_value=np.zeros((2, 4, 5), dtype=np.uint32))
    with upstream(infer):
        cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    assert infer.call_args.kwargs == dict(ndim=3, verbose=False, **forwarded)


@pytest.mark.parametrize('engine, attribute', [(APG, '_video_predictor'), (TiledAPG, '_predictor')])
def test_apg_reports_absent_internal_predictor(engine, attribute, monkeypatch):
    monkeypatch.delattr(engine, attribute)
    args, kwargs = fill_segmentation_args(dict(method='microsam3D', model=(VideoPredictor(), engine())))
    infer = Mock()
    with upstream(infer), pytest.raises(TypeError, match='initialized with ndim=3'):
        cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    infer.assert_not_called()


def test_apg_requires_a_top_level_video_predictor():
    args, kwargs = fill_segmentation_args(dict(method='microsam3D', model=(object(), APG())))
    infer = Mock()
    with upstream(infer), pytest.raises(TypeError, match='a volumetric APG pair'):
        cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    infer.assert_not_called()


@pytest.mark.parametrize('option, value', [('n_iter', 24), ('dt', .25), ('min_candidate_size', 8),
    ('multimasking', False), ('refinement', None), ('refinement_kwargs', {}), ('max_size_factor', 1.5)])
def test_new_apg_options_do_not_change_ais_or_microsam2d_contracts(option, value):
    infer = Mock()
    model = (object(), AIS())
    args, kwargs = fill_segmentation_args(dict(method='microsam3D', model=model, **{option: value}))
    with upstream(infer), pytest.raises(ValueError, match='APG parameters require a volumetric APG pair'):
        cell_segmentation3D(np.ones((2, 1, 4, 5)), args, kwargs)
    infer.assert_not_called()
    with pytest.raises(Exception, match=f'key {option} is not a correct argument'):
        fill_segmentation_args(dict(method='microsam2D', model=model, **{option: value}))
