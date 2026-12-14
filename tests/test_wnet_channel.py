from unittest.mock import Mock, patch

import numpy as np
import pytest
from test_cellseg3d import settings, torch, upstream

from qlivecell.celltrack.core.segmentation.preprocessing import check_preprocessing_args
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D, fill_segmentation_args


@pytest.mark.parametrize('channel', [-1, True, 1.5, '1'])
def test_cellseg3d_rejects_invalid_semantic_index(channel):
    with pytest.raises(ValueError, match='nonnegative integer'):
        fill_segmentation_args(settings(output_channel=channel))


@pytest.mark.parametrize('channel', [0, 1])
def test_cellseg3d_selects_semantic_channel_after_joint_remapping(channel):
    model = settings()['model']
    args, kwargs = fill_segmentation_args(settings(model=model, output_channel=channel))
    stack = np.arange(60, dtype=np.float32).reshape(2, 1, 5, 6)

    def remap(scores):
        assert scores.shape == (1, 2, 2, 5, 6)
        return (scores - scores.min()) / (scores.max() - scores.min())

    def watershed(scores, **options):
        expected = (59 + stack[:, 0] * (1 if channel == 0 else -1)) / 118
        np.testing.assert_array_equal(scores, expected)
        return np.zeros(scores.shape, dtype=np.int32)

    with patch.object(model, 'forward', side_effect=lambda image: torch.cat((image, -image), dim=1)), upstream(
        lambda volume, predictor, **options: predictor(volume), watershed, remap=remap,
    ):
        assert cell_segmentation3D(stack, args, kwargs)[1] == [[], []]


def test_cellseg3d_rejects_semantic_index_past_model_outputs():
    args, kwargs = fill_segmentation_args(settings(output_channel=1))
    with upstream(lambda volume, predictor, **options: predictor(volume), Mock()), pytest.raises(
        ValueError, match='valid semantic channel',
    ):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs)


@pytest.mark.parametrize('channel', [None, 0])
def test_cellseg3d_explicit_singleton_matches_original_path(channel):
    model = settings()['model']
    model.weight.data.fill_(2)
    model.bias.data.fill_(1)
    stack = np.arange(60, dtype=np.float32).reshape(2, 1, 5, 6)
    implicit_args, implicit_kwargs = fill_segmentation_args(settings(model=model, normalise=False))
    explicit_args, explicit_kwargs = fill_segmentation_args(settings(model=model, normalise=False, output_channel=channel))
    assert 'output_channel' not in implicit_kwargs and explicit_kwargs['output_channel'] == channel

    def remap(scores):
        assert scores.shape == (1, 1, 2, 5, 6)
        return (scores - 1) / 2

    def watershed(scores, **options):
        np.testing.assert_array_equal(scores, stack[:, 0])
        return np.where(scores >= 30, 7, 0).astype(np.int32)

    segment = Mock(side_effect=watershed)
    with upstream(lambda volume, predictor, **options: predictor(volume), segment, remap=remap):
        expected = cell_segmentation3D(stack, implicit_args, implicit_kwargs)
        actual = cell_segmentation3D(stack, explicit_args, explicit_kwargs)
    assert segment.call_count == 2
    assert segment.call_args_list[0].kwargs == segment.call_args_list[1].kwargs
    assert actual[2] == expected[2] == [[], [6]]
    np.testing.assert_array_equal(actual[0][1][0], expected[0][1][0])
    np.testing.assert_array_equal(actual[1][1][0], expected[1][1][0])
    np.testing.assert_array_equal(actual[1][1][0], np.argwhere(stack[1, 0] >= 30)[:, ::-1])


@pytest.mark.parametrize('shape', [(2, 2, 5, 6), (2, 2, 2, 5, 6), (1, 2, 2, 6, 5)])
def test_cellseg3d_rejects_malformed_semantic_output(shape):
    model = settings()['model']
    args, kwargs = fill_segmentation_args(settings(model=model, output_channel=1))
    segment = Mock()
    remap = Mock()
    with patch.object(model, 'forward', return_value=torch.zeros(shape)), upstream(
        lambda volume, predictor, **options: predictor(volume), segment, remap=remap,
    ), pytest.raises(ValueError, match='valid semantic channel'):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs)
    segment.assert_not_called()
    remap.assert_not_called()


@pytest.mark.parametrize('selection', [{}, {'output_channel': None}])
def test_cellseg3d_requires_selection_for_multi_output_model(selection):
    model = settings()['model']
    args, kwargs = fill_segmentation_args(settings(model=model, **selection))
    segment = Mock()
    with patch.object(model, 'forward', side_effect=lambda image: torch.cat((image, -image), dim=1)), upstream(
        lambda volume, predictor, **options: predictor(volume), segment,
    ), pytest.raises(ValueError, match='one foreground score'):
        cell_segmentation3D(np.ones((2, 1, 5, 6)), args, kwargs)
    segment.assert_not_called()


def test_cellseg3d_restores_selected_semantic_output_to_native_grid():
    stack = np.ones((2, 2, 5, 6), dtype=np.float32)
    stack[:, 1] = 3
    original = stack.copy()
    model = settings()['model']
    args, kwargs = fill_segmentation_args(settings(model=model, input_channels=[1], output_channel=1))
    operations = check_preprocessing_args([dict(method='spatial_resampling', scope='volume', scale=2)],
                                          spatial_shape=(2, 5, 6), segment3D=True)
    working = np.zeros((4, 10, 12), dtype=np.int32)
    working[:, 2:8, 2:10] = 7
    working[3, 5, 5] = 0

    def predict(image):
        assert image.shape == (1, 1, 4, 10, 12)
        np.testing.assert_array_equal(image[0, 0].numpy(), np.full(working.shape, 3))
        return torch.cat((image, 2 * image), dim=1)

    def remap(scores):
        assert scores.shape == (1, 2, 4, 10, 12)
        return (scores - scores.min()) / (scores.max() - scores.min())

    def watershed(scores, **options):
        np.testing.assert_array_equal(scores, np.ones(working.shape))
        return working

    with patch.object(model, 'forward', side_effect=predict), upstream(
        lambda volume, predictor, **options: predictor(volume), watershed, remap=remap,
    ):
        _, masks, labels = cell_segmentation3D(stack, args, kwargs, channel_selection=[1],
                                               preprocessing_args=operations)
    assert labels == [[6], [6]]
    native = working[1::2, 1::2, 1::2]
    for z, (mask,) in enumerate(masks):
        np.testing.assert_array_equal(mask, np.argwhere(native[z] == 7)[:, ::-1])
    np.testing.assert_array_equal(stack, original)
