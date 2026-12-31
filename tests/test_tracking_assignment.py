from itertools import product

import numpy as np
import pytest
import tifffile

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.tracking.assignment import assignment_geometry, assignment_pairs


@pytest.mark.parametrize('shape', list(product(range(5), repeat=2)))
def test_exact_against_independent_enumeration(shape):
    n, m = shape
    rng = np.random.default_rng(n * 7 + m)
    for _ in range(10):
        cost = rng.integers(0, 9, size=shape) / 8
        allowed = rng.random(shape) > .3
        chosen = assignment_pairs(cost, allowed, .25)
        objective = lambda links: sum(cost[i,j] for i,j in links) + .25 * (n + m - 2*len(links))
        alternatives = []
        for choices in product(range(-1, m), repeat=n):
            links = [(i,j) for i,j in enumerate(choices) if j >= 0]
            if len({j for _,j in links}) == len(links) and all(allowed[i,j] for i,j in links):
                alternatives.append(objective(links))
        assert objective(chosen) == min(alternatives)
        assert all(cost[i,j] < .5 for i,j in chosen)
        assert chosen == assignment_pairs(cost, allowed, .25)


def test_independent_lateral_axial_and_full_limits():
    before = [[0, 0, 0]]
    after = [[1, 2, 1], [1, 0, 0], [1.01, 0, 0], [0, 3, 0]]
    lateral, good = assignment_geometry(before, after, (2., .5), 2.3, 3., 3., 3.)
    np.testing.assert_array_equal(good, [[False, True, False, True]])
    assert lateral[0,3] == 1.5


def test_saved_geometry_empty_observation_and_no_forced_link(tmp_path):
    labels = np.zeros((4, 1, 12, 14), np.uint16)
    labels[0, 0, 2:5, 2:5] = 8
    labels[1, 0, 2:5, 8:11] = 8
    labels[3, 0, 2:5, 8:11] = 8
    source = tmp_path / 'input.ome.tif'
    tifffile.imwrite(source, labels, ome=True, photometric='minisblack', metadata={'axes':'TZYX'})
    results = tmp_path / 'results'
    args = dict(method='assignment', max_lateral_displacement=10., max_axial_displacement=0.,
                unmatched_cost=.25, distance_units='px', z_th_units='planes')
    experiment = cellSegTrack(source, str(results), tracking_args=args)
    experiment.import_segmentation(labels, axes='TZYX')
    original = source.read_bytes()
    metadata = (results/'metadata.json').read_bytes()
    experiment.track()
    output = np.stack([np.load(results/f'{t}.npy') for t in range(4)])
    np.testing.assert_array_equal(output > 0, labels > 0)
    assert len(set(output[output>0])) == 3
    assert source.read_bytes() == original
    assert (results/'metadata.json').read_bytes() == metadata
    cellSegTrack(source, str(results)).load()
