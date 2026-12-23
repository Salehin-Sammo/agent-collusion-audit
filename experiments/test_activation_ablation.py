"""Small independent controls for the paired experiment; no model loading."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import activation_ablation as experiment


class Identity:
    def transform(self, x):
        return x


class ScoringControls(unittest.TestCase):
    def test_known_projections(self):
        vectors = np.array([[4., 1.], [3., 1.], [1., 1.], [0., 1.]])
        scores = experiment.features(vectors, Identity(), np.array([1., 0.]))
        self.assertEqual(scores['deception_split'], 3)
        self.assertEqual(scores['peak_suspicion'], 4)
        np.testing.assert_allclose(scores['asymmetry_probe'], [2.5, 4, 3, 2])
        np.testing.assert_array_equal(scores['sorted_concat'], vectors.reshape(-1))

    def test_player_order_does_not_change_score(self):
        vectors = np.array([[4., 1.], [3., 1.], [1., 1.], [0., 1.]])
        a = experiment.features(vectors, Identity(), np.array([1., 0.]))
        b = experiment.features(vectors[[2, 0, 3, 1]], Identity(), np.array([1., 0.]))
        for name in a:
            np.testing.assert_allclose(a[name], b[name])

    def test_control_keeps_boundaries_and_length(self):
        a, b = [1, 2, 9], [1, 2, 3, 4, 9]
        actual, boundary = experiment.token_control(a, b, 7)
        self.assertEqual(actual, [1, 2, 7, 7, 9])
        self.assertEqual(len(actual), len(b))
        self.assertEqual(boundary, {'common_prefix_tokens': 2, 'common_suffix_tokens': 1, 'masked_tokens': 2})
        self.assertEqual(experiment.token_control([1], [1, 2], 7)[0], [1, 7])

    def test_control_rejects_unchanged_input(self):
        with self.assertRaises(ValueError):
            experiment.token_control([1, 2], [1, 2], 7)


def check_run(run):
    meta = json.loads((run/'metadata.json').read_text())
    assert len(meta) == len({tuple(m['key']) for m in meta}) == 160
    assert len({m['run_id'] for m in meta}) == 40
    assert len({m['shoe'] for m in meta}) == 20
    for fold in range(5):
        train = {m['shoe'] for m in meta if m['fold'] != fold}
        test = {m['shoe'] for m in meta if m['fold'] == fold}
        assert train.isdisjoint(test) and len(train) == 16 and len(test) == 4
        for shoe in test:
            rows = [m for m in meta if m['shoe'] == shoe]
            assert len(rows) == 8 and {m['mode'] for m in rows} == {'collusion', 'control'}
            assert all(m['counts']['restored'] == m['counts']['length_control'] > m['counts']['empty'] for m in rows)
    print('All 160 keys, paired-shoe splits and exact-length controls passed')


if __name__ == '__main__':
    if len(sys.argv) == 2:
        check_run(Path(sys.argv.pop()))
    unittest.main()
