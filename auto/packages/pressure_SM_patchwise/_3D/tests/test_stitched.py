import contextlib
import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from pressure_SM_patchwise._3D.capture import prepare
from pressure_SM_patchwise._3D.export import export
from pressure_SM_patchwise._3D.group import compile_predictor as compile_group
from pressure_SM_patchwise._3D.stitched import compile_predictor, output_graph, pack_stencil, partition, patch_order
from pressure_SM_patchwise._3D.training import main as train_main
from pressure_SM_pointwise_nn._3D import inference


class StitchedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.centres = np.column_stack((np.arange(11), np.zeros((11, 2)))).astype(float)
        self.owner = np.arange(10)
        self.neighbour = self.owner + 1
        self.graph = csr_matrix((np.abs(np.arange(11)[:, None] - np.arange(11)) == 1).astype(float))
        self.raw = rng.normal(size=(11, 11)).astype(np.float32)
        self.model = dict(x_mean=rng.normal(size=26).astype(np.float32),
                          x_scale=rng.uniform(.5, 2, size=26).astype(np.float32),
                          edge_scale=rng.uniform(.5, 2, size=11).astype(np.float32),
                          y_scale=rng.uniform(.5, 2, size=4).astype(np.float32))
        for weight, bias, shape in (('edge_w', 'edge_b', (14, 3)), ('w1', 'b1', (29, 5)),
                                    ('w2', 'b2', (5, 5)), ('w3', 'b3', (5, 4))):
            self.model[weight] = (rng.normal(size=shape) * .1).astype(np.float32)
            self.model[bias] = (rng.normal(size=shape[1]) * .1).astype(np.float32)

    def test_patch_predictions_match_direct_calculation(self):
        active = np.arange(11) % 2 == 0
        for kind in ('gnn', 'mlp'):
            model = self.model.copy()
            if kind == 'mlp':
                for key in ('edge_w', 'edge_b', 'edge_scale'):
                    model.pop(key)
                model['w1'] = model['w1'][:26]
            for rings in (1, 2, 3, 4):
                for ordering in ('natural', 'shuffled', 'degree'):
                    with self.subTest(kind=kind, rings=rings, ordering=ordering):
                        owner = partition(output_graph(self.graph, rings), patch_order(self.graph, ordering))
                        delta = self.centres - self.centres[owner]
                        norm = np.linalg.norm(delta, axis=1)
                        nonself = norm > 0
                        delta[nonself] /= norm[nonself, None]
                        pair = np.column_stack((self.raw[owner], self.raw, delta, ~nonself)).astype(np.float32)
                        pair = (pair - model['x_mean']) / model['x_scale']
                        if kind == 'gnn':
                            neighbors, weights, directions = pack_stencil(self.graph, self.centres)
                            edges = np.concatenate(((self.raw[neighbors] - self.raw[:, None]) /
                                                    model['edge_scale'], directions), axis=2)
                            messages = np.tanh(edges @ model['edge_w'] + model['edge_b'])
                            context = np.einsum('ne,nec->nc', weights, messages)
                            pair = np.column_stack((pair, context[owner]))
                        hidden = np.tanh(pair @ model['w1'] + model['b1'])
                        hidden = np.tanh(hidden @ model['w2'] + model['b2'])
                        expected = (hidden @ model['w3'] + model['b3']) * model['y_scale']
                        with contextlib.redirect_stdout(io.StringIO()):
                            predict = compile_predictor(model, self.graph, self.centres, ordering, 2, rings)
                        np.testing.assert_allclose(predict(self.raw, active), expected[active],
                                                   rtol=2e-6, atol=2e-7)

    def test_inference_graph_verification_and_quiet_fallback(self):
        initial = np.zeros((11, 49))
        initial[:, 3:6], initial[:, 11] = self.centres, 1.
        array = np.zeros((11, 49))
        array[3, 11] = 2.
        with tempfile.TemporaryDirectory() as directory:
            graph_path = Path(directory) / 'graph.npz'
            np.savez(graph_path, centres=self.centres, native_owner=self.owner,
                     native_neighbour=self.neighbour)
            graph_hash = hashlib.sha256(graph_path.read_bytes()).hexdigest()
            model = dict(self.model, pair_mean=self.model['x_mean'], pair_scale=self.model['x_scale'],
                         mesh_sha256=hashlib.sha256(self.centres.tobytes()).hexdigest(),
                         graph_sha256=graph_hash, pressure_target='ddp', velocity_target='dU',
                         fixed_p=1., fixed_u=1.)
            model_path = Path(directory) / 'model.npz'
            np.savez(model_path, **model)
            config = dict(pointwise_model_file=str(model_path), patch_graph_file=str(graph_path),
                          patch_model='stitched_gnn', patch_quiet_scales=np.ones(5),
                          activity_field='dUStar')
            inference.configure(config)
            with patch.object(inference, 'read_native_faces', return_value=(self.owner, self.neighbour)), \
                    contextlib.redirect_stdout(io.StringIO()) as log:
                inference.init_func(initial)
                result = inference.py_func(array, 1., 0.)
            self.assertTrue(np.isfinite(result).all())
            self.assertIn('[QUIET SKIP] evaluated=1 skipped=10', log.getvalue())
            np.testing.assert_array_equal(result[np.arange(11) != 3, 1:], 0.)
            inference.configure(config)
            with patch.object(inference, 'read_native_faces', return_value=(self.owner[::-1], self.neighbour)):
                with self.assertRaisesRegex(ValueError, 'native mesh'):
                    inference.init_func(initial)

    def test_export_checks_graph_and_preserves_blend(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            graph = path / 'graph.npz'
            np.savez(graph, centres=self.centres, native_owner=self.owner, native_neighbour=self.neighbour)
            graph_hash = hashlib.sha256(graph.read_bytes()).hexdigest()
            fit = dict(self.model, graph_sha256=graph_hash)
            np.savez(path / 'fit.npz', **fit)
            np.savez(path / 'base.npz', mesh_sha256=hashlib.sha256(self.centres.tobytes()).hexdigest(),
                     pressure_target='ddp', velocity_target='dU', fixed_p=.6, fixed_u=.8)
            export(path / 'fit.npz', path / 'base.npz', graph, path / 'out.npz', 'shuffled')
            with np.load(path / 'out.npz') as output:
                np.testing.assert_array_equal(output['pair_mean'], self.model['x_mean'])
                self.assertEqual(float(output['fixed_p']), .6)
                self.assertEqual(str(output['patch_ordering']), 'shuffled')
            with self.assertRaises(FileExistsError):
                export(path / 'fit.npz', path / 'base.npz', graph, path / 'out.npz', 'shuffled')
            fit['graph_sha256'] = 'wrong'
            np.savez(path / 'fit.npz', **fit)
            with self.assertRaisesRegex(ValueError, 'different graph'):
                export(path / 'fit.npz', path / 'base.npz', graph, path / 'wrong.npz', 'shuffled')

    def test_group_predictions_average_all_proposals(self):
        active = np.arange(11) % 2 == 0
        for kind in ('gnn', 'mlp'):
            model = self.model.copy()
            if kind == 'mlp':
                for key in ('edge_w', 'edge_b', 'edge_scale'):
                    model.pop(key)
                model['w1'] = model['w1'][:26]
            neighbors, weights, directions = pack_stencil(self.graph, self.centres)
            expected = []
            for dest in np.flatnonzero(active):
                anchors = np.r_[dest, self.graph.indices[self.graph.indptr[dest]:self.graph.indptr[dest + 1]]]
                delta = self.centres[dest] - self.centres[anchors]
                delta[1:] /= np.linalg.norm(delta[1:], axis=1)[:, None]
                pair = np.column_stack((self.raw[anchors], np.tile(self.raw[dest], (len(anchors), 1)),
                                        delta, anchors == dest)).astype(np.float32)
                pair = (pair - model['x_mean']) / model['x_scale']
                if kind == 'gnn':
                    edge = np.concatenate(((self.raw[neighbors[anchors]] - self.raw[anchors, None]) /
                                           model['edge_scale'], directions[anchors]), axis=2)
                    messages = np.tanh(edge @ model['edge_w'] + model['edge_b'])
                    pair = np.column_stack((pair, np.einsum('ne,nec->nc', weights[anchors], messages)))
                hidden = np.tanh(pair @ model['w1'] + model['b1'])
                hidden = np.tanh(hidden @ model['w2'] + model['b2'])
                expected.append(np.mean((hidden @ model['w3'] + model['b3']) * model['y_scale'], axis=0))
            actual = compile_group(model, self.graph, self.centres, block=2)(self.raw, active)
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7)

    def test_training_capture_to_exported_model(self):
        import json

        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            graph = path / 'graph.npz'
            np.savez(graph, centres=self.centres, native_owner=self.owner, native_neighbour=self.neighbour)
            capture = path / 'stencils.h5'
            with h5py.File(capture, 'w') as data:
                for frame in range(1, 4):
                    sample = data.create_group(f'sample_{frame}')
                    sample['target_ids'] = np.arange(11)
                    sample['support_ids'] = np.arange(11)
                    sample['support_x'] = rng.normal(size=(11, 11))
                    sample['support_y'] = rng.normal(size=(11, 4))
            manifest = path / 'capture.json'
            manifest.write_text(json.dumps(dict(graph_sha256=hashlib.sha256(graph.read_bytes()).hexdigest(),
                                                stencils_sha256=hashlib.sha256(capture.read_bytes()).hexdigest())))
            base = path / 'base.npz'
            np.savez(base, mesh_sha256=hashlib.sha256(self.centres.tobytes()).hexdigest(),
                     pressure_target='ddp', velocity_target='dU', fixed_p=.6, fixed_u=.8)
            for kind in ('stitched_mlp', 'stitched_gnn'):
                fit, output = path / f'{kind}_fit.npz', path / f'{kind}.npz'
                with contextlib.redirect_stdout(io.StringIO()):
                    train_main(['--capture', str(capture), '--manifest', str(manifest), '--graph', str(graph),
                                '--output', str(fit), '--kind', kind, '--first-frame', '1',
                                '--validation-frames', '1', '--patches', '3', '--epochs', '2'])
                    export(fit, base, graph, output, 'shuffled')
                with np.load(output) as saved:
                    fitted = dict(saved, x_mean=saved['pair_mean'], x_scale=saved['pair_scale'])
                    predictor = compile_predictor(fitted, self.graph, self.centres)
                    prediction = predictor(self.raw, np.ones(11, dtype=bool))
                self.assertEqual(prediction.shape, (11, 4))
                self.assertTrue(np.isfinite(prediction).all())

    def test_prepare_full_capture_and_training_only_quiet_scales(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            full = path / 'full.h5'
            expected = []
            with h5py.File(full, 'w') as data:
                data['coordinates'] = self.centres
                data['cell_volumes'] = np.ones(11)
                for frame in range(1, 4):
                    sample = data.create_group(f'sample_{frame}')
                    fields = {}
                    for name, width in (('dUStar', 3), ('dUCorrPrev', 3), ('gradDpPrev', 3),
                                        ('dpPrev', 1), ('ddpPrev', 1), ('ddp', 1), ('ddUCorr', 3)):
                        fields[name] = rng.normal(size=(11, width)) * (100 if frame == 3 else 1)
                        sample[name] = fields[name]
                    if frame < 3:
                        expected.append(np.column_stack((fields['dUStar'] + fields['dUCorrPrev'],
                                                         fields['dpPrev'], fields['ddpPrev'])))
            compact = path / 'compact'
            with patch('pressure_SM_patchwise._3D.capture.read_native_faces',
                       return_value=(self.owner, self.neighbour)), contextlib.redirect_stdout(io.StringIO()):
                prepare(full, path, compact, patches=3)
                train_main(['--capture', str(compact / 'stencils.h5'), '--manifest', str(compact / 'capture.json'),
                            '--graph', str(compact / 'mesh_graph.npz'), '--output', str(path / 'fit.npz'),
                            '--first-frame', '1', '--validation-frames', '1', '--patches', '3', '--epochs', '1'])
            with np.load(path / 'fit.npz') as fit:
                np.testing.assert_allclose(fit['quiet_signal_rms'],
                                           np.sqrt(np.mean(np.concatenate(expected) ** 2, axis=0)))


if __name__ == '__main__':
    unittest.main()