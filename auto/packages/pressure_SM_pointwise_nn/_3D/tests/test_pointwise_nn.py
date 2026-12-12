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

from pressure_SM_pointwise_nn._3D import inference, training
from pressure_SM_pointwise_nn._3D.network import network, prediction_to_correction
from pressure_SM_pointwise_nn._3D.smoothing import build_smoother, smooth_correction


def chain_mesh(count=12):
    centres = np.column_stack((np.arange(count, dtype=float), np.zeros(count), np.zeros(count)))
    owner = np.arange(count - 1)
    return centres, owner, owner + 1


def random_model(rng, centres, **extra):
    hidden = 6
    return dict(x_mean=np.zeros(11), x_scale=np.ones(11), y_scale=np.ones(4) * .5,
                w1=rng.normal(size=(11, hidden)), b1=rng.normal(size=hidden),
                w2=rng.normal(size=(hidden, 4)), b2=rng.normal(size=4),
                mesh_sha256=hashlib.sha256(np.ascontiguousarray(centres).tobytes()).hexdigest(),
                input_indices=np.arange(11), pressure_target='ddp', velocity_target='dU',
                fixed_p=.6, fixed_u=.8, **extra)


class SmoothingTests(unittest.TestCase):
    def test_correction_is_volume_centred_and_alpha_zero_is_identity(self):
        centres, owner, neighbour = chain_mesh()
        matrix, degree = build_smoother(centres, owner, neighbour)
        values = np.random.default_rng(1).normal(size=len(centres))
        volumes = np.linspace(1, 2, len(centres))
        smoothed, _, _ = smooth_correction(values, volumes, .5, matrix, degree)
        self.assertAlmostEqual(float(np.average(smoothed, weights=volumes)), 0, places=12)
        same, _, gauge = smooth_correction(values, volumes, 0., matrix, degree)
        np.testing.assert_array_equal(same, values)
        self.assertEqual(gauge, 0.)

    def test_invalid_graph_is_rejected(self):
        centres, owner, neighbour = chain_mesh(4)
        with self.assertRaises(ValueError):
            build_smoother(centres, owner, neighbour + 10)
        with self.assertRaises(ValueError):
            build_smoother(centres, owner, owner)


class NetworkTests(unittest.TestCase):
    def test_total_velocity_target_removes_predictor_increment(self):
        model = dict(pressure_target='ddp', velocity_target='dU')
        prediction = np.array([[1., 2., 3., 4.]])
        direct = prediction_to_correction(prediction, model, np.array([[1., 1., 1.]]), np.array([.5]))
        np.testing.assert_array_equal(direct, [[1.5, 1., 2., 3.]])

    def test_missing_layers_are_rejected(self):
        with self.assertRaises(ValueError):
            network(np.zeros((1, 2)), dict(w1=np.zeros((2, 2)), b1=np.zeros(2), y_scale=1.))


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.centres, self.owner, self.neighbour = chain_mesh()
        count = len(self.centres)
        self.initial = np.zeros((count, 49))
        self.initial[:, 3:6], self.initial[:, 11] = self.centres, np.linspace(1, 2, count)
        self.array = self.rng.normal(size=(count, 49))
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.previous_directory = os.getcwd()
        os.chdir(self.directory.name)
        self.addCleanup(os.chdir, self.previous_directory)

    def run_inference(self, config, **model_extra):
        np.savez('model.npz', **random_model(self.rng, self.centres, **model_extra))
        inference.configure(config)
        with patch.object(inference, 'read_native_faces', return_value=(self.owner, self.neighbour)), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            inference.init_func(self.initial)
            result = inference.py_func(self.array.copy(), 1., 0.)
        return result, log.getvalue()

    def test_output_shape_and_pressure_gauge(self):
        result, log = self.run_inference({})
        self.assertEqual(result.shape, (len(self.centres), 4))
        self.assertTrue(np.isfinite(result).all())
        self.assertAlmostEqual(float(np.average(result[:, 0], weights=self.initial[:, 11])), 0, places=12)
        self.assertNotIn('[ACTIVITY BLEND]', log)

    def test_activity_gate_logs_and_changes_result(self):
        plain, _ = self.run_inference({})
        gated, log = self.run_inference({'activity_field': 'dUStar'})
        self.assertIn('[ACTIVITY BLEND]', log)
        self.assertFalse(np.array_equal(plain, gated))

    def test_mesh_mismatch_and_invalid_options_are_rejected(self):
        np.savez('model.npz', **random_model(self.rng, self.centres + 1))
        inference.configure({})
        with patch.object(inference, 'read_native_faces', return_value=(self.owner, self.neighbour)):
            with self.assertRaisesRegex(ValueError, 'mesh differs'):
                inference.init_func(self.initial)
        for config in ({'activity_field': 'bad'}, {'activity_velocity_transform': 'square'},
                       {'activity_field': 'dUStar', 'velocity_smooth_alpha': 0.},
                       {'pressure_smooth_alpha': 2.}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.run_inference(config)


class TrainingTests(unittest.TestCase):
    def write_capture(self, path, frames=8, cells=300, velocity_dataset='ddUCorr'):
        rng = np.random.default_rng(5)
        with h5py.File(path, 'w') as data:
            data['coordinates'] = rng.normal(size=(cells, 3))
            data['cell_volumes'] = np.ones(cells)
            for frame in range(1, frames + 1):
                group = data.create_group(f'sample_{frame}')
                group['cell_indices'] = np.arange(cells)
                group.attrs['ddpVolumeMean'] = 0.
                for name, width in (('ddp', 1), ('dUStar', 3), ('dUCorrPrev', 3), ('gradDpPrev', 3),
                                    ('dpPrev', 1), ('ddpPrev', 1), (velocity_dataset, 3)):
                    group[name] = rng.normal(size=(cells, width))

    def test_total_velocity_target_and_frame_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.h5'
            self.write_capture(path)
            with h5py.File(path, 'r') as data:
                names = training.sample_names(data, 3)
                self.assertEqual(names, [f'sample_{i}' for i in range(3, 9)])
                x, y = training.read_frame(data, 'sample_3', np.ones(300))
                np.testing.assert_allclose(
                    y[:, 1:], data['sample_3/ddUCorr'][:] + x[:, :3] + x[:, 3:6])

    def test_total_dU_dataset_is_used_when_ddUCorr_is_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.h5'
            self.write_capture(path, velocity_dataset='dU')
            with h5py.File(path, 'r') as data:
                _, y = training.read_frame(data, 'sample_3', np.ones(300))
                np.testing.assert_array_equal(y[:, 1:], data['sample_3/dU'][:])

    def test_main_writes_model_usable_by_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path, output = Path(directory) / 'data.h5', Path(directory) / 'model.npz'
            self.write_capture(path)
            with contextlib.redirect_stdout(io.StringIO()):
                training.main(['--data-file', str(path), '--output', str(output), '--first-frame', '1',
                               '--validation-frames', '2', '--diagnostic-frames', '2', '--draws', '200',
                               '--width', '4'])
            with np.load(output) as model:
                self.assertEqual(str(model['velocity_target']), 'dU')
                self.assertTrue(0 <= float(model['fixed_p']) <= 1 and 0 <= float(model['fixed_u']) <= 1)
                self.assertEqual(model['w1'].shape, (11, 4))
            self.assertTrue(output.with_suffix('.json').is_file())

    def test_too_few_frames_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.h5'
            self.write_capture(path, frames=4)
            with self.assertRaisesRegex(ValueError, 'Need more than'):
                training.main(['--data-file', str(path), '--output', str(Path(directory) / 'm.npz'),
                               '--first-frame', '1', '--validation-frames', '2', '--diagnostic-frames', '2'])

    def test_frame_split_uses_actual_sample_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.h5'
            self.write_capture(path, frames=6, cells=3)
            with h5py.File(path, 'r') as data:
                names = training.sample_names(data, 1)
                x, _, lengths = training.read_samples(data, names, draws=4,
                                                      return_lengths=True)
            self.assertEqual(lengths, [3] * 6)
            fit_end = sum(lengths[:2])
            val_end = fit_end + sum(lengths[2:4])
            self.assertEqual((fit_end, val_end, len(x)), (6, 12, 18))


if __name__ == '__main__':
    unittest.main()
