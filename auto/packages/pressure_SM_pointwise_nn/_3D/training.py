import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .network import network

SEED = 1284


def read_frame(data, name, volumes):
    """Return features [dUStar, dUCorrPrev, gradDpPrev, dpPrev, ddpPrev] and [ddp, total dU]."""
    group = data[name]
    if 'cell_indices' not in group:
        raise ValueError(f'{name} was not captured with smSampleCellCount.')
    p = group['ddp'][:].reshape(-1) - float(group.attrs['ddpVolumeMean'])
    x = np.column_stack((group['dUStar'][:], group['dUCorrPrev'][:], group['gradDpPrev'][:],
                         group['dpPrev'][:], group['ddpPrev'][:]))
    velocity = (group['ddUCorr'][:] + (x[:, :3] + x[:, 3:6]) if 'ddUCorr' in group
                else group['dU'][:])
    y = np.column_stack((p, velocity))
    if x.shape != (len(group['cell_indices']), 11) or y.shape != (len(x), 4):
        raise ValueError(f'Unexpected field shape in {name}.')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f'Nonfinite values in {name}.')
    return x, y


def sample_names(data, first_frame):
    frames = sorted(int(name.split('_')[1]) for name in data if name.startswith('sample_'))
    return [f'sample_{frame}' for frame in frames if frame >= first_frame]


def read_samples(data, names, draws, seed=SEED, return_lengths=False):
    volumes = data['cell_volumes'][:].reshape(-1)
    if not np.isfinite(volumes).all() or np.any(volumes <= 0):
        raise ValueError('Invalid cell volumes.')
    features, targets, lengths = [], [], []
    for name in names:
        x, y = read_frame(data, name, volumes)
        rng = np.random.default_rng(seed + int(name.split('_')[1]))
        indices = rng.choice(len(x), min(draws, len(x)), replace=False)
        features.append(x[indices])
        targets.append(y[indices])
        lengths.append(len(indices))
    result = np.concatenate(features), np.concatenate(targets)
    return (*result, lengths) if return_lengths else result


def train_model(train_x, train_y, valid_x, valid_y, test_x, test_y, width=32, depth=2,
                label='pointwise', epochs=40, activation='tanh'):
    from sklearn.neural_network import MLPRegressor

    if width < 1 or depth < 1 or epochs < 1:
        raise ValueError('Width, depth and epochs must be positive.')
    x_mean, x_scale = train_x.mean(axis=0), train_x.std(axis=0)
    y_scale = np.sqrt(np.mean(train_y ** 2, axis=0))
    if np.any(x_scale < 1e-14) or np.any(y_scale < 1e-14):
        raise ValueError(f'Degenerate training features or targets in {label}.')
    train_x, valid_x, test_x = ((v - x_mean) / x_scale for v in (train_x, valid_x, test_x))
    train_y, valid_y, test_y = (v / y_scale for v in (train_y, valid_y, test_y))
    model = MLPRegressor(hidden_layer_sizes=(width,) * depth, activation=activation,
                         solver='adam', learning_rate_init=0.001, batch_size=1024,
                         random_state=SEED, max_iter=1)
    best_loss, best_weights, best_epoch = np.inf, None, 0
    for epoch in range(1, epochs + 1):
        model.partial_fit(train_x, train_y)
        loss = float(np.mean((model.predict(valid_x) - valid_y) ** 2))
        if not np.isfinite(loss):
            raise ValueError(f'Nonfinite validation loss in {label}.')
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_weights = ([w.copy() for w in model.coefs_], [b.copy() for b in model.intercepts_])
        print(f'{label} epoch={epoch} validation={loss:.6g}', flush=True)
    model.coefs_, model.intercepts_ = best_weights
    prediction = model.predict(test_x)
    baseline = np.mean(test_y ** 2, axis=0)
    if not np.isfinite(baseline).all() or np.any(baseline <= 0):
        raise ValueError(f'Degenerate holdout targets in {label}.')
    arrays = dict(x_mean=x_mean, x_scale=x_scale, y_scale=y_scale)
    if activation != 'tanh':
        arrays['activation'] = activation
    for index, (weights, bias) in enumerate(zip(model.coefs_, model.intercepts_), 1):
        arrays[f'w{index}'] = weights
        arrays[f'b{index}'] = bias
    np.testing.assert_allclose(network(test_x[:128], {**arrays, 'y_scale': np.ones_like(y_scale)}),
                               prediction[:128], rtol=1e-10, atol=1e-10)
    return arrays, best_epoch, np.mean((prediction - test_y) ** 2, axis=0) / baseline


def fit_weights(arrays, x, y):
    """Least-squares pressure and velocity blend weights on held-out data, clipped to [0, 1]."""
    prediction = network((x - arrays['x_mean']) / arrays['x_scale'], arrays)
    p_delta = prediction[:, 0]
    u_delta = prediction[:, 1:] - x[:, :3] - x[:, 3:6]
    target_u_delta = y[:, 1:] - x[:, :3] - x[:, 3:6]
    p_denom, u_denom = float(np.sum(p_delta ** 2)), float(np.sum(u_delta ** 2))
    if not np.isfinite([p_denom, u_denom]).all() or min(p_denom, u_denom) <= 0:
        raise ValueError('Degenerate validation blend denominator.')
    return (float(np.clip(np.sum(y[:, 0] * p_delta) / p_denom, 0, 1)),
            float(np.clip(np.sum(target_u_delta * u_delta) / u_denom, 0, 1)))


def fit_model(x, y, fit_end, val_end, mesh_hash, width=32, depth=2, label='pointwise'):
    arrays, epoch, ratios = train_model(x[:fit_end], y[:fit_end], x[fit_end:val_end],
                                        y[fit_end:val_end], x[val_end:], y[val_end:],
                                        width, depth, label)
    fixed_p, fixed_u = fit_weights(arrays, x[fit_end:val_end], y[fit_end:val_end])
    model = dict(arrays, mesh_sha256=mesh_hash, input_indices=np.arange(11),
                 pressure_target='ddp', velocity_target='dU', fixed_p=fixed_p, fixed_u=fixed_u)
    return model, epoch, ratios


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train the pointwise NN from sampled data.h5 captures.')
    parser.add_argument('--data_dir', type=Path, default=Path('ML_data'))
    parser.add_argument('--data-file', type=Path)
    parser.add_argument('--output', type=Path, default=Path('model.npz'))
    parser.add_argument('--first-frame', type=int, default=6)
    parser.add_argument('--validation-frames', type=int, default=10)
    parser.add_argument('--diagnostic-frames', type=int, default=10)
    parser.add_argument('--draws', type=int, default=2048)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--depth', type=int, default=2)
    args, _ = parser.parse_known_args(argv)
    with h5py.File(args.data_file or args.data_dir / 'data.h5', 'r') as data:
        names = sample_names(data, args.first_frame)
        held_out = args.validation_frames + args.diagnostic_frames
        if args.validation_frames < 1 or args.diagnostic_frames < 1 or len(names) <= held_out:
            raise ValueError(f'Need more than {held_out} sampled frames; found {len(names)}.')
        mesh_hash = hashlib.sha256(np.ascontiguousarray(
            data['coordinates'][:], dtype=np.float64).tobytes()).hexdigest()
        x, y, lengths = read_samples(data, names, args.draws, return_lengths=True)
    fit_frames = len(names) - held_out
    fit_end = sum(lengths[:fit_frames])
    val_end = fit_end + sum(lengths[fit_frames:fit_frames + args.validation_frames])
    model, epoch, ratios = fit_model(x, y, fit_end, val_end, mesh_hash, args.width, args.depth)
    np.savez(args.output, **model)
    args.output.with_suffix('.json').write_text(json.dumps(dict(
        training_samples=names[:len(names) - held_out],
        validation_samples=names[len(names) - held_out:len(names) - args.diagnostic_frames],
        diagnostic_samples=names[len(names) - args.diagnostic_frames:],
        draws_per_frame=args.draws, hidden_layers=[args.width] * args.depth, epoch=epoch,
        holdout_mse_ratio_vs_zero=ratios.tolist(), fixed_p=model['fixed_p'],
        fixed_u=model['fixed_u'], mesh_sha256=mesh_hash), indent=2) + '\n')
    print(f"[POINTWISE NN] training complete; best epoch={epoch}; "
          f"fixed_p={model['fixed_p']:.6g} fixed_u={model['fixed_u']:.6g}", flush=True)
