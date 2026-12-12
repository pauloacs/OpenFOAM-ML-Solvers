import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from pressure_SM_pointwise_nn._3D.smoothing import build_smoother

from .stitched import output_graph, pack_stencil, partition, patch_order


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def positions(support, ids):
    index = np.searchsorted(support, ids)
    if np.any(index >= len(support)) or np.any(support[index] != ids):
        raise ValueError('Stencil capture is missing a required patch or message neighbor.')
    return index


def graph_from_file(path):
    with np.load(path) as data:
        centres = data['centres'].copy()
        owner, neighbour = data['native_owner'].copy(), data['native_neighbour'].copy()
    graph, _ = build_smoother(centres, owner, neighbour, 'inverse_distance')
    return centres, graph


def capture_batches(data, names, centres, graph, owner, packed, patches, seed, batch_size):
    cells = len(centres)
    order = np.argsort(owner, kind='stable')
    offsets = np.r_[0, np.cumsum(np.bincount(owner, minlength=cells))]
    neighbors, weights, directions = packed
    batches = []
    for name in names:
        sample = data[name]
        support = sample['support_ids'][:]
        raw = sample['support_x'][:].astype(np.float32)
        targets = sample['support_y'][:].astype(np.float32)
        if (support.ndim != 1 or np.any(np.diff(support) <= 0)
                or raw.shape != (len(support), 11) or targets.shape != (len(support), 4)
                or not np.isfinite(raw).all() or not np.isfinite(targets).all()):
            raise ValueError(f'{name}: invalid compact stencil capture.')
        ids = sample['target_ids'][:]
        if (ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= cells)
                or len(np.unique(ids)) != len(ids)):
            raise ValueError(f'{name}: invalid target cell indices.')
        candidates = ids[owner[ids] == ids]
        if len(candidates) < patches:
            raise ValueError(f'{name}: only {len(candidates)} patch anchors available; need {patches}.')
        rng = np.random.default_rng(seed + int(name.split('_')[1]))
        selected = rng.choice(candidates, patches, replace=False)
        for start in range(0, len(selected), batch_size):
            anchors = selected[start:start + batch_size]
            sizes = offsets[anchors + 1] - offsets[anchors]
            starts = np.r_[0, sizes.cumsum()[:-1]]
            indices = np.repeat(offsets[anchors] - starts, sizes) + np.arange(sizes.sum())
            dest = order[indices]
            inverse = np.repeat(np.arange(len(anchors)), sizes)
            a = raw[positions(support, anchors)]
            b = raw[positions(support, dest)]
            neighbor_x = raw[positions(support, neighbors[anchors])]
            delta = centres[dest] - centres[anchors[inverse]]
            norm = np.linalg.norm(delta, axis=1)
            nonself = dest != anchors[inverse]
            if np.any(norm[nonself] <= 0):
                raise ValueError('Coincident patch cell centres.')
            delta[nonself] /= norm[nonself, None]
            pair = np.column_stack((a[inverse], b, delta, ~nonself)).astype(np.float32)
            edge = np.concatenate((neighbor_x - a[:, None], directions[anchors]), axis=2)
            batches.append((pair, edge, weights[anchors], inverse, targets[positions(support, dest)]))
    return batches


def forward(batch, params):
    pair, edge, weight, inverse, _ = batch
    if 'edge_w' in params:
        messages = np.tanh(edge @ params['edge_w'] + params['edge_b'])
        context = np.einsum('ne,nec->nc', weight, messages)
        inputs = np.column_stack((pair, context[inverse]))
    else:
        messages, inputs = None, pair
    first = np.tanh(inputs @ params['w1'] + params['b1'])
    second = np.tanh(first @ params['w2'] + params['b2'])
    return second @ params['w3'] + params['b3'], (inputs, messages, first, second)


def gradient(batch, params):
    pair, edge, weight, inverse, target = batch
    prediction, (inputs, messages, first, second) = forward(batch, params)
    error = 2 * (prediction - target) / target.size
    dsecond = (error @ params['w3'].T) * (1 - second ** 2)
    dfirst = (dsecond @ params['w2'].T) * (1 - first ** 2)
    result = dict(w3=second.T @ error, b3=error.sum(axis=0), w2=first.T @ dsecond,
                  b2=dsecond.sum(axis=0), w1=inputs.T @ dfirst, b1=dfirst.sum(axis=0))
    if messages is not None:
        dcontext = np.zeros((len(edge), messages.shape[-1]), dtype=np.float32)
        np.add.at(dcontext, inverse, (dfirst @ params['w1'].T)[:, pair.shape[1]:])
        dmessage = (dcontext[:, None] * weight[..., None] * (1 - messages ** 2)).reshape(-1, messages.shape[-1])
        result['edge_w'] = edge.reshape(-1, edge.shape[-1]).T @ dmessage
        result['edge_b'] = dmessage.sum(axis=0)
    return result


def train(train_batches, validation_batches, kind, width, channels, epochs, seed):
    if not train_batches or not validation_batches or min(width, epochs) < 1:
        raise ValueError('Training and validation batches, positive width and epochs are required.')
    if kind not in ('stitched_mlp', 'stitched_gnn') or (kind == 'stitched_gnn' and channels < 1):
        raise ValueError('Invalid stitched architecture.')
    pair = np.concatenate([batch[0] for batch in train_batches])
    target = np.concatenate([batch[4] for batch in train_batches])
    mean, scale = pair.mean(axis=0), pair.std(axis=0)
    scale[scale < 1e-14] = 1.
    y_scale = np.sqrt(np.mean(target ** 2, axis=0))
    if not np.isfinite(y_scale).all() or np.any(y_scale < 1e-14):
        raise ValueError('Degenerate training targets.')
    edge_scale = np.sqrt((scale[:11] ** 2 + scale[11:22] ** 2) / 2)

    def normalized(batches):
        result = []
        for pair, edge, weight, inverse, target in batches:
            edge = edge.copy()
            edge[..., :11] /= edge_scale
            result.append((((pair - mean) / scale).astype(np.float32), edge, weight, inverse,
                           (target / y_scale).astype(np.float32)))
        return result

    train_batches, validation_batches = normalized(train_batches), normalized(validation_batches)
    rng = np.random.default_rng(seed)
    params = {}
    layers = [('w1', 'b1', 26 + (channels if kind == 'stitched_gnn' else 0), width),
              ('w2', 'b2', width, width), ('w3', 'b3', width, 4)]
    if kind == 'stitched_gnn':
        layers.insert(0, ('edge_w', 'edge_b', 14, channels))
    for weight, bias, incoming, outgoing in layers:
        bound = np.sqrt(6 / (incoming + outgoing))
        params[weight] = rng.uniform(-bound, bound, (incoming, outgoing)).astype(np.float32)
        params[bias] = np.zeros(outgoing, dtype=np.float32)
    momentum = {key: np.zeros_like(value) for key, value in params.items()}
    variance = {key: np.zeros_like(value) for key, value in params.items()}
    best_loss, best, best_epoch, step = np.inf, None, 0, 0
    for epoch in range(1, epochs + 1):
        for index in rng.permutation(len(train_batches)):
            grads = gradient(train_batches[index], params)
            step += 1
            rate = .001 * np.sqrt(1 - .999 ** step) / (1 - .9 ** step)
            for key, grad in grads.items():
                momentum[key] = .9 * momentum[key] + .1 * grad
                variance[key] = .999 * variance[key] + .001 * grad ** 2
                params[key] -= rate * momentum[key] / (np.sqrt(variance[key]) + 1e-8)
        squared, count = 0., 0
        for batch in validation_batches:
            error = forward(batch, params)[0] - batch[4]
            squared += float(np.sum(error ** 2))
            count += error.size
        loss = squared / count
        if not np.isfinite(loss):
            raise ValueError(f'Nonfinite validation loss in epoch {epoch}.')
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best = {key: value.copy() for key, value in params.items()}
        print(f'{kind} epoch={epoch} validation={loss:.6g}', flush=True)
    best.update(x_mean=mean, x_scale=scale, y_scale=y_scale)
    if kind == 'stitched_gnn':
        best['edge_scale'] = edge_scale
    return best, best_epoch, best_loss


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train stitched models from a compact stencil capture.')
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kind', choices=('stitched_mlp', 'stitched_gnn'), default='stitched_gnn')
    parser.add_argument('--ordering', choices=('natural', 'shuffled', 'seed7', 'seed23', 'degree'),
                        default='shuffled')
    parser.add_argument('--radius', type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument('--patches', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--first-frame', type=int, default=6)
    parser.add_argument('--validation-frames', type=int, default=10)
    parser.add_argument('--width', type=int, default=8)
    parser.add_argument('--channels', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--seed', type=int, default=1284)
    args = parser.parse_args(argv)
    if min(args.patches, args.batch_size, args.validation_frames) < 1:
        raise ValueError('Patch count, batch size and validation frames must be positive.')
    manifest = json.loads(args.manifest.read_text())
    graph_hash = digest(args.graph)
    capture_hash = digest(args.capture)
    if manifest.get('graph_sha256') != graph_hash or manifest.get('stencils_sha256') != capture_hash:
        raise ValueError('Capture manifest does not match the capture and graph.')
    if (manifest.get('patch_ordering', args.ordering) != args.ordering
            or manifest.get('patch_output_rings', args.radius) != args.radius):
        raise ValueError('Capture patch ordering or radius differs from training.')
    centres, graph = graph_from_file(args.graph)
    owner = partition(output_graph(graph, args.radius), patch_order(graph, args.ordering))
    packed = pack_stencil(graph, centres)
    with h5py.File(args.capture) as data:
        names = sorted((name for name in data if name.startswith('sample_')
                        and int(name.split('_')[1]) >= args.first_frame),
                       key=lambda name: int(name.split('_')[1]))
        if len(names) <= args.validation_frames:
            raise ValueError('Not enough capture frames for training and validation.')
        split = len(names) - args.validation_frames
        training = capture_batches(data, names[:split], centres, graph, owner, packed,
                                   args.patches, args.seed, args.batch_size)
        validation = capture_batches(data, names[split:], centres, graph, owner, packed,
                                     args.patches, args.seed, args.batch_size)
        quiet_scales = None
        if all('quiet_signal_sum_squares' in data[name].attrs and 'quiet_signal_count' in data[name].attrs
               for name in names[:split]):
            sums = sum((data[name].attrs['quiet_signal_sum_squares'] for name in names[:split]), np.zeros(5))
            count = sum(int(data[name].attrs['quiet_signal_count']) for name in names[:split])
            if count > 0:
                scales = np.sqrt(sums / count)
                if scales.shape == (5,) and np.isfinite(scales).all() and np.all(scales > 1e-14):
                    quiet_scales = scales
    model, epoch, loss = train(training, validation, args.kind, args.width, args.channels,
                               args.epochs, args.seed)
    model.update(graph_sha256=graph_hash, patch_ordering=args.ordering,
                 patch_output_rings=args.radius, capture_sha256=capture_hash)
    if quiet_scales is not None:
        model['quiet_signal_rms'] = quiet_scales
    with args.output.open('xb') as stream:
        np.savez(stream, **model)
    print(f'[PATCH TRAIN] best_epoch={epoch} validation={loss:.6g} '
          f'training_frames={len(names[:split])} validation_frames={len(names[split:])}', flush=True)


if __name__ == '__main__':
    main()