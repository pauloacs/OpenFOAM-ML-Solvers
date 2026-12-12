import argparse
import hashlib
from pathlib import Path

import numpy as np


def export(fit_path, base_path, graph_path, output_path, ordering, radius=1):
    with np.load(fit_path) as archive:
        fit = {key: archive[key].copy() for key in archive.files}
    with np.load(base_path) as archive:
        base = {key: archive[key].copy() for key in archive.files}
    with graph_path.open('rb') as stream:
        graph_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if str(fit['graph_sha256']) != graph_hash:
        raise ValueError('Patch fit was trained on a different graph.')
    with np.load(graph_path) as graph:
        coordinates = np.ascontiguousarray(graph['centres'], dtype=np.float64)
    if str(base['mesh_sha256']) != hashlib.sha256(coordinates.tobytes()).hexdigest():
        raise ValueError('Base model was trained on a different mesh.')
    if str(base['pressure_target']) != 'ddp' or str(base['velocity_target']) != 'dU':
        raise ValueError('Base model must predict ddp and total dU.')
    if ordering not in ('natural', 'shuffled', 'seed7', 'seed23', 'degree') or radius not in (1, 2, 3, 4):
        raise ValueError('Invalid patch ordering or output radius.')
    if 'patch_output_rings' in fit and int(fit['patch_output_rings']) != radius:
        raise ValueError('Requested output radius differs from the patch fit.')
    if 'patch_ordering' in fit and str(fit['patch_ordering']) != ordering:
        raise ValueError('Requested ordering differs from the patch fit.')
    pair_mean = fit['pair_mean'] if 'pair_mean' in fit else fit['x_mean']
    pair_scale = fit['pair_scale'] if 'pair_scale' in fit else fit['x_scale']
    if (pair_mean.shape != (26,) or pair_scale.shape != (26,)
            or not np.isfinite(pair_mean).all() or not np.isfinite(pair_scale).all()
            or np.any(pair_scale <= 0)):
        raise ValueError('Only the tested 11-input patch features are supported.')
    if str(fit.get('activation', 'tanh')) != 'tanh':
        raise ValueError('Patch decoders require tanh hidden layers.')
    channels = fit['edge_w'].shape[1] if 'edge_w' in fit else 0
    width = fit['w1'].shape[1]
    shapes = {'w1': (26 + channels, width), 'b1': (width,), 'w2': (width, width),
              'b2': (width,), 'w3': (width, 4), 'b3': (4,), 'y_scale': (4,)}
    if channels:
        shapes.update(edge_w=(14, channels), edge_b=(channels,), edge_scale=(11,))
    if (width < 1 or any(key not in fit or fit[key].shape != shape or not np.isfinite(fit[key]).all()
                         for key, shape in shapes.items())
            or np.any(fit['y_scale'] <= 0)
            or (channels and np.any(fit['edge_scale'] <= 0))):
        raise ValueError('Invalid patch decoder weights or scales.')
    result = {key: base[key] for key in ('mesh_sha256', 'pressure_target', 'velocity_target',
                                         'fixed_p', 'fixed_u')}
    result.update({key: value for key, value in fit.items()
                   if key.startswith(('w', 'b', 'edge_')) or key == 'y_scale'})
    result.update(pair_mean=pair_mean, pair_scale=pair_scale, graph_sha256=graph_hash,
                  patch_ordering=ordering, patch_output_rings=radius)
    if 'quiet_signal_rms' in fit:
        result['quiet_signal_rms'] = fit['quiet_signal_rms']
    with output_path.open('xb') as stream:
        np.savez(stream, **result)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare a stitched fit for the AUTO solver.')
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ordering', choices=('natural', 'shuffled', 'seed7', 'seed23', 'degree'),
                        required=True)
    parser.add_argument('--radius', type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args(argv)
    export(args.fit, args.base, args.graph, args.output, args.ordering, args.radius)


if __name__ == '__main__':
    main()