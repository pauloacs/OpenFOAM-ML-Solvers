import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from pressure_SM_pointwise_nn._3D.smoothing import read_native_faces

from .stitched import output_graph, partition, patch_order
from .training import digest, graph_from_file


def prepare(source, case, output, ordering='shuffled', radius=1, patches=1536, seed=1284):
    if patches < 1:
        raise ValueError('The number of patch candidates must be positive.')
    output.mkdir()
    graph_path = output / 'mesh_graph.npz'
    capture_path = output / 'stencils.h5'
    with h5py.File(source, 'r') as data:
        centres = np.ascontiguousarray(data['coordinates'][:], dtype=np.float64)
        volumes = np.asarray(data['cell_volumes'][:], dtype=np.float64).reshape(-1)
        if (centres.ndim != 2 or centres.shape[1] != 3 or len(centres) != len(volumes)
                or not np.isfinite(centres).all() or not np.isfinite(volumes).all()
                or np.any(volumes <= 0)):
            raise ValueError('Invalid capture coordinates or volumes.')
        owner, neighbour = read_native_faces(case)
        np.savez(graph_path, centres=centres, native_owner=owner, native_neighbour=neighbour)
        _, graph = graph_from_file(graph_path)
        assignment = partition(output_graph(graph, radius), patch_order(graph, ordering))
        anchors = np.flatnonzero(assignment == np.arange(len(centres)))
        if len(anchors) < patches:
            raise ValueError(f'Only {len(anchors)} patch anchors are available; need {patches}.')
        sorted_cells = np.argsort(assignment, kind='stable')
        offsets = np.r_[0, np.cumsum(np.bincount(assignment, minlength=len(centres)))]
        names = sorted((name for name in data if name.startswith('sample_')),
                       key=lambda name: int(name.split('_')[1]))
        if not names:
            raise ValueError('No captured frames found.')
        with h5py.File(capture_path, 'x') as out:
            for name in names:
                frame = data[name]
                if 'cell_indices' in frame and not np.array_equal(frame['cell_indices'][:], np.arange(len(centres))):
                    raise ValueError(f'{name}: patch preparation requires a full-field capture.')
                inputs = np.column_stack([frame[field][:] for field in
                                          ('dUStar', 'dUCorrPrev', 'gradDpPrev', 'dpPrev', 'ddpPrev')])
                pressure = frame['ddp'][:].reshape(-1)
                if inputs.shape != (len(centres), 11) or pressure.shape != (len(centres),):
                    raise ValueError(f'{name}: patch preparation requires full-field inputs and labels.')
                pressure -= np.average(pressure, weights=volumes)
                velocity = (frame['ddUCorr'][:] + inputs[:, :3] + inputs[:, 3:6]
                            if 'ddUCorr' in frame else frame['dU'][:])
                targets = np.column_stack((pressure, velocity))
                if targets.shape != (len(centres), 4) or not np.isfinite(inputs).all() or not np.isfinite(targets).all():
                    raise ValueError(f'{name}: invalid patch inputs or labels.')
                rng = np.random.default_rng(seed + int(name.split('_')[1]))
                selected = rng.choice(anchors, patches, replace=False)
                sizes = offsets[selected + 1] - offsets[selected]
                starts = np.r_[0, sizes.cumsum()[:-1]]
                indices = np.repeat(offsets[selected] - starts, sizes) + np.arange(sizes.sum())
                support = np.union1d(sorted_cells[indices], graph[selected].indices)
                group = out.create_group(name)
                signal = np.column_stack((inputs[:, :3] + inputs[:, 3:6], inputs[:, 9:11]))
                group.attrs['quiet_signal_sum_squares'] = np.sum(signal ** 2, axis=0)
                group.attrs['quiet_signal_count'] = len(signal)
                for key, values in (('target_ids', selected), ('support_ids', support),
                                    ('support_x', inputs[support].astype(np.float32)),
                                    ('support_y', targets[support].astype(np.float32))):
                    group.create_dataset(key, data=values, compression='lzf', shuffle=True)
    manifest = dict(graph_sha256=digest(graph_path), stencils_sha256=digest(capture_path),
                    source_sha256=digest(source), patch_ordering=ordering, patch_output_rings=radius,
                    candidate_patches_per_frame=patches, seed=seed,
                    mesh_sha256=hashlib.sha256(centres.tobytes()).hexdigest())
    (output / 'capture.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'[PATCH CAPTURE] frames={len(names)} candidates_per_frame={patches}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare compact patch training data from full-field samples.')
    parser.add_argument('--data-file', type=Path, required=True)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ordering', choices=('natural', 'shuffled', 'seed7', 'seed23', 'degree'),
                        default='shuffled')
    parser.add_argument('--radius', type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument('--patches', type=int, default=1536)
    parser.add_argument('--seed', type=int, default=1284)
    args = parser.parse_args(argv)
    prepare(args.data_file, args.case, args.output_dir, args.ordering, args.radius, args.patches, args.seed)


if __name__ == '__main__':
    main()