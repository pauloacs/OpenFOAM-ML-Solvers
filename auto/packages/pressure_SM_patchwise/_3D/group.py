import numpy as np

from .stitched import pack_stencil


def compile_predictor(model, graph, centres, block=4096):
    cells = len(centres)
    if block < 1:
        raise ValueError('Inference block size must be positive.')
    features = (len(model['edge_scale']) if 'edge_w' in model
                else (len(model['x_mean']) - 4) // 2)
    pair_width = 2 * features + 4
    channels = model['edge_w'].shape[1] if 'edge_w' in model else 0
    if (features < 1 or model['x_mean'].shape != (pair_width,)
            or model['x_scale'].shape != (pair_width,) or np.any(model['x_scale'] <= 0)
            or model['w1'].shape[0] != pair_width + channels):
        raise ValueError('Incompatible group feature dimensions or scales.')
    if channels:
        if model['edge_w'].shape[0] != features + 3 or np.any(model['edge_scale'] <= 0):
            raise ValueError('Incompatible group edge dimensions or scales.')
        neighbors, weights, directions = pack_stencil(graph, centres)

    def predict(raw, active):
        if raw.shape != (cells, features) or active.shape != (cells,) or active.dtype != np.bool_:
            raise ValueError('Invalid group features or activity mask.')
        query = np.flatnonzero(active)
        result = np.empty((len(query), 4))
        raw = np.asarray(raw, dtype=np.float32)
        for lower in range(0, len(query), block):
            dest = query[lower:lower + block]
            rows = graph[dest]
            counts = np.diff(rows.indptr) + 1
            starts = np.r_[0, counts.cumsum()[:-1]]
            destination = np.repeat(dest, counts)
            anchor = np.empty(len(destination), dtype=np.int32)
            anchor[starts] = dest
            nonself = np.ones(len(anchor), dtype=bool)
            nonself[starts] = False
            anchor[nonself] = rows.indices
            direction = centres[destination] - centres[anchor]
            norm = np.linalg.norm(direction, axis=1)
            if not np.isfinite(norm).all() or np.any(norm[nonself] <= 0):
                raise ValueError('Invalid group cell centres.')
            direction[nonself] /= norm[nonself, None]
            pair = np.column_stack((raw[anchor], raw[destination], direction, ~nonself)).astype(np.float32)
            pair = (pair - model['x_mean']) / model['x_scale']
            if channels:
                unique, inverse = np.unique(anchor, return_inverse=True)
                edge = np.concatenate(((raw[neighbors[unique]] - raw[unique, None]) /
                                       model['edge_scale'], directions[unique]), axis=2)
                messages = np.tanh(edge @ model['edge_w'] + model['edge_b'])
                context = np.einsum('ne,nec->nc', weights[unique], messages)
                pair = np.column_stack((pair, context[inverse]))
            hidden = np.tanh(pair @ model['w1'] + model['b1'])
            hidden = np.tanh(hidden @ model['w2'] + model['b2'])
            proposals = (hidden @ model['w3'] + model['b3']) * model['y_scale']
            result[lower:lower + len(dest)] = np.add.reduceat(proposals, starts, axis=0) / counts[:, None]
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite group prediction.')
        return result

    return predict