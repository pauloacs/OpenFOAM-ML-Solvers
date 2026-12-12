import numpy as np


def output_graph(graph, rings):
    if rings not in (1, 2, 3, 4):
        raise ValueError('Stitched patch radius must be between 1 and 4.')
    if rings == 1:
        return graph.astype(bool).tocsr()
    closed = graph.astype(bool).tocsr()
    closed.setdiag(True)
    reach = closed
    for _ in range(rings - 1):
        reach = reach @ closed
    reach.setdiag(False)
    reach.eliminate_zeros()
    reach.sort_indices()
    return reach


def patch_order(graph, ordering):
    cells = graph.shape[0]
    if ordering == 'natural':
        return np.arange(cells, dtype=np.int32)
    if ordering in ('shuffled', 'seed7', 'seed23'):
        seed = {'shuffled': 20261211, 'seed7': 7, 'seed23': 23}[ordering]
        return np.random.default_rng(seed).permutation(cells)
    if ordering == 'degree':
        rng = np.random.default_rng(20261211)
        return np.lexsort((rng.random(cells), -np.diff(graph.indptr)))
    raise ValueError(f'Unknown patch ordering: {ordering}')


def partition(graph, order):
    cells = graph.shape[0]
    if (graph.shape != (cells, cells) or len(order) != cells
            or not np.array_equal(np.sort(order), np.arange(cells))):
        raise ValueError('Patch ordering must be a permutation of the graph cells.')
    owner = np.full(cells, -1, dtype=np.int32)
    for cell in order:
        if owner[cell] >= 0:
            continue
        neighbors = graph.indices[graph.indptr[cell]:graph.indptr[cell + 1]]
        owner[cell] = cell
        owner[neighbors[owner[neighbors] < 0]] = cell
    if np.any(owner < 0) or np.any(owner[owner] != owner):
        raise ValueError('Patch partition did not cover every cell exactly once.')
    return owner


def pack_stencil(graph, centres):
    counts = np.diff(graph.indptr)
    if len(counts) != len(centres) or not len(counts) or np.any(counts <= 0):
        raise ValueError('Expected at least one face neighbor per cell.')
    degree = int(counts.max())
    ids = np.arange(len(centres), dtype=np.int32)
    rows = np.repeat(ids, counts)
    cols = np.arange(len(rows)) - np.repeat(graph.indptr[:-1], counts)
    neighbors = np.repeat(ids[:, None], degree, axis=1)
    neighbors[rows, cols] = graph.indices
    direction = centres[graph.indices] - centres[rows]
    distance = np.linalg.norm(direction, axis=1)
    if not np.isfinite(distance).all() or np.any(distance <= 0):
        raise ValueError('Invalid neighboring cell centres.')
    offsets = np.zeros((len(centres), degree, 3), dtype=np.float32)
    offsets[rows, cols] = direction / distance[:, None]
    weights = np.zeros(neighbors.shape, dtype=np.float32)
    weights[rows, cols] = graph.data
    if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights.sum(axis=1) <= 0):
        raise ValueError('Invalid stencil weights.')
    weights /= weights.sum(axis=1, keepdims=True)
    return neighbors, weights, offsets


def compile_predictor(model, graph, centres, ordering='shuffled', block=4096, output_rings=1):
    cells = len(centres)
    if block < 1:
        raise ValueError('Inference block size must be positive.')
    owner = partition(output_graph(graph, output_rings), patch_order(graph, ordering))
    anchors = np.flatnonzero(owner == np.arange(cells))
    anchor_index = np.full(cells, -1, dtype=np.int32)
    anchor_index[anchors] = np.arange(len(anchors))
    direction = centres - centres[owner]
    norm = np.linalg.norm(direction, axis=1)
    is_neighbor = owner != np.arange(cells)
    if not np.isfinite(norm).all() or np.any(norm[is_neighbor] <= 0):
        raise ValueError('Patch contains coincident cell centres.')
    direction[is_neighbor] /= norm[is_neighbor, None]
    direction[~is_neighbor] = 0
    geometry = np.column_stack((direction, ~is_neighbor)).astype(np.float32)
    w = model['w1']
    features = (len(model['edge_scale']) if 'edge_w' in model
                else (len(model['x_mean']) - 4) // 2)
    pair_width = 2 * features + geometry.shape[1]
    channels = model['edge_w'].shape[1] if 'edge_w' in model else 0
    if (features < 1 or w.shape[0] != pair_width + channels
            or model['x_mean'].shape != (pair_width,) or model['x_scale'].shape != (pair_width,)
            or np.any(model['x_scale'] <= 0)):
        raise ValueError('Incompatible stitched feature dimensions or scales.')
    if channels:
        edge_w = model['edge_w']
        if edge_w.shape[0] != features + 3 or np.any(model['edge_scale'] <= 0):
            raise ValueError('Incompatible stitched edge dimensions or scales.')
        neighbors, weights, edge_direction = pack_stencil(graph, centres)
        neighbors, weights, edge_direction = neighbors[anchors], weights[anchors], edge_direction[anchors]
        edge_projection = edge_w[:features] / model['edge_scale'][:, None]
        edge_geometry = edge_direction @ edge_w[features:] + model['edge_b']
    projection = w[:pair_width] / model['x_scale'][:, None]
    bias = model['b1'] - model['x_mean'] @ projection
    width = w.shape[1]
    print(f'[PATCH PARTITION] ordering={ordering} cells={cells} patches={len(anchors)} '
          f'max_patch={np.bincount(owner, minlength=cells).max()}', flush=True)

    def predict(raw, active):
        if raw.shape != (cells, features) or active.shape != (cells,) or active.dtype != np.bool_:
            raise ValueError('Invalid stitched GNN features or activity mask.')
        query = np.flatnonzero(active)
        if not len(query):
            raise ValueError('Stitched inference requires at least one active destination.')
        selected = np.unique(anchor_index[owner[query]])
        raw = np.asarray(raw, dtype=np.float32)
        node = raw @ edge_projection if channels else None
        anchor_proj = np.empty((cells, width), dtype=np.float32)
        for lower in range(0, len(selected), block):
            rows = selected[lower:lower + block]
            anchor = anchors[rows]
            anchor_proj[anchor] = raw[anchor] @ projection[:features]
            if channels:
                messages = np.tanh(node[neighbors[rows]] - node[anchor, None] + edge_geometry[rows])
                context = np.einsum('ne,nec->nc', weights[rows], messages)
                anchor_proj[anchor] += context @ w[pair_width:]
        dest_proj = raw @ projection[features:2 * features]
        result = np.empty((len(query), 4))
        for lower in range(0, len(query), block):
            ids = query[lower:lower + block]
            hidden = geometry[ids] @ projection[2 * features:]
            hidden += anchor_proj[owner[ids]]
            hidden += dest_proj[ids]
            hidden = np.tanh(hidden + bias)
            hidden = np.tanh(hidden @ model['w2'] + model['b2'])
            result[lower:lower + len(ids)] = (hidden @ model['w3'] + model['b3']) * model['y_scale']
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite stitched GNN prediction.')
        return result

    return predict