import numpy as np
from scipy.sparse import coo_matrix


def read_native_faces(case_dir):
    """Return internal-face owner/neighbour cell indices from constant/polyMesh."""
    from pathlib import Path

    from foamlib import FoamFile

    mesh = Path(case_dir) / 'constant/polyMesh'
    neighbour = np.asarray(FoamFile(mesh / 'neighbour')[None], dtype=np.int64)
    owner = np.asarray(FoamFile(mesh / 'owner')[None], dtype=np.int64)[:len(neighbour)]
    return owner, neighbour


def build_smoother(coordinates, owner, neighbour, weighting='inverse_distance'):
    coordinates = np.asarray(coordinates, dtype=np.float64)
    owner = np.asarray(owner)
    neighbour = np.asarray(neighbour)
    if (coordinates.ndim != 2 or coordinates.shape[1] != 3
            or not len(coordinates) or not np.isfinite(coordinates).all()
            or owner.ndim != 1 or owner.shape != neighbour.shape or not len(owner)
            or not np.issubdtype(owner.dtype, np.integer)
            or not np.issubdtype(neighbour.dtype, np.integer)
            or min(owner.min(), neighbour.min()) < 0
            or max(owner.max(), neighbour.max()) >= len(coordinates)
            or np.any(owner == neighbour)):
        raise ValueError('Invalid native mesh graph.')
    lengths = np.linalg.norm(coordinates[owner] - coordinates[neighbour], axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError('Invalid native face distances.')
    if weighting not in ('inverse_distance', 'uniform'):
        raise ValueError(f'Unknown smoother weighting: {weighting}')
    weights = 1.0 / lengths if weighting == 'inverse_distance' else np.ones_like(lengths)
    matrix = coo_matrix((np.tile(weights, 2),
                         (np.r_[owner, neighbour], np.r_[neighbour, owner])),
                        shape=(len(coordinates), len(coordinates))).tocsr()
    degree = np.asarray(matrix.sum(axis=1)).reshape(-1)
    if not np.isfinite(degree).all() or np.any(degree <= 0):
        raise ValueError('Mesh contains cells without internal neighbours.')
    return matrix, degree


def neighbour_average(values, matrix, degree):
    values = np.asarray(values, dtype=np.float64)
    degree = np.asarray(degree, dtype=np.float64).reshape(-1)
    if (values.ndim != 2 or not len(values) or values.shape[0] != len(degree)
            or matrix.shape != (len(values), len(values))
            or not np.isfinite(values).all() or np.any(degree <= 0)):
        raise ValueError('Invalid neighbour average inputs.')
    averaged = (matrix @ values) / degree[:, None]
    if not np.isfinite(averaged).all():
        raise ValueError('Nonfinite neighbour average.')
    return averaged


def extra_passes(values, alpha, matrix, degree, passes, field):
    """Apply passes - 1 smoothing passes; the caller applies the final one."""
    values = np.asarray(values, dtype=np.float64)
    if not isinstance(passes, int) or passes < 1:
        raise ValueError('Smoothing pass count must be a positive integer.')
    divisor = degree.reshape((-1,) + (1,) * (values.ndim - 1))
    for step in range(1, passes):
        neighbour = (matrix @ values) / divisor
        values = (1 - alpha) * values + alpha * neighbour
        probe = ','.join(f'{value:.17g}' for value in np.atleast_1d(neighbour[0]))
        print(f'[{field} SMOOTH PASS] index={step} neighbour={probe}', flush=True)
    return values


def smooth_correction(values, volumes, alpha, matrix, degree):
    """Blend toward the neighbour mean and remove the volume-weighted mean."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    volumes = np.asarray(volumes, dtype=np.float64).reshape(-1)
    degree = np.asarray(degree, dtype=np.float64).reshape(-1)
    if (not len(values) or values.shape != volumes.shape or values.shape != degree.shape
            or matrix.shape != (len(values), len(values))
            or not np.isfinite(values).all() or not np.isfinite(volumes).all()
            or np.any(volumes <= 0) or not np.isfinite(degree).all()
            or np.any(degree <= 0) or not np.isfinite(alpha) or not 0 <= alpha <= 1):
        raise ValueError('Invalid pressure smoothing inputs.')
    neighbour_mean = (matrix @ values) / degree
    if alpha == 0:
        return values.copy(), neighbour_mean, 0.0
    result = (1 - alpha) * values + alpha * neighbour_mean
    gauge = float(np.average(result, weights=volumes))
    result -= gauge
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite smoothed pressure correction.')
    return result, neighbour_mean, gauge
