import numpy as np


def velocity_activity_mask(raw, smoothed, volumes, owner, neighbour,
                           low=0.25, high=1.0, rings=4, decay=0.65):
    raw = np.asarray(raw, dtype=np.float64)
    smoothed = np.asarray(smoothed, dtype=np.float64)
    volumes = np.asarray(volumes, dtype=np.float64)
    owner = np.asarray(owner)
    neighbour = np.asarray(neighbour)
    count = len(volumes) if volumes.ndim == 1 else 0
    if (not count or raw.shape != (count, 3) or smoothed.shape != raw.shape
            or not np.isfinite(raw).all() or not np.isfinite(smoothed).all()
            or not np.isfinite(volumes).all() or np.any(volumes <= 0)):
        raise ValueError('Activity fields and volumes must be finite and match the mesh.')
    if (owner.ndim != 1 or owner.shape != neighbour.shape
            or not np.issubdtype(owner.dtype, np.integer)
            or not np.issubdtype(neighbour.dtype, np.integer)
            or np.any(owner < 0) or np.any(neighbour < 0)
            or np.any(owner >= count) or np.any(neighbour >= count)):
        raise ValueError('Invalid native-face connectivity for activity mask.')
    if (not np.isfinite(low) or not np.isfinite(high) or not 0 <= low < high
            or not isinstance(rings, (int, np.integer)) or isinstance(rings, (bool, np.bool_))
            or rings < 0 or not np.isfinite(decay) or not 0 <= decay <= 1):
        raise ValueError('Invalid activity thresholds, ring count or decay.')
    magnitude = np.linalg.norm(smoothed, axis=1)
    scale = np.sqrt(np.average(magnitude ** 2, weights=volumes))
    if not np.isfinite(scale):
        raise ValueError('Nonfinite velocity activity scale.')
    ratio = magnitude / scale if scale else np.zeros_like(magnitude)
    ratio[~np.any(raw != 0, axis=1)] = 0.
    ramp = np.clip((ratio - low) / (high - low), 0., 1.)
    core = ramp * ramp * (3. - 2. * ramp)
    mask = core.copy()
    for _ring in range(rings):
        expanded = mask.copy()
        np.maximum.at(expanded, owner, decay * mask[neighbour])
        np.maximum.at(expanded, neighbour, decay * mask[owner])
        mask = expanded
    return ratio, core, mask
