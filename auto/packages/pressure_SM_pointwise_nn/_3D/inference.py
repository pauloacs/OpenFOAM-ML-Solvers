import hashlib
from pathlib import Path

import numpy as np

from .activity import velocity_activity_mask
from .network import network, prediction_to_correction, reconstruct_total_dU, select_inputs
from .smoothing import (build_smoother, extra_passes, neighbour_average, read_native_faces,
                        smooth_correction)


_state = {}


def configure(config):
    _state.clear()
    _state['config'] = dict(config)


def _vector(values):
    return ','.join(f'{value:.17g}' for value in values)


def _load_model(path):
    with np.load(path) as archive:
        return {key: archive[key].copy() for key in archive.files}


def _settings(config, model):
    s = dict(
        pressure_alpha=float(config.get('pressure_smooth_alpha', .5)),
        pressure_passes=int(config.get('pressure_smooth_passes', 1)),
        velocity_alpha=float(config.get('velocity_smooth_alpha', 1.)),
        velocity_passes=int(config.get('velocity_smooth_passes', 1)),
        weighting=config.get('smooth_weighting', 'inverse_distance'),
        activity=str(config.get('activity_field', '')),
        heads=str(config.get('activity_heads', 'pu')),
        transform=str(config.get('activity_velocity_transform', '')),
        rings=config.get('activity_rings', 4),
    )
    s['thresholds'] = tuple(map(float, config.get('activity_thresholds', (.25, 1.))))
    weight_p = config.get('blend_pressure_weight')
    weight_u = config.get('blend_velocity_weight')
    s['weight_p'] = float(model['fixed_p'] if weight_p is None else weight_p)
    s['weight_u'] = float(model['fixed_u'] if weight_u is None else weight_u)
    if not all(np.isfinite([s['weight_p'], s['weight_u'], s['pressure_alpha'], s['velocity_alpha']])):
        raise ValueError('Blend and smoothing factors must be finite.')
    if not 0 <= s['pressure_alpha'] <= 1 or not 0 <= s['velocity_alpha'] <= 1:
        raise ValueError('Smoothing factors must be in [0, 1].')
    if min(s['pressure_passes'], s['velocity_passes']) < 1:
        raise ValueError('Smoothing pass counts must be positive.')
    if s['pressure_passes'] > 1 and s['pressure_alpha'] == 0:
        raise ValueError('Extra pressure passes require positive smoothing.')
    if s['velocity_passes'] > 1 and s['velocity_alpha'] == 0:
        raise ValueError('Extra velocity passes require positive smoothing.')
    if s['transform'] not in ('', 'square', 'sqrt'):
        raise ValueError("activity_velocity_transform must be '', 'square' or 'sqrt'.")
    if s['activity']:
        low, high = s['thresholds']
        if (s['activity'] not in ('dU', 'dUStar') or s['heads'] not in ('p', 'u', 'pu')
                or not 0 <= low < high < np.inf
                or not isinstance(s['rings'], (int, np.integer)) or not 0 <= s['rings'] <= 8
                or s['velocity_alpha'] == 0 or s['velocity_passes'] != 1):
            raise ValueError('Invalid spatial activity configuration.')
        if s['transform'] and 'u' not in s['heads']:
            raise ValueError('Activity velocity transforms require a velocity gate.')
    elif s['transform']:
        raise ValueError('Activity velocity transforms require an activity field.')
    return s


def init_func(initial, *args):
    from mpi4py import MPI
    if MPI.COMM_WORLD.Get_size() != 1:
        raise NotImplementedError('Pointwise NN smoothing requires a serial OpenFOAM case.')
    config = _state['config']
    model = _load_model(Path(config.get('pointwise_model_file', 'model.npz')))
    coordinates = np.ascontiguousarray(initial[:, 3:6], dtype=np.float64)
    digest = hashlib.sha256(coordinates.tobytes()).hexdigest()
    if digest != str(model['mesh_sha256']):
        raise ValueError('Pointwise NN mesh differs from training.')
    volumes = np.asarray(initial[:, 11], dtype=np.float64).copy()
    if not np.isfinite(volumes).all() or np.any(volumes <= 0):
        raise ValueError('Invalid cell volumes.')
    s = _settings(config, model)
    owner, neighbour = read_native_faces(Path.cwd())
    matrix, degree = build_smoother(coordinates, owner, neighbour, s['weighting'])
    _state.update(model=model, volumes=volumes, settings=s, edges=(owner, neighbour),
                  matrix=matrix, degree=degree)
    _configure_patch_predictor(config, model, coordinates, owner, neighbour)
    print(f"[SMOOTH INIT] alpha={s['pressure_alpha']:.17g} cells={len(degree)} mesh={digest}", flush=True)
    print('[DP SMOOTH INIT] target=dp_sm', flush=True)
    print(f"[SMOOTH WEIGHTING] {s['weighting']}", flush=True)
    if s['velocity_alpha']:
        print(f"[DU SMOOTH INIT] target=dU alpha={s['velocity_alpha']:.17g}", flush=True)
    return 0


def reload_weights():
    config = _state['config']
    model = _load_model(Path(config.get('pointwise_model_file', 'model.npz')))
    if str(model['mesh_sha256']) != str(_state['model']['mesh_sha256']):
        raise ValueError('Reloaded pointwise NN was trained on a different mesh.')
    _configure_patch_predictor(config, model, _state['coordinates'], *_state['edges'])
    _state['model'] = model
    _state['settings'] = _settings(config, model)


def _configure_patch_predictor(config, model, coordinates, owner, neighbour):
    _state['coordinates'] = coordinates
    kind = config.get('patch_model', '')
    if not kind:
        _state.pop('patch_predictor', None)
        _state.pop('patch_quiet_scales', None)
        return
    if kind not in ('stitched_mlp', 'stitched_gnn', 'group_mlp', 'group_gnn'):
        raise ValueError(f'Unknown patch model: {kind}')
    if (str(model.get('pressure_target')) != 'ddp' or str(model.get('velocity_target')) != 'dU'
            or ('edge_w' in model) != kind.endswith('_gnn')):
        raise ValueError('Patch model must have matching ddp/dU decoder weights.')
    scales = config.get('patch_quiet_scales', model.get('quiet_signal_rms'))
    if scales is None:
        _state.pop('patch_quiet_scales', None)
    else:
        scales = np.asarray(scales, dtype=np.float64)
        threshold = float(config.get('patch_quiet_threshold', .1))
        if (scales.shape != (5,) or not np.isfinite(scales).all() or np.any(scales <= 0)
                or not np.isfinite(threshold) or threshold <= 0
                or config.get('activity_field', '') != 'dUStar'):
            raise ValueError('Quiet routing requires five positive scales and the dUStar activity gate.')
        _state['patch_quiet_scales'] = scales
        _state['patch_quiet_threshold'] = threshold
    graph_path = Path(config.get('patch_graph_file', 'mesh_graph.npz'))
    with graph_path.open('rb') as stream:
        graph_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if graph_hash != str(model['graph_sha256']):
        raise ValueError('Patch graph differs from training.')
    with np.load(graph_path) as graph:
        if (not np.array_equal(graph['centres'], coordinates)
                or not np.array_equal(graph['native_owner'], owner)
                or not np.array_equal(graph['native_neighbour'], neighbour)):
            raise ValueError('Patch graph differs from the native mesh.')
    patch_graph, _ = build_smoother(coordinates, owner, neighbour, 'inverse_distance')
    fitted = dict(model, x_mean=model['pair_mean'], x_scale=model['pair_scale'])
    if kind.startswith('stitched_'):
        from pressure_SM_patchwise._3D.stitched import compile_predictor
        radius = np.asarray(model.get('patch_output_rings', 1))
        if radius.ndim or not np.issubdtype(radius.dtype, np.integer):
            raise ValueError('Invalid stitched patch radius.')
        _state['patch_predictor'] = compile_predictor(
            fitted, patch_graph, coordinates, ordering=str(model.get('patch_ordering', 'shuffled')),
            output_rings=int(radius))
    else:
        from pressure_SM_patchwise._3D.group import compile_predictor
        _state['patch_predictor'] = compile_predictor(fitted, patch_graph, coordinates)


def _spatial_weights(raw, alpha_p, alpha_u):
    s, matrix, degree = _state['settings'], _state['matrix'], _state['degree']
    smoothed = (1 - s['velocity_alpha']) * raw + s['velocity_alpha'] * (
        (matrix @ raw) / degree[:, None])
    low, high = s['thresholds']
    ratio, core, mask = velocity_activity_mask(
        raw, smoothed, _state['volumes'], *_state['edges'], low, high, s['rings'])
    print(f'[ACTIVITY BLEND] ratio={ratio[0]:.17g} core={core[0]:.17g} mask={mask[0]:.17g} '
          f'mean={np.mean(mask):.17g} zero={np.mean(mask == 0):.17g}', flush=True)
    velocity_mask = mask
    if s['transform'] == 'sqrt':
        velocity_mask = np.sqrt(mask)
        print(f'[ACTIVITY VELOCITY SQRT] mean={np.mean(velocity_mask):.17g}', flush=True)
    elif s['transform'] == 'square':
        velocity_mask = np.square(mask)
        print(f'[ACTIVITY VELOCITY SQUARE] mean={np.mean(velocity_mask):.17g}', flush=True)
    return (alpha_p * mask if 'p' in s['heads'] else alpha_p,
            alpha_u * velocity_mask if 'u' in s['heads'] else alpha_u)


def _smooth_pressure(direct, previous, weights):
    s, volumes = _state['settings'], _state['volumes']
    matrix, degree = _state['matrix'], _state['degree']
    last_input = extra_passes(direct, s['pressure_alpha'], matrix, degree, s['pressure_passes'], 'DP')
    smoothed, neighbour, gauge = smooth_correction(
        last_input, volumes, s['pressure_alpha'], matrix, degree)
    correction = weights * (smoothed - previous)
    correction_gauge = float(np.average(correction, weights=volumes))
    if s['activity'] and 'p' in s['heads']:
        mean_weight = np.average(weights, weights=volumes)
        # Centre the correction without changing pressure outside the mask.
        offset = (correction_gauge / mean_weight) * weights if mean_weight else np.zeros_like(weights)
        correction -= offset
        correction_gauge = offset[0]
    else:
        correction -= correction_gauge
    print(f"[DP SMOOTH PROBE] alpha={s['pressure_alpha']:.17g} raw={direct[0]:.17g} "
          f'neighbour={neighbour[0]:.17g} gauge={gauge:.17g} '
          f'smoothed={smoothed[0]:.17g} previous={previous[0]:.17g} '
          f'weight={weights[0]:.17g} correctionGauge={correction_gauge:.17g} '
          f'result={correction[0]:.17g}', flush=True)
    return correction


def _smooth_velocity(direct, previous, weights, u_star):
    s, matrix, degree = _state['settings'], _state['matrix'], _state['degree']
    alpha = s['velocity_alpha']
    last_input = extra_passes(direct, alpha, matrix, degree, s['velocity_passes'], 'DU')
    neighbour = neighbour_average(last_input, matrix, degree)
    smoothed = (1 - alpha) * last_input + alpha * neighbour
    result = u_star + previous + weights[:, None] * (smoothed - u_star - previous)
    print(f'[DU SMOOTH PROBE] raw={_vector(direct[0])} neighbour={_vector(neighbour[0])} '
          f'uStar={_vector(u_star[0])} uPrev={_vector(previous[0])} result={_vector(result[0])}',
          flush=True)
    return result


def py_func(array, velocity_scale, simulation_time):
    if 'model' not in _state:
        raise ValueError('Pointwise NN is not initialized.')
    model, volumes, s = _state['model'], _state['volumes'], _state['settings']
    raw = np.column_stack((array[:, 11:14], array[:, 16:19], array[:, 22:25],
                           array[:, 10], array[:, 9]))
    if 'patch_predictor' in _state:
        x = raw
        quiet = np.zeros(len(raw), dtype=bool)
        if 'patch_quiet_scales' in _state:
            signal = np.column_stack((array[:, 11:14] + array[:, 16:19], array[:, 10], array[:, 9]))
            quiet = np.max(np.abs(signal) / _state['patch_quiet_scales'], axis=1) < _state['patch_quiet_threshold']
        active = ~quiet
        prediction = np.zeros((len(raw), 4))
        prediction[:, 1:] = raw[:, :3] + raw[:, 3:6]
        if active.any():
            prediction[active] = _state['patch_predictor'](raw, active)
        print(f'[QUIET SKIP] evaluated={active.sum()} skipped={quiet.sum()}', flush=True)
    else:
        x = (select_inputs(raw, model) - model['x_mean']) / model['x_scale']
        prediction = network(x, model)
    velocity_target = str(model.get('velocity_target', 'dUCorr'))
    previous = np.column_stack((array[:, 10], array[:, 16:19]))
    previous[:, 0] -= np.average(previous[:, 0], weights=volumes)
    u_star = array[:, 11:14]
    previous_increment = None
    if velocity_target == 'ddU':
        dd_u_star = array[:, 3:6]
        previous_increment = u_star - dd_u_star + previous[:, 1:]
        print(f'[DDU HISTORY] ddUStar={_vector(dd_u_star[0])} dUPrev={_vector(previous_increment[0])}',
              flush=True)
    direct = prediction_to_correction(prediction, model, u_star, previous[:, 0], previous_increment)
    raw_pressure = direct[0, 0]
    direct_gauge = np.average(direct[:, 0], weights=volumes)
    direct[:, 0] -= direct_gauge
    delta = direct - previous
    total_du = None
    if s['activity'] or s['velocity_alpha']:
        total_du = (u_star + direct[:, 1:] if velocity_target == 'dUCorr'
                    else reconstruct_total_dU(prediction[:, 1:], velocity_target, previous_increment))
    alpha_p = np.full(len(array), s['weight_p'])
    alpha_u = np.full(len(array), s['weight_u'])
    if s['activity']:
        alpha_p, alpha_u = _spatial_weights(total_du if s['activity'] == 'dU' else u_star,
                                            alpha_p, alpha_u)
        if 'patch_predictor' in _state:
            alpha_p[quiet] = 0.
            alpha_u[quiet] = 0.
    result = np.empty((len(array), 4))
    pressure = alpha_p * delta[:, 0]
    gauge = np.average(pressure, weights=volumes)
    result[:, 0] = pressure - gauge
    result[:, 1:] = u_star + (previous[:, 1:] + alpha_u[:, None] * delta[:, 1:])
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite blended prediction.')
    probe_input = np.r_[np.clip(x[0], -6, 6), np.clip(delta[0] / model['y_scale'], -6, 6)]
    print(f'[BLEND NN] mode=fixed pMin={alpha_p.min():.17g} pMax={alpha_p.max():.17g} '
          f'uMin={alpha_u.min():.17g} uMax={alpha_u.max():.17g}', flush=True)
    print(f'[BLEND PROBE] rawX={_vector(x[0])} x={_vector(probe_input)} '
          f'alphaP={alpha_p[0]:.17g} alphaU={alpha_u[0]:.17g} deltaP={delta[0, 0]:.17g} '
          f'gauge={gauge:.17g} pressure={result[0, 0]:.17g} rawP={raw_pressure:.17g} '
          f'directGauge={direct_gauge:.17g} previousP={previous[0, 0]:.17g} '
          f'uStar={_vector(u_star[0])} uPrev={_vector(previous[0, 1:])} '
          f'deltaU={_vector(delta[0, 1:])} uResult={_vector(result[0, 1:])}', flush=True)
    result[:, 0] = _smooth_pressure(direct[:, 0], previous[:, 0], alpha_p)
    if s['velocity_alpha']:
        result[:, 1:] = _smooth_velocity(total_du, previous[:, 1:], alpha_u, u_star)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite smoothed prediction.')
    return result
