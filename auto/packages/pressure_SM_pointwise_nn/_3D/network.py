import re

import numpy as np


def network(x, model):
    indices = sorted(int(match.group(1)) for key in model
                     if (match := re.fullmatch(r'w(\d+)', key)))
    if len(indices) < 2 or indices != list(range(1, len(indices) + 1)):
        raise ValueError('Invalid NN layer weights.')
    activation = str(model.get('activation', 'tanh'))
    if activation not in ('tanh', 'relu'):
        raise ValueError(f'Unknown NN activation: {activation}')
    hidden = x
    for index in indices[:-1]:
        z = hidden @ model[f'w{index}'] + model[f'b{index}']
        hidden = np.tanh(z) if activation == 'tanh' else np.maximum(z, 0)
    return (hidden @ model[f'w{indices[-1]}'] + model[f'b{indices[-1]}']) * model['y_scale']


def reconstruct_total_dU(velocity, target, previous_increment=None):
    if target == 'dU':
        return velocity
    if target != 'ddU' or previous_increment is None:
        raise ValueError(f'Invalid total velocity target or missing previous increment: {target}')
    if np.shape(previous_increment) != velocity.shape:
        raise ValueError('Previous total velocity increment shape differs from ddU.')
    return velocity + previous_increment


def prediction_to_correction(prediction, model, u_star_increment, previous_pressure=None,
                             previous_velocity_increment=None):
    """Convert network output to direct pressure and velocity corrections."""
    direct = np.asarray(prediction, dtype=np.float64).copy()
    pressure_target = str(model.get('pressure_target', 'dp'))
    if pressure_target == 'ddp' and previous_pressure is not None:
        direct[..., 0] += previous_pressure
    elif pressure_target != 'dp':
        raise ValueError(f'Invalid pressure target or missing previous pressure: {pressure_target}')
    target = str(model.get('velocity_target', 'dUCorr'))
    if target in ('dU', 'ddU'):
        direct[..., 1:] = (reconstruct_total_dU(direct[..., 1:], target, previous_velocity_increment)
                           - u_star_increment)
    elif target != 'dUCorr':
        raise ValueError(f'Unknown NN velocity target: {target}')
    return direct


def select_inputs(raw, model):
    indices = model.get('input_indices')
    if indices is None:
        return raw
    indices = np.asarray(indices)
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or not len(indices)
            or np.any(indices < 0) or np.any(indices >= raw.shape[1])
            or len(np.unique(indices)) != len(indices)):
        raise ValueError('Invalid NN input feature selection.')
    return raw[:, indices]
