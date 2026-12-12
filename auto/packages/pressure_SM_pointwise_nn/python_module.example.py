import os

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Inputs the solver reads from this file as text before importing it.
train = False
var_to_predict = "ddp"
predict_dU_output = True
add_dUStar_input = True
add_dUCorrPrev_input = True
add_gradDpPrev_input = True
add_dpPrev_input = True
add_ddpPrev_input = True
verbose = False

# Set to 'pointwise_nn' with train = True to train from sampled data.h5 captures.
training_backend = 'pointwise_nn'

pointwise_model_file = 'model.npz'
pressure_smooth_alpha = 0.5
pressure_smooth_passes = 1
velocity_smooth_alpha = 1.0
velocity_smooth_passes = 1
smooth_weighting = 'inverse_distance'

# Four-ring spatial gate; use activity_field = '' for a uniform blend.
activity_field = 'dUStar'
activity_heads = 'pu'
activity_rings = 4
activity_thresholds = (0.25, 1.0)
activity_velocity_transform = ''

# Use blend_pressure_weight / blend_velocity_weight to override the weights fitted in model.npz.

if not os.environ.get('TRAIN_SCRIPT_MODE'):
    import mpi4py
    mpi4py.rc.initialize = False
    mpi4py.rc.finalize = False
    from mpi4py import MPI
    if not MPI.Is_initialized():
        MPI.Init()
    from pressure_SM_pointwise_nn._3D.inference import configure, init_func, py_func, reload_weights
    configure(globals())
