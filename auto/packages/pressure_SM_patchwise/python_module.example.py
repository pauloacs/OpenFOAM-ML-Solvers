import os

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

train = False
var_to_predict = "ddp"
predict_dU_output = True
add_dUStar_input = True
add_dUCorrPrev_input = True
add_gradDpPrev_input = True
add_dpPrev_input = True
add_ddpPrev_input = True
verbose = False

patch_model = 'stitched_gnn'
patch_graph_file = 'mesh_graph.npz'
pointwise_model_file = 'patch_model.npz'
pressure_smooth_alpha = 0.5
velocity_smooth_alpha = 1.0
smooth_weighting = 'inverse_distance'
activity_field = 'dUStar'
activity_heads = 'pu'
activity_rings = 4
activity_thresholds = (0.25, 1.0)

if not os.environ.get('TRAIN_SCRIPT_MODE'):
    import mpi4py
    mpi4py.rc.initialize = False
    mpi4py.rc.finalize = False
    from mpi4py import MPI
    if not MPI.Is_initialized():
        MPI.Init()
    from pressure_SM_pointwise_nn._3D.inference import configure, init_func, py_func, reload_weights
    configure(globals())