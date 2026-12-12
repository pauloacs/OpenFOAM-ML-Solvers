# AUTO CFD Workflow

This folder groups the current AUTO and oracle tutorial cases. The AUTO
solver samples fields, trains an initial surrogate, and activates it during
the same simulation. The oracle replays reference fields to assess integration
potential; it does not train or load a surrogate.

## OpenFOAM v2512 Port Status

The solver port targets OpenCFD/Keysight v2512 and is being validated. Short
serial tests cover graph and gridded AUTO training and prediction, an oracle
case, buoyant solvers, and a trained graph-model restart. Two-rank PISO oracle
and AUTO tests also complete; the parallel AUTO test uses a synthetic
surrogate. These are small tests, not validation of accuracy, speedup, or all
case configurations. Run the reproducible tutorial and restart checks with
`bash tests/openfoam-integration.sh dlpisofoam:v2512` after building the image.

- The mesh-graph inference backend currently requires a serial OpenFOAM case;
  it explicitly rejects parallel inference.
- `DLbuoyantPimpleFoam_auto` requires a static mesh. The classical buoyant
  solver completed a short v2512 solid-body moving-mesh probe with the flux
  correction. Moving cases need suitable `pcorr` and `pcorrFinal` solver
  settings and a `div(meshPhi,p)` scheme; topology changes remain untested.
- A buoyant AUTO case using `default none` in `divSchemes` must provide the
  surrogate feature schemes, including `div(UStar)`, when those fields are
  computed. Configure them explicitly for the case.
- Legacy scalar entries in `PIMPLE.residualControl` are converted in memory to
  OpenCFD dictionary entries for the ported PIMPLE solvers. Runtime dictionary
  reload and all control combinations still need broader testing.
- The tested `train=True` restart begins its sampling schedule again. For a
  restart with an existing trained model, `train=False` was tested, but
  continuity of surrogate history across restart has not been established.
- Use an MPI launcher and `mpi4py` built against the same MPI implementation
  as OpenFOAM. A Conda environment can otherwise put a different `mpirun`
  ahead of the OpenFOAM launcher on `PATH`.

## Current Components

- `tutorials/DLpimpleFoam_auto/`: gridded pressure-only and graph pressure-only/joint cases.
- `tutorials/DLpisoFoam_auto/`: compact single-outer AUTO PISO case.
- `tutorials/DLpimpleFoam_oracle/`: compact and mesh-generated reference-injection cases.
- `source/DLpimpleFoam_auto/`: self-training OpenFOAM solver.
- `source/DLpisoFoam_auto/`: single-outer AUTO PISO build sharing AUTO sampling and training sources.
- `source/DLbuoyantPimpleFoam_auto/`: buoyant, heat-transfer AUTO solver.
- `source/DLpimpleFoam_oracle/`: oracle diagnostic solver.
- `source/DLpisoFoam_oracle/`: PISO oracle build using the shared oracle implementation.
- `packages/`: gridded, mesh-graph, pointwise NN and patchwise surrogate source.

See [source/README.md](source/README.md) for executable ownership, shared oracle
code, PISO/PIMPLE sequencing, and graph-transfer controls. The
[confined](tutorials/DLpimpleFoam_oracle/confined) and
[unconfined](tutorials/DLpimpleFoam_oracle/unconfined) oracle cases generate
their meshes from scripts; no `constant/polyMesh` is shipped with them.

The `testing_oct_2026/.../3by2_300k_heatTransfer/` case uses a Boussinesq
water-like fluid, a 293.15 K inlet, and 313.15 K fixed-temperature cylinders.
It predicts `dp` and the direct `dUCorr` velocity correction. Temperature is
advanced by the CFD enthalpy equation and is not included in the surrogate
features.

## Post-Injection Pressure Corrector

The AUTO solver can optionally run one standard `pEqn.H` pressure correction
after surrogate injection. It assembles a fresh momentum equation from the
injected state, then places the pressure correction before or after the
configured fixed-pressure reconstruction loop:

```text
postSMInjectionReconstruction true;
smPostInjectionPressureCorrector true;
smPostInjectionPressureCorrectorPosition beforeReconstruction;
```

Use `afterReconstruction` to place it after that loop. The pressure corrector
is disabled by default, preserving existing behavior, and enabling it requires
`postSMInjectionReconstruction true`. When the reconstruction count is zero,
the two positions are adjacent and therefore equivalent. Its residuals are
cleared before normal PIMPLE residual control resumes.

## Buoyant Solver Integration

`DLbuoyantPimpleFoam_auto` reads integration controls from
`system/MLSamplingDict`; they are not sampling-only metadata. With
`postSMInjectionReconstruction true`, the predicted reduced pressure is
injected before normal PIMPLE resumes with a fresh momentum equation.
`smPressureForceThenReconstruct true` first performs a no-pressure-solve HbyA
reconstruction using the injected pressure, native buoyancy force, and
pressure-derived **mass** flux. Subsequent fixed-pressure momentum solves use
the same flux reconstruction; they do not solve the pressure equation.

The buoyant solver supports the incompressible solver's integration controls:

| Controls | Behavior / defaults |
|---|---|
| `postSMInjectionReconstruction`, `smPressureForceThenReconstruct` | Enable reconstruction and its initial no-solve force stage; both default `false`. |
| `smUseInputPredictorState` | `true` retains the feature predictor as outer iteration 1, requiring at least two outer iterations when reconstruction is enabled. `false` restores timestep-start U/phi before injection and starts normal PIMPLE at iteration 1. Supports both pressure-only and joint predictions. |
| `smStateReconstructionCorrectors`, `smMinStateReconstructionCorrectors` | Maximum and adaptive minimum fixed-pressure momentum solves, both default 1. A maximum of 0 skips these solves (the optional force stage still runs). |
| `smAdaptiveStateReconstruction`, `smStateReconstructionResidualTolerance` | Stop at the initial U equation residual after at least the minimum count; defaults `true`, `1e-4`. |
| `smStateReconstructionEquationRelaxation` | Explicit equation relaxation, default 1; oracle-compatible mode instead uses `fvSolution`. |
| `smAitkenStateReconstruction`, `smAitkenMinFactor`, `smAitkenMaxFactor` | Volume-weighted Aitken updates of U and phi from the second corrector; defaults `true`, 0.2, 1.8. |
| `smPostInjectionPressureCorrector`, `smPostInjectionPressureCorrectorPosition` | Optional fresh-UEqn native pressure correction before/after reconstruction; defaults `false`, `beforeReconstruction`. Requires reconstruction enabled. |
| `smOracleCompatibleIntegration` | Default `false`. Fresh per-step PIMPLE controller, residual isolation, explicit outer stopping and configured equation relaxation. |
| `smAdaptivePressureCorrectors`, `smMinPressureCorrectors`, `smPressureCorrectorTolerance` | Active-model oracle mode only; defaults `true`, 1, `1e-5`. Checks the first nonorthogonal solve residual of **each current** pressure corrector, not a stale first-corrector value. |
| `smOuterUResidualTolerance`, `smOuterPResidualTolerance` | Absolute first-solve outer residual thresholds, inferred from PIMPLE residual controls, otherwise `5e-4`. Pressure means `p_rgh`, not thermodynamic `p`. |
| `smOuterEnergyResidualTolerance` | Buoyant-specific safeguard: infer the `e`/`h` criterion, otherwise use the U threshold. Both explicit and native oracle outer stopping also require energy convergence. |
| `smUseVelocityExtrapolation`, `smVelocityExtrapolationAlpha` | Defaults `false`, 1. Pressure-only, feature-only transient mode. Uses the last completed velocity increment scaled by alpha and the timestep ratio; first-step increment is zero. Cannot combine with joint output. |
| `applySMPressureConsistencyCorrection`, `applySMPredictedUCorrection` | Legacy direct correction flags, both default `false`. Joint total dU is injected once as `U_time_prev + predicted_dU`; enabling the legacy predicted-U flag does not add it a second time. |

`PIMPLE_SM` overrides in `fvSolution` take effect once the surrogate activates.
The buoyant legacy direct-correction flags retain their `false` defaults;
the incompressible solver defaults them to `true`. Set them explicitly when
comparing integration profiles.
Input/reconstruction residuals are cleared before normal outer convergence is
tested. Warmup does not use SM adaptive stopping. Reconstruction, oracle and
feature-only modes reject steady, transonic and LTS configurations; these are
not interchangeable with incompressible pressure correction.

**Use the correct executable.** The buoyant case has thermodynamic `p` and
`p_rgh` in Pa and `phi` in kg/s. The ML pressure is kinematic reduced pressure
`p_rgh/rhoRef`, converted back on injection. `DLpimpleFoam_auto` instead
requires kinematic `p` and volumetric flux and now rejects the wrong units at
startup with an actionable error. Changing `controlDict.application` alone
does not select a binary invoked directly from the shell; do not relabel
field dimensions to bypass the check.

These controls provide integration parity, not a guarantee of acceleration
or identical CFD trajectories. Temperature/energy and density coupling remain
native to the buoyant solver. Compare equivalent timesteps and include the
extra reconstruction/pressure solves, inference and training in total cost.
Prediction RMSE reductions alone do not measure solver acceleration.

For transient buoyant cases with `simpleRho` disabled, the density equation
is solved once at the start of each timestep before the first momentum
predictor, as in native `buoyantPimpleFoam`. This also applies when the first
predictor is a feature-only stage; it must not be solved again when normal
PIMPLE resumes. Previously the initial density solve was omitted, so inactive
surrogate runs were not equivalent to stock at a restart.

Focused runtime regressions use isolated copies of the water Boussinesq case
and deterministic synthetic pressure/joint predictions:

```bash
export SM_BUOYANT_SOLVER="$(command -v DLbuoyantPimpleFoam_auto)"
export SM_INCOMPRESSIBLE_SOLVER="$(command -v DLpimpleFoam_auto)"
python -m unittest discover -s testing_oct_2026 -p test_buoyant_sm_integration.py -v
```

Run from the repository root in an OpenFOAM v2512 / Python environment with NumPy
and the declared `foamlib` test dependency. These are integration regressions,
not a trained-model accuracy or speedup benchmark.

## Pointwise NN Surrogate

`pressure_SM_pointwise_nn` is a cell-local MLP (11 inputs, two hidden layers)
for `DLpimpleFoam_auto` with `smSamplePreviousPressure`/`smSampleCellCount`
captures. It predicts `ddp` and total `dU`, blends them with fixed weights fitted
on held-out frames, smooths the pressure correction and total `dU` over native
mesh faces, and can gate both by a four-ring velocity-activity mask. Select it
with `training_backend = 'pointwise_nn'`; see
[python_module.example.py](packages/pressure_SM_pointwise_nn/python_module.example.py)
for all options. It requires a serial case, an incompressible solver and
`constant/polyMesh` in the case directory.

Training is an offline command that uses the last `--validation-frames` +
`--diagnostic-frames` sampled frames (default 10 + 10) for blend-weight fitting
and holdout metrics, and writes `model.npz` and `model.json`. Use
`python -m pressure_SM_pointwise_nn._3D.training --data-file ML_data/data.h5`
from the solver environment, for example:

```bash
python -m pressure_SM_pointwise_nn._3D.training \
  --data-file ML_data/data.h5 --output model.npz
```

The model is then loaded with `train = False`.
The built-in solver trainer rejects sampled captures, while full-field captures
do not include the sampled-cell metadata required by this trainer; do not set
`train = True` for this backend. For the same data, model files and settings,
its fit and inference are bit-identical to the v2512 study's frozen-benchmark
code. This is a code-equivalence check, not a new accuracy or speedup result.

## Patchwise Surrogates

`pressure_SM_patchwise` provides stitched MLP and GNN decoders. Each cell belongs
to exactly one patch, so it receives one prediction; the GNN also aggregates
one-ring messages at each patch anchor. The overlapping `group_mlp` and
`group_gnn` modes average one proposal from the cell and each face neighbor.
They are available for comparison but perform more proposal work. The current
study favors the lightweight pointwise MLP and stitched GNN; this is not a
guarantee of acceleration or accuracy for another mesh or flow.

Install the extra dependencies with `pip install -e '.[patchwise]'`. The
pointwise alternative is unchanged and can use `pip install -e '.[pointwise_nn]'`.
Patchwise inference is serial and requires the incompressible `ddp`/total-`dU`
interface and the same native mesh used for training. Use
[python_module.example.py](packages/pressure_SM_patchwise/python_module.example.py)
as the case module and set `patch_model` to `stitched_gnn`, `stitched_mlp`,
`group_gnn`, or `group_mlp`. Model weights are not shipped with the repository.

The stitched trainer requires labels and input features for every owned patch
cell and every anchor's one-ring neighbors. Pointwise subsamples alone do not
contain those values. Capture full fields with `smSampleCellCount 0`,
`smSamplePreviousPressure true`, and the example's input/output flags; keep
`burstSteps` larger than the capture run to prevent premature AUTO training.
The selected fields must include `dUStar`, `dUCorrPrev`, `gradDpPrev`,
`dpPrev`, `ddpPrev`, `ddp`, and either `ddUCorr` or total `dU`. Full-field
capture can be expensive in storage and I/O.

Prepare the compact patch capture and train a fit, using matching ordering and
radius throughout. Choose a candidate count no larger than the number of patch
anchors on the mesh, and a training patch count no larger than that candidate
count. The output directory and fit must not already exist:

```bash
python -m pressure_SM_patchwise._3D.capture --data-file ML_data/data.h5 \
  --case . --output-dir patch_capture --patches 1536
python -m pressure_SM_patchwise._3D.training --capture patch_capture/stencils.h5 \
  --manifest patch_capture/capture.json --graph patch_capture/mesh_graph.npz \
  --output patch_fit.npz --kind stitched_gnn --patches 256
```

The last ten frames are validation frames by default, not an independent
test. Select frame windows and evaluate on a later or independent case before
using the fit for conclusions. The trainer checks capture and graph hashes;
its training procedure is not a claim of exact equivalence to every experiment
fit. Pre-existing experiment fits with the same 11-input format can also be
exported. Supply the actual partition ordering and radius used during fitting:

```bash
python -m pressure_SM_patchwise._3D.export --fit patch_fit.npz --base model.npz \
  --graph patch_capture/mesh_graph.npz --output patch_model.npz --ordering shuffled
```

`model.npz` is a separately trained pointwise model on the same mesh; its fixed
blend weights are reused. Put the exact graph file and exported model at the
paths in the case module. Export accepts compatible overlapping group fits too,
but the trainer above only trains stitched models. Training-time patch ordering
and radius must not be changed at inference. Mesh topology, coordinates, and
the graph file hash are checked at initialization.

The compact-capture workflow computes five quiet-signal RMS scales using only
training frames. When present, inference skips sufficiently quiet cells before
prediction and applies the fallback during smoothing; it requires
`activity_field = 'dUStar'`. Set `patch_quiet_scales = None` to disable this,
or provide five positive scales explicitly with `patch_quiet_threshold` (default
0.1). Experiment fits without these scales run all cells unless configured.
These are offline fits; `train=True` / automatic updates are not implemented
for patchwise models. `tests/openfoam-patchwise.sh` exercises full-field capture,
compact preparation, a short training run, export, and solver inference on a
small case with synthetic blend weights. It is not a production accuracy or
speed benchmark.

## Adaptive Graph Coarsening

Graph coarsening can keep finer aggregates inside user-defined flow regions
while applying extra coarsening outside them. `graph_levels` is the fine-level
depth; each region is an `(xmin, xmax, ymin, ymax, zmin, zmax)` box containing
native cell centres. The default remains uniform coarsening.

```python
graph_levels = 2
graph_adaptive_coarsening = True
graph_adaptive_extra_levels = 2
graph_adaptive_regions = [
	(0.12, 2.4, 0.02, 0.32, 0.0, 0.5),
	(0.50, 2.8, 0.28, 0.58, 0.0, 0.5),
]
```

Use boxes around obstacles and their downstream wakes. Adaptive settings are
part of the graph signature, so train a new model for the selected regions and
levels; existing uniform-graph weights are not interchangeable.

### Obstacle-Layer Protection

To match the oracle's level-2 graph with 15 protected obstacle layers, set
these options in the case's `python_module.py`:

```python
graph_levels = 2
graph_obstacle_patch = 'obstacle'
graph_obstacle_protection_layers = 15
```

Layer 1 is the patch's owner cells; each additional layer adds face-adjacent
cells. Protected cells remain individual nodes at every coarsening level.
The default layer count is zero. This option cannot be combined with adaptive
box coarsening. Protection settings are part of the graph signature: use a
fresh data folder and train a model for the selected mesh and settings.
Training and inference print the protected-cell and graph-node counts. On a
small or tightly confined mesh, 15 layers may cover most or all cells; select
the layer count based on the geometry and the graph size you can afford.

After installing the graph backend, run its focused protection tests from the
repository root:

```bash
python3 -m unittest discover -s auto/packages/pressure_SM_mesh_graph/_3D/CFD_usable/tests -p 'test_obstacle_layers.py' -v
```

## AUTO PISO Integration

`DLpisoFoam_auto` shares the AUTO sampling and training pipeline, but uses
one momentum predictor followed by direct surrogate injection and inner PISO
pressure corrections. It selects this path by executable name. In
`system/fvSolution`, set `PIMPLE/nOuterCorrectors` to `1` and choose the
maximum number of pressure correctors with `PIMPLE/nCorrectors`. In
`system/MLSamplingDict`, use:

```text
smUseInputPredictorState true;
postSMInjectionReconstruction false;
smPostInjectionPressureCorrector false;
smPressureForceThenReconstruct false;
smOracleCompatibleIntegration false;
smWarmStartStateReconstruction false;
```

`smAdaptivePressureCorrectors`, `smMinPressureCorrectors`, and
`smPressureCorrectorTolerance` control optional early stopping in the inner
loop. The [PISO tutorial](tutorials/DLpisoFoam_auto/graph_shift/pressure_only)
provides a complete pressure-only example. Joint graph models can also return
velocity increments, but require a model trained for that output.

For `DLpisoFoam_auto` in `ddp` mode, `smPisoPreviousPressure true;` keeps the
previous pressure in the momentum predictor, without changing the extrapolated
pressure baseline used by the surrogate after that predictor.
`smPisoCoupledCheck true;` adds two acceptance checks to adaptive pressure
correction: the L1 norm of the reassembled, unrelaxed momentum residual on the
corrected fields, divided by `sum(V*|U|)/deltaT`, and the volume-weighted mean
absolute flux divergence multiplied by `deltaT`. The check assembles but does
not solve another momentum equation. `smPisoMomentumTolerance` defaults to
`1e-4` and `smPisoContinuityTolerance` to `1e-6`. Every completed step logs all
three residuals with their tolerances; failing to meet them at the pressure
corrector cap stops the run before sampling or writing that step. Both PISO
switches default to `false`.

`smPisoPressureGuess` defaults to `off`. In pressure-only PISO inference with
`smPisoPreviousPressure true`, select `previous`, `extrapolation`, or `neural`
to vary only the internal pressure initial guess after assembly and reference
anchoring of the first pressure linear system. This leaves the momentum
predictor, flux, and first pressure-system assembly unchanged. For comparisons,
use at least two inner correctors so the first solve's changed initial residual
cannot itself trigger timestep acceptance. `smPisoGuessAudit true` logs the
first assembled equation's residual before changing the guess for smoke checks.
In `neural` mode, `smPisoGuessProject true` optionally scales the injected
correction toward extrapolation to minimize the L2 residual of that assembled
system. It evaluates two residuals, performs no extra linear solves, and does
not alter the subsequent PISO correctors or acceptance checks.

## Graph Slice Images

With `plot_training=True`, mesh-graph training exports every sample in the
chronological training split before optimization begins. Images and NPZ grids
are written to `<data_folder>/training_plots/<pressure_mode>/target_z_slices/`.
The plane is halfway between the sampled obstacle's minimum and maximum Z,
and covers the full X/Y mesh extent, including the coarse far field. Without
obstacle geometry, the domain mid-height is used.

The plots show `dp`, `ddp`, total `dU`, and the configured velocity target.
For `velocity_var_to_predict='ddUCorr'`, that target is
`dU - dUStar - dUCorrPrev`, not total `ddU`. Velocity panels show vector
magnitudes and in-plane arrows; NPZ files preserve all three components.
Pressure is volume-mean-free, in kinematic units (m^2/s^2).

After evaluating the best checkpoint, every validation sample also produces
target/prediction/error images in the separate `validation_z_images/` folder.
Each field's target and prediction share a color scale; velocity errors are
vector-error norms. These native-mesh comparisons precede OpenFOAM boundary
correction and momentum reconstruction. Retraining validation images live
under the corresponding `retrain_NNN/` directory.

Images use inverse-distance interpolation from nearby 3D cell centres at the
requested Z, rather than selecting one exact cell-centre Z level. Separated
convex obstacle cross-sections are masked using nearby sampled boundary
points. This mask is suitable for the cylinders; arbitrary nonconvex solids
require a geometry-aware mask. Raster images are diagnostics, not conservative
mesh transfers. Existing checkpoint diagnostics can be regenerated with the
training module's `--evaluate_only --plot_dir <directory>` options without
retraining.

## Build and Run

Run builds from the repository root:

```bash
wmake auto/source/DLpimpleFoam_auto
wmake auto/source/DLpisoFoam_auto
wmake auto/source/DLbuoyantPimpleFoam_auto
wmake auto/source/DLpimpleFoam_oracle
wmake auto/source/DLpisoFoam_oracle
cd auto/tutorials/DLpimpleFoam_auto/graph_shift/pressure_only
bash Allrun
```

For AUTO PISO, use `auto/tutorials/DLpisoFoam_auto/graph_shift/pressure_only`
and run `bash Allrun` there. It shares the AUTO sampling/training pipeline
but uses one momentum predictor followed by inner PISO pressure corrections.

The AUTO case's `python_module.py` selects the model and features;
`system/MLSamplingDict` controls sampling, training, and activation. Start with
the [tutorial index](../tutorials/README.md) and [repository setup guide](../README.md).

For `DLpimpleFoam_auto` capture studies, `smSamplePreviousPressure true;` in
`MLSamplingDict` uses the previous timestep's pressure for the first momentum
predictor instead of extrapolated pressure. It defaults to `false` and requires
`train = True` in `python_module.py`; it is not an inference-mode option.
For serial offline captures with explicitly selected fields,
`smSampleCellCount` selects that many cells per snapshot without replacement
(default `0` writes full fields), and `smSampleCellSeed` controls the
reproducible draw (default `1284`). Sampled files include cell indices, full
mesh pressure means, and native face connectivity. Sampled captures cannot be
used by the built-in in-run trainer: set `burstSteps` larger than the number of
captured frames and train offline.

For offline PIMPLE inference, `smInferenceStartTime` delays model activation
until the end of the first timestep at or after the configured simulation
time (default `0`). `smPostUEqnExtrapolation true;` uses the previous pressure
for the first momentum predictor once the surrogate is active, then applies
the extrapolation and predicted residual after that predictor. This option
requires a `ddp` inference model, the input predictor state, post-injection
reconstruction, and oracle-compatible integration; it defaults to `false`.
