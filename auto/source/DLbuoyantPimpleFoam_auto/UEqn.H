// Solve the Momentum equation

MRF.correctBoundaryVelocity(U);

U_prev = U;

tmp<fvVectorMatrix> tUEqn
(
    fvm::ddt(rho, U) + fvm::div(phi, U)
    + MRF.DDt(rho, U)
    + turbulence->divDevRhoReff(U)
    ==
    fvOptions(rho, U)
);
fvVectorMatrix& UEqn = tUEqn.ref();

UEqn.relax();

fvOptions.constrain(UEqn);

if (pimple.momentumPredictor())
{
    const SolverPerformance<vector> uSolvePerformance = solve
    (
        UEqn
        ==
        fvc::reconstruct
        (
            (
                - ghf*fvc::snGrad(rho)
                - fvc::snGrad(p_rgh)
            )*mesh.magSf()
        )
    );

    smCurrentUResidual = cmptMax(uSolvePerformance.initialResidual());
    fvOptions.correct(U);
    K = 0.5*magSqr(U);
}

// Storing the velocity increment
delta_U = U - U_prev;