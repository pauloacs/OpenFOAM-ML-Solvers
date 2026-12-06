{
    volScalarField& he = thermo.he();

    fvScalarMatrix EEqn
    (
        fvm::ddt(rho, he) + fvm::div(phi, he)
      + fvc::ddt(rho, K) + fvc::div(phi, K)
      + (
            he.name() == "e"
          ? fvc::div
            (
                fvc::absolute(phi/fvc::interpolate(rho), U),
                p,
                "div(phiv,p)"
            )
          : (thermo.incompressible() ? 0.0*dpdt : -dpdt)
        )
      - fvm::laplacian(turbulence->alphaEff(), he)
     ==
        rho*(U&g)
      + radiation->Sh(thermo, he)
      + fvOptions(rho, he)
    );

    EEqn.relax();

    fvOptions.constrain(EEqn);

    const SolverPerformance<scalar> energySolvePerformance = EEqn.solve();
    smCurrentEnergyResidual = energySolvePerformance.initialResidual();

    fvOptions.correct(he);

    thermo.correct();
    radiation->correct();
    
}
