#ifndef DLPISO_PIMPLE_RESIDUAL_CONTROL_H
#define DLPISO_PIMPLE_RESIDUAL_CONTROL_H

inline void normalizePimpleResidualControl(Foam::dictionary& pimpleDict)
{
    if (!pimpleDict.found("residualControl"))
    {
        return;
    }

    Foam::dictionary& controls = pimpleDict.subDict("residualControl");
    const Foam::wordList fields(controls.toc());
    for (const Foam::word& field : fields)
    {
        if (!controls.lookupEntry(field, false, false).isDict())
        {
            const Foam::scalar tolerance = controls.get<Foam::scalar>(field);
            Foam::dictionary converted;
            converted.add("tolerance", tolerance);
            converted.add("relTol", Foam::scalar(0));
            controls.set(field, converted);
            Foam::Info<< "Converted scalar PIMPLE residualControl for "
                << field << " to dictionary syntax." << Foam::nl;
        }
    }
}

#endif
