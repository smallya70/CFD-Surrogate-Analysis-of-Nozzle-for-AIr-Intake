# Nozzle CFD OpenFOAM Case

This is a steady compressible OpenFOAM 11 baseline for the nozzle mesh in
`constant/polyMesh`.

## Current assumptions

- Solver: `foamRun -solver fluid`
- Gas model: perfect-gas air
- Turbulence: RAS `kEpsilon`
- Inlet: 0.005 kg/s mass-flow inlet, 300 K
- Outlet: 101325 Pa
- Wall patch: `nozzle`, no slip, adiabatic temperature gradient
- Runtime: 300 steady iterations, writing every 50 iterations, keeping the
  latest 3 result folders

## Run

```sh
cd OpenFOAM/NozzleCase
checkMesh
foamRun -solver fluid
```

or:

```sh
cd OpenFOAM/NozzleCase
./Allrun
```

Treat the current boundary values as a conservative numerical starting point.
For final physics, replace the mass flow, inlet temperature, and outlet pressure
with the real nozzle operating point.
