# CFD Surrogate Analysis of Nozzle for Air Intake

A full digital-twin workflow for a converging–diverging nozzle: OpenFOAM CFD
simulations → scikit-learn surrogate models → interactive Streamlit UI.

## Results at a Glance

| | Outlet scalar surrogate (GP) | Centerline UPT surrogate (MLP, time-dep.) |
|---|---|---|
| **Velocity U** | R² = 0.999999 | R² = 0.9944 |
| **Temperature T** | R² = 1.000000 | R² = 0.9982 |
| **Pressure p** | R² = 1.000000 | R² = 0.9984 |

### Surrogate accuracy

![R² comparison](Results/figures/01_r2_comparison.png)

### Outlet surrogate – CFD vs predicted

![Outlet scatter](Results/figures/02_outlet_scatter.png)

### Design space – 50 sampled cases

![Design space](Results/figures/04_design_space.png)

### Sample centerline profiles along nozzle axis

![Centerline profiles](Results/figures/05_centerline_profiles.png)

### Centerline surrogate – CFD vs predicted

![Centerline scatter](Results/figures/06_centerline_scatter.png)

### Unseen-case validation

![Unseen case comparison](Results/figures/08_unseen_comparison.png)

---

## Workflow

This project is structured as a nozzle digital-twin workflow:

1. Run OpenFOAM for selected operating conditions.
2. Extract scalar engineering outputs from each CFD case.
3. Train a neural-network surrogate model.
4. Serve the surrogate through FastAPI.
5. Build a Streamlit UI with sliders for user-facing predictions.

## Current CFD Inputs

The first surrogate design space uses:

- `mass_flow_kg_s`
- `inlet_temperature_K`
- `outlet_pressure_Pa`

The initial ranges are defined in `surrogate/design_space.json`. They are
deliberately gentle because the current case is still being stabilized.

## Current Surrogate Outputs

The first extracted outputs are outlet patch averages:

- `outlet_U_mag_m_s`
- `outlet_T_K`
- `outlet_p_Pa`
- `outlet_rho_kg_m3`

More outputs can be added later, such as throat Mach number, pressure drop,
maximum velocity, or sampled centerline profiles.

## Generate CFD Training Data

Generate design points:

```sh
python3 surrogate/generate_design.py --n 12
```

Prepare cases without running:

```sh
python3 surrogate/run_case.py --prepare-only
```

Run a small first batch:

```sh
python3 surrogate/run_case.py --limit 3 --continue-on-error
```

When those are stable, run all design points:

```sh
python3 surrogate/run_case.py --continue-on-error
```

For 50 or 100 CFD cases, regenerate the design file and run the same batch
script:

```sh
python3 surrogate/generate_design.py --n 50
python3 surrogate/run_case.py --continue-on-error
```

The runner writes progress to `Results/case_status.csv`, skips already completed
cases on resume, and keeps each CFD case under `Results/cases/`.

To summarize completed, failed, and not-yet-run cases:

```sh
python3 surrogate/report_status.py
```

For a fresh rerun of all cases:

```sh
python3 surrogate/run_case.py --force --continue-on-error
```

Extract dataset:

```sh
python3 surrogate/extract_results.py
```

Create residual quality labels and a filtered dataset:

```sh
python3 surrogate/residual_quality.py
```

Train the first surrogate:

```sh
python3 AI_Model/train_surrogate.py
```

## Notes

The OpenFOAM case currently uses `foamRun -solver fluid` with a mass-flow inlet,
fixed outlet pressure, and fixed inlet temperature. For industrial accuracy, the
design space should eventually be based on measured or specified operating
conditions.
