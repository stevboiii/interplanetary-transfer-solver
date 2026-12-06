# Development Roadmap

This roadmap carries the development milestones moved from `plan.md` and
records their current status. Status reflects the project history and the
current repository; partially implemented milestones are not treated as
complete. The 5 × 5 grid and Lambert-based burn/coast/burn collocation
seed are implemented; end-to-end convergence across the grid remains to
be validated. The optimizer now uses AU/orbital-time scales and exposes
final-iteration IPOPT diagnostics for grid points.

## Milestone status

| Milestone | Status |
| --- | --- |
| 1. Project skeleton and deployment | Complete |
| 2. Body data and time conversion | Complete |
| 3. Orbit and frame transformations | Complete |
| 4. N-body propagation | Complete |
| 5. Propulsion models | Complete |
| 6. Single-transfer optimization | Implemented; convergence reliability remains active work |
| 7. Independent verification | Complete |
| 8. Porkchop grid | In progress; 5×5 and Lambert-based initialization are implemented, but grid-wide convergence remains to be validated |
| 9. Exact-point optimization | Planned |
| 10. Visualization and exports | Partial; a trajectory map is present, while the full milestone scope remains |
| 11. Performance and robustness | In progress |
| 12. Future extensions | Future |

## Milestone details

### Milestone 1 — Project skeleton and deployment test

- Set up the Next.js/React/TypeScript frontend.
- Set up the Python/FastAPI backend.
- Deploy a minimal frontend and Python API.
- Test installation/import of CasADi, IPOPT, TudatPy, and SPICE dependencies
  in the target hosting environment.
- Confirm function limits and basic API request/response behavior.

### Milestone 2 — Body data and time conversion

- Load required SPICE kernels, including the leap-second kernel.
- Implement UTC-to-SPICE-ET/TDB conversion.
- Retrieve body states in the selected barycentric inertial frame.
- Validate body positions and velocities against reference SPICE/Horizons
  results.

### Milestone 3 — Orbit and frame transformations

- Parse user orbital elements.
- Convert altitude to semi-major axis using the defined reference radius.
- Convert body-centered orbital states to barycentric Cartesian states.
- Test initial and target orbit reconstruction.

### Milestone 4 — N-body propagation

- Implement the spacecraft state and configured point-mass gravity model.
- Propagate a ballistic/coasting spacecraft trajectory.
- Compare results against TudatPy.

### Milestone 5 — Propulsion models

- Implement constant thrust and constant specific impulse.
- Implement mass depletion and engine-off coast intervals.
- Implement variable engine performance using the user-provided
  performance table and documented continuous interpolation assumption.
- Test thrust, Isp, and mass-flow calculations.

### Milestone 6 — Single-transfer optimization

- Formulate the finite-thrust optimal-control problem in CasADi.
- Implement direct collocation and IPOPT solution.
- Enforce departure and target-orbit arrival boundary conditions.
- Optimize arrival orbital phase.
- Maximize final mass subject to propulsion, dry-mass, and minimum-distance
  constraints.
- Test convergence, feasibility, and multiple initial guesses.

### Milestone 7 — Independent verification

- Reconstruct optimized controls for TudatPy propagation.
- Compare propagated states and terminal conditions.
- Implement separate optimization and verification statuses.
- Reject or flag trajectories that fail verification.

### Milestone 8 — Porkchop grid

- Generate the initial 5 × 5 (25-point) date grid.
- Solve grid points in batches.
- Display results progressively.
- Store grid-point solutions in browser-session memory.
- Add infeasible/failed/verified status handling.
- Improve convergence with a zero-revolution, short-way, body-center Lambert
  reference and a departure-burn/coast/arrival-burn initial guess. Initialize
  thrust directions from the approximate velocity changes and mass
  consistently with the assumed thrust history; keep the Lambert solution
  as an initial guess only.

### Milestone 9 — Exact-point optimization

- Detect clicks between precomputed grid points.
- Select nearby successful solutions as warm starts.
- Optimize the exact selected epochs.
- Display pending, successful, infeasible, and failed states accurately.

### Milestone 10 — Visualization and exports

- Implement the solar-system 3D overview and selected trajectory display.
- Add animation, camera controls, thrust/coast visualization, and event
  list.
- Implement mission JSON import/export and trajectory CSV export.

### Milestone 11 — Performance and robustness

- Profile propagation and optimization.
- Improve warm starts, batching, and parallelization.
- Add input validation and clear error messages.
- Validate time/frame consistency and numerical tolerances across supported
  bodies.

### Milestone 12 — Future extensions

- Evaluate higher-resolution/adaptive porkchop grids.
- Evaluate true discrete engine-mode optimization.
- Expand body catalogue and force models.
- Investigate kOS (Kerbal Operating System) guidance/export.
