# Finite-Thrust N-Body Trajectory Optimization

This document describes the formulation and solve workflow implemented by
`backend/app/optimization.py`, `backend/app/optimization_grid.py`, and
`backend/app/verification.py`. It records current behavior; it is not a proposal
for a different formulation.

## 1. Problem definition and frames

Given fixed departure and arrival epochs, a departure body and orbit, a target
orbit about the arrival body, spacecraft masses, and an engine model, the
optimizer seeks a finite-thrust transfer that maximizes final mass. The transfer
duration is fixed. Departure state is fixed by the departure orbit at departure
epoch; arrival true anomaly is a decision variable.

States and ephemerides use the J2000 inertial frame, origin at the Solar System
Barycenter (SSB), position in km, velocity in km/s, and mass in kg:

\[
\mathbf{x}(t)=\begin{bmatrix}\mathbf{r}(t)&\mathbf{v}(t)&m(t)\end{bmatrix}^T.
\]

The force set contains the configured `force_bodies` plus the departure and
arrival bodies, deduplicated by body key. The Sun is required in
`force_bodies` for interplanetary transfers. Body positions are prescribed by
ephemerides; the bodies are not decision variables and are not integrated by
the optimizer.

## 2. Dynamics and propulsion controls

Each mesh element has a piecewise-constant three-component thrust control
\(\mathbf{u}_k\), constrained by

\[
\mathbf{u}_k^T\mathbf{u}_k\leq 1.
\]

Its direction is the thrust direction and its norm is the continuous engine
activity fraction. There is no separate unit-direction variable or unit-norm
equality, so a coast element may use \(\mathbf{u}_k=0\). This is a continuous
relaxation; the optimizer does not select discrete engine on/off modes or
enforce a nonzero minimum throttle.

For a constant-performance engine, \(\bar T\) and \(I_{sp}\) are the request's
fixed thrust and specific impulse. For a variable-performance engine, a command
\(c_k\in[0,1]\) selects thrust and specific impulse using piecewise-linear
interpolation over uniformly spaced normalized command values. The physical
acceleration and implemented mass-flow model on element \(k\) are

\[
\mathbf{a}_T=\frac{\bar T(c_k)}{1000m}\mathbf{u}_k,
\qquad
\dot m=-\frac{\bar T(c_k)}{I_{sp}(c_k)g_0}
\sqrt{\mathbf{u}_k^T\mathbf{u}_k+\epsilon_u^2},
\]

where \(g_0=9.80665\,\mathrm{m/s^2}\), the factor 1000 converts N/kg to
km/s\(^2\), and \(\epsilon_u=10^{-6}\) is the dimensionless control-norm
smoothing constant. The smoothing keeps the NLP mass-flow derivative defined
at zero control and introduces a small mass-flow floor during a modeled coast.
Reported control history uses \(\|\mathbf{u}_k\|\) as its activity fraction;
independent propagation therefore uses the reported unsmoothed activity.

The point-mass gravity model is

\[
\mathbf{a}_g(\mathbf{r},t)=-\sum_{i\in\mathcal{B}}
\mu_i\frac{\mathbf{r}-\mathbf{r}_i(t)}
{\left(\|\mathbf{r}-\mathbf{r}_i(t)\|^2+10^{-12}\;\mathrm{km}^2\right)^{3/2}}.
\]

The small squared-distance term is numerical regularization. The total
acceleration is \(\mathbf{a}_g+\mathbf{a}_T\), and the state equations are
\(\dot{\mathbf{r}}=\mathbf{v}\), \(\dot{\mathbf{v}}=\mathbf{a}_g+\mathbf{a}_T\),
and the mass equation above.

## 3. Boundary conditions and clearance constraints

The departure orbit service supplies the fixed initial barycentric state
\(\mathbf{x}(t_0)=\mathbf{x}_0\). The target orbit uses

\[
a_A=R_A+h_A,\qquad p_A=a_A(1-e_A^2),
\]

where \(R_A\) is the arrival body's reference radius and `target_orbit.altitude_km`
is added directly to form semimajor axis. For an eccentric target orbit, this
does not interpret the supplied altitude as periapsis altitude. The target
position and velocity are formed from \(p_A\), the selected arrival anomaly,
the requested orbital orientation, and the arrival body's ephemeris state at
\(t_f\). Terminal position and velocity equal that target state; terminal mass
is free and is subject to the dry-mass constraint.

For each force body, the required clearance is its reference radius multiplied
by `body_min_distance_factor`, or by `sun_min_distance_factor` for the Sun. The
defaults are 1.1 and 25, respectively. The departure-body clearance is omitted
at the exact initial endpoint, and the arrival-body clearance is omitted at the
exact terminal endpoint. The corresponding exemption is applied in both the
NLP and post-solve minimum-distance calculations. Their clearance constraints
remain active at all other sampled points, including interior points of the
first and last elements. The NLP evaluates scaled distance with a small
\(10^{-16}\) term inside its square root for numerical regularization.

## 4. Radau direct-collocation NLP

Normalized transfer time is \(s=(t-t_0)/(t_f-t_0)\in[0,1]\). The interval is
divided into `mesh_elements` equal elements. The implementation uses degree-3
Radau collocation, with state variables at mesh nodes and at the three Radau
points in each element. Piecewise-constant thrust controls (and variable-engine
commands, when applicable) are decision variables per element.

Let \(X_{k,0}=X_k\) be an element's starting state and \(X_{k,j}\) its
collocation states. With Radau roots \(c_j\), Lagrange derivative coefficients
\(C_{rj}\), continuity coefficients \(D_r\), and element width \(h=1/N\),
the NLP imposes

\[
hF(X_{k,j},\mathbf{u}_k,c_k,s_{k,j})-\sum_{r=0}^3C_{rj}X_{k,r}=0,
\qquad
X_{k+1}-\sum_{r=0}^3D_rX_{k,r}=0.
\]

The command argument is omitted for a constant-performance engine. The
objective is \(\min -\hat m_N\), equivalent to maximizing final mass because
initial mass is fixed. Constraints include fixed initial state, terminal
position/velocity on the target orbit, \(\|\mathbf{u}_k\|_2\leq1\), variable
command bounds when relevant, and dry-mass and upper-mass bounds.

Mass and distance path constraints are evaluated at every mesh node, every
collocation state, and three additional points per element at local coordinates
0.25, 0.5, and 0.75. These samples do not prove continuous-time clearance
between samples; independent trajectory verification provides a separate
propagation check.

## 5. Scaling and solver settings

The position and velocity origins are the departure body's barycentric state at
departure. Mass scale is initial mass. For interplanetary transfers, length
scale is 1 AU and time scale is \(\sqrt{L^3/\mu_{sun}}\). For same-body
transfers, length scale is the larger of the departure and target semimajor
axes, and the departure body's gravitational parameter sets the time scale.
Velocity scale is length divided by time. The state coordinates are

\[
\hat{\mathbf r}=\frac{\mathbf r-\mathbf r_{ref}}{L},\qquad
\hat{\mathbf v}=\frac{\mathbf v-\mathbf v_{ref}}{L/T},\qquad
\hat m=\frac{m}{m_0}.
\]

The normalized-time derivatives include the transfer-duration factor:

\[
\frac{d\hat{\mathbf r}}{ds}=\frac{\Delta t}{T}
\left(\hat{\mathbf v}+\frac{\mathbf v_{ref}}{L/T}\right),\quad
\frac{d\hat{\mathbf v}}{ds}=\frac{\Delta t}{T}\frac{T^2}{L}\mathbf{a},\quad
\frac{d\hat m}{ds}=\frac{\Delta t}{T}\frac{T}{m_0}\dot m.
\]

IPOPT uses gradient-based NLP scaling with
`ipopt.nlp_scaling_max_gradient=10`. The implemented settings are
`tol=1e-9`, `constr_viol_tol=1e-7`, `acceptable_tol=1e-7`, and request-controlled
`max_iter` (default 5000, schema range 100–5000). These are numerical solve
settings; they do not alter the physical objective or constraints.

For each attempt, solver diagnostics retain the final iteration and the last
50 available IPOPT iterations: objective, primal infeasibility, dual
infeasibility, `lg(mu)`, and primal and dual step lengths. Grid diagnostics also
include per-attempt summaries and mesh-continuation stage summaries.

## 6. Initialization and grid mesh continuation

The first attempt uses a Lambert-based N-body finite-thrust seed when available.
It is an initialization heuristic, not a feasible solution of the full NLP.
If the seed cannot be built, the implementation falls back to a linear state
guess and a control guess. Additional requested initial guesses use alternative
phase/control seeds.

For grid points, the last optimizer result with `status="optimized"` is used to
seed the next eligible point, whether or not independent verification of that
point succeeded. The seed's trajectory and element controls are interpolated
onto the next point's mesh and shifted to its departure state. If the seed
cannot be read, the Lambert seed is used instead.

Grid solves use mesh continuation before the requested mesh: solve at 4-element
increments below the requested mesh, each with at most 1000 iterations and one
initial guess. A stage with `status="optimized"` seeds the next stage. If a
coarse stage does not optimize, continuation stops and the requested-mesh solve
still runs, seeded by the last successful coarse or neighboring grid solution
when one exists. The requested-mesh solve uses the request's iteration and
initial-guess settings. Single-transfer optimization does not apply this grid
continuation workflow.

## 7. Acceptance and independent verification

A solver result is accepted by the optimizer only if IPOPT reports success and
all of these checks pass:

- Maximum absolute NLP equality residual and inequality violation no greater
  than \(10^{-7}\) in scaled NLP units;
- Terminal position residual no greater than 0.01 km;
- Terminal velocity residual no greater than \(10^{-5}\) km/s;
- Mass at checked samples not below dry mass;
- Minimum sampled clearance margin no worse than \(-10^{-3}\) km.

An IPOPT `Infeasible_Problem_Detected` termination is not proof that the
physical transfer is impossible. In grid results this termination is labeled
`infeasible`; other unsuccessful solver terminations remain failed optimization
results.

Independent verification validates the piecewise control history and
propagates with TudatPy using the configured point-mass gravity and ephemerides.
It separately checks trajectory, terminal state, mass, and clearance results.
The verification tolerances are request defaults and are distinct from the NLP
acceptance thresholds. A successful optimizer result alone does not imply
independent verification passed.

## 8. Scope and limitations

The formulation assumes fixed departure and arrival epochs, a fixed departure
state, a free arrival true anomaly on the specified target orbit, prescribed
ephemerides, Newtonian point-mass gravity, and piecewise-constant controls. It
does not include atmospheric forces, finite body shape, shadowing, thermal or
engine warm-up constraints, or discrete engine switching. Lambert's problem is
used only to construct an initial guess; it is not the transfer optimizer.
