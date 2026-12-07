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
\(\mathbf{u}_k\) and a scalar throttle \(\sigma_k\), constrained by

\[
0\leq\sigma_k\leq 1,\qquad
\sigma_k^2-\mathbf{u}_k^T\mathbf{u}_k\geq 0.
\]

The direction of \(\mathbf{u}_k\) is the thrust direction and its norm is the
delivered thrust fraction; \(\sigma_k\) is the throttle that sets propellant
flow. There is no separate unit-direction variable or unit-norm equality, so a
coast element may use \(\mathbf{u}_k=0,\ \sigma_k=0\). Because final mass is
maximized, an optimal solution has \(\sigma_k=\|\mathbf{u}_k\|\); any remaining
gap is reported as `maximum_throttle_slack` (propellant spent without thrust).
This is a continuous relaxation; the optimizer does not select discrete engine
on/off modes or enforce a nonzero minimum throttle.

The throttle slack replaces an earlier smoothed-norm mass flow,
\(\dot m\propto\sqrt{\mathbf{u}_k^T\mathbf{u}_k+\epsilon_u^2}\) with
\(\epsilon_u=10^{-6}\). That form has curvature of order \(1/\epsilon_u\) at
\(\mathbf{u}_k=0\), exactly where coast arcs sit, and IPOPT stalled there with
many backtracking line-search steps and growing dual infeasibility. With the
slack, every constraint and the dynamics are smooth, and mass flow is linear in
\(\sigma_k\).

For a constant-performance engine, \(\bar T\) and \(I_{sp}\) are the request's
fixed thrust and specific impulse. For a variable-performance engine, a command
\(c_k\in[0,1]\) selects thrust and specific impulse using piecewise-linear
interpolation over uniformly spaced normalized command values. The physical
acceleration and implemented mass-flow model on element \(k\) are

\[
\mathbf{a}_T=\frac{\bar T(c_k)}{1000m}\mathbf{u}_k,
\qquad
\dot m=-\frac{\bar T(c_k)}{I_{sp}(c_k)g_0}\,\sigma_k,
\]

where \(g_0=9.80665\,\mathrm{m/s^2}\) and the factor 1000 converts N/kg to
km/s\(^2\). Reported control history uses \(\|\mathbf{u}_k\|\) as its activity
fraction, so independent propagation uses the delivered thrust; at an optimal
solution this equals \(\sigma_k\) to within the reported throttle slack.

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
is free and is subject to the dry-mass constraint. The arrival anomaly is
bounded to \([0,2\pi]\).

The terminal equality rows are expressed in arrival-local units rather than
the global state scale: position residual divided by \(a_A\) and velocity
residual divided by the target circular speed \(\sqrt{\mu_A/a_A}\). With a
global 1 AU length scale, the NLP feasibility tolerance of \(10^{-7}\) would
otherwise allow about 15 km of terminal position error, far looser than the
0.01 km acceptance check in Section 7.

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
position/velocity on the target orbit, the throttle bounds and throttle cone
\(\sigma_k^2\geq\mathbf{u}_k^T\mathbf{u}_k\), variable command bounds when
relevant, and the dry-mass bound.

Mass and distance path constraints are evaluated at every mesh node, every
collocation state, and three additional points per element at local coordinates
0.25, 0.5, and 0.75, except at the initial node. The initial node is fixed by an
equality, so path inequalities there would only duplicate it. In particular, an
inequality \(1-\hat m_0\geq0\) at a node whose mass is fixed to \(\hat m_0=1\)
has zero slack at every feasible point, which an interior-point method cannot
keep strictly positive. There is no upper mass bound \(m\leq m_0\): mass flow
is never positive, so the bound is implied by the dynamics, and keeping it made
it nearly active along every coast arc. These samples do not prove
continuous-time clearance between samples; independent trajectory verification
provides a separate propagation check.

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

Each attempt also reports `final_defect_diagnostics`, evaluated at the returned
iterate whether or not IPOPT succeeded. It gives the largest scaled equality
residual and its location, and, for position, velocity, and mass separately,
the worst residual in scaled and physical units. Each location names the
equality kind (`initial_state`, `terminal_orbit`, `collocation`, or
`continuity`), the element, the collocation point, and the state component.
IPOPT's `inf_pr` is an aggregate over its internally scaled problem and does
not identify where the infeasibility is.

## 5a. Pre-solve physical screening

Before any NLP is built (and before grid mesh continuation), an
interplanetary request is screened with a low-thrust Edelbaum estimate
(`backend/app/screening.py`):

\[
\Delta v_{est}=\underbrace{\sqrt{\mu_D/a_D}}_{\text{escape spiral}}
+\underbrace{\sqrt{v_1^2+v_2^2-2v_1v_2\cos\!\left(\tfrac{\pi}{2}\Delta i\right)}}_{\text{heliocentric}}
+\underbrace{\sqrt{\mu_A/a_A}}_{\text{capture spiral}},
\]

where \(v_1=\sqrt{\mu_{sun}/r_1}\), \(r_1\) is the departure body's heliocentric
distance at \(t_0\), \(v_2\) and \(r_2\) are the same quantities for the
arrival body at \(t_f\), and \(\Delta i\) is the angle between the two bodies'
heliocentric orbital planes. With margin \(\kappa=0.8\), the request is
rejected if

\[
\kappa\,\Delta v_{est}>g_0 I_{sp,\max}\ln\frac{m_0}{m_{dry}}
\quad\text{or}\quad
\min_{\text{operating points}}
\frac{m_0\left(1-e^{-\kappa\Delta v_{est}/(g_0I_{sp})}\right)}{\bar T/(g_0I_{sp})}
>t_f-t_0 .
\]

A rejected request returns `status="infeasible"`,
`optimization_status="screened"`, the reason, and the `screening` estimate, and
IPOPT is not run. This is an engineering screen, not a proof of
infeasibility. The margin keeps it from removing points the optimizer could
plausibly solve, and in the grid the reason is shown in place of a propellant
value. Same-body transfers are not screened. Solved results also report the
`screening` estimate.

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

### 8.1 Known limitation: endpoint orbits on a uniform mesh

The single-phase transcription uses one uniform mesh of at most 40 elements
over the whole transfer. For an interplanetary transfer each element spans days
to weeks, while a low parking or target orbit has a period of hours. One
degree-3 polynomial with one constant thrust vector cannot follow the hundreds
of revolutions inside the first or last element, so the collocation defects
there cannot vanish. IPOPT then reports `Infeasible_Problem_Detected` or
`Maximum_Iterations_Exceeded` even for missions that are physically possible.
For low-thrust engines the escape and capture are spirals of thousands of
revolutions, so the Lambert seed's n-body propagation through them is also
very slow. Section 9 specifies the reformulation that removes this limitation.

## 9. Planned multi-phase low-thrust formulation (not yet implemented)

The first release targets low-thrust engines only. The transfer will be split
into five phases with fixed overall \(t_0\) and \(t_f\) and free internal
boundary times \(t_0<t_1<t_2<t_3<t_4<t_f\):

| Phase | State | Independent variable | Scales |
|---|---|---|---|
| E1 escape spiral | departure-body-centered mean modified equinoctial elements \((p,f,g,h,k,L)\) and mass | time | parking-orbit radius and period |
| E2 escape exit | departure-body-centered Cartesian state and mass | Sundman \(dt=r^{3/2}ds\) | as E1 |
| H cruise | barycentric Cartesian state and mass (the current transcription) | normalized time | 1 AU and solar time unit |
| C2 capture entry | arrival-body-centered Cartesian state and mass | Sundman | target-orbit radius and period |
| C1 capture spiral | arrival-body-centered mean MEE and mass | time | as C2 |

- E1 and C1 use the Gauss variational equations in MEE, averaged over one
  revolution by Gauss–Legendre quadrature in true longitude. Each element holds
  constant RTN steering angles and throttle across many revolutions. These
  phases use central gravity only, and the neglect of third-body perturbations
  is stated explicitly.
- E1→E2 and C2→C1 switch where averaging stops being valid. Mean elements are
  converted to an osculating state at the switch, and this approximation is
  recorded.
- E2→H and H→C2 are at the sphere of influence, with continuity of barycentric
  position, velocity and mass.
- C1 ends on the target orbit elements with the arrival anomaly free.
- Each phase scales its constraints in local units. The Approach A exemption
  applies at the E1 initial point and the C1 terminal point only.
- Under averaging, the user's initial true anomaly only sets the initial
  fast angle.

This section becomes authoritative, and replaces Section 8.1, when the
implementation lands.
