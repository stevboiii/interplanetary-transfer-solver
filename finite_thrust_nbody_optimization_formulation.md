# Finite-Thrust N-Body Trajectory Optimization

This document describes the formulation and solve workflow implemented by
`backend/app/optimization.py`, `backend/app/multiphase.py`,
`backend/app/phases/`, `backend/app/optimization_grid.py`, and
`backend/app/verification.py`. It records current behavior; it is not a proposal
for a different formulation.

Two transcriptions are implemented. Transfers that start and end at the same
body use the single-phase Cartesian transcription of Sections 1 to 8.
Interplanetary transfers (departure body different from arrival body) use the
multi-phase low-thrust transcription of Section 9, which shares the problem
definition, propulsion model, screening (Section 5a) and verification
philosophy but replaces the dynamics, mesh, seed and acceptance rules.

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

This control model is the single-phase transcription's. The multi-phase
cruise phase H uses a throttle times a unit direction instead
(Section 9.4), which removes the cone and its degeneracy at coast.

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
settings; they do not alter the physical objective or constraints. The
multi-phase transcription relaxes the acceptable-level settings (Section 9.7).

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

This section applies to the single-phase transcription (same-body transfers).
The first attempt uses a linear state guess between the departure state and a
target-orbit state, with a control guess. It is an initialization heuristic,
not a feasible solution of the full NLP. Additional requested initial guesses
use alternative phase/control seeds. Interplanetary transfers use the seed of
Section 9.6.

For grid points, the optimizer result with `status="optimized"` nearest in the
grid (Section 9.6) is used to seed the next eligible point, whether or not independent verification of that
point succeeded. The seed's trajectory and element controls are interpolated
onto the next point's mesh and shifted to its departure state. If the seed
cannot be read, the linear guess is used instead.

Grid solves use mesh continuation before the requested mesh: solve at 4-element
increments below the requested mesh, each with at most 1000 iterations and one
initial guess. A stage with `status="optimized"` seeds the next stage. If a
coarse stage does not optimize, continuation stops and the requested-mesh solve
still runs, seeded by the last successful coarse or neighboring grid solution
when one exists. The requested-mesh solve uses the request's iteration and
initial-guess settings. Single-transfer optimization does not apply this grid
continuation workflow, and interplanetary grid points skip it: each is solved
directly by the multi-phase transcription, seeded first from its nearest
solved neighbour (Section 9.6).

## 7. Acceptance and independent verification

This section applies to the single-phase transcription. The multi-phase
acceptance rules and verification checks are in Section 9.8.

A solver result is accepted by the optimizer only if IPOPT reports success and
all of these checks pass:

- Maximum absolute NLP equality residual and inequality violation no greater
  than \(10^{-7}\) in scaled NLP units;
- Terminal position residual no greater than 0.01 km;
- Terminal velocity residual no greater than \(10^{-5}\) km/s;
- Mass at checked samples not below dry mass;
- Minimum sampled clearance margin no worse than \(-10^{-3}\) km.

An IPOPT `Infeasible_Problem_Detected` termination is not proof that the
physical transfer is impossible. In grid results such a point is `failed`,
with a `reason` saying that IPOPT converged to a point of local infeasibility
from this initial guess and that a feasible transfer is not ruled out. A grid
point is `infeasible` only when the optimizer itself says so (screening, or a
converged minimum-thrust stage needing more than the available thrust). IPOPT reaches this status from its restoration phase, which minimizes
constraint violation with added slack variables. The `inf_pr` and `inf_du` of
the last reported iterations then describe that restoration problem, so small
values (for example \(10^{-8}\)) mean restoration converged to a local minimum
of the violation. They do not mean the original constraints hold; the defect
diagnostics of the final iterate show which rows remain violated.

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
engine warm-up constraints, or discrete engine switching. Lambert's problem
appears only in the multi-phase initial guess (the blended cruise bridge of
§9.6); it is never imposed as a constraint.

### 8.1 Endpoint orbits and the single-phase mesh

The single-phase transcription uses one uniform time mesh of at most 40
elements. For an interplanetary low-thrust transfer each element would span
days to weeks while the parking and target orbits have periods of hours, so
one degree-3 polynomial with one constant thrust vector cannot follow the
hundreds of revolutions inside the first and last elements, and the collocation
defects there cannot vanish. In addition, the default 1.1 R clearance radius
lies above a 300 km parking orbit, so the first element's interior samples were
infeasible by construction. IPOPT then reported `Infeasible_Problem_Detected`
or `Maximum_Iterations_Exceeded` with small but persistent `inf_pr` and
`inf_du`. Interplanetary transfers therefore use Section 9; the single-phase
transcription is kept for same-body transfers.

## 9. Multi-phase low-thrust formulation (interplanetary transfers)

The first release supports low-thrust engines only: request validation rejects
an interplanetary request whose maximum thrust-to-weight ratio
\(\bar T_{\max}/(m_0 g_0)\) exceeds \(10^{-2}\). Overall \(t_0\) and \(t_f\)
are fixed; the internal phase boundary times are free.

| Phase | State | Independent variable | Dynamics |
|---|---|---|---|
| E escape spiral | departure-body-centered mean MEE \((p,f,g,h,k)\) and mass | normalized time, free duration \(\Delta t_E\) | orbit-averaged Gauss equations, central gravity |
| H n-body | barycentric \(\mathbf r,\mathbf v\), mass, elapsed time | generalized Sundman variable, free length \(S\) | full point-mass n-body (Section 2) |
| C capture spiral | arrival-body-centered mean MEE and mass | normalized time, free duration \(\Delta t_C\) | orbit-averaged Gauss equations, central gravity |

**Deviation from the earlier five-phase plan.** The plan had separate
Sundman-regularized escape-exit and capture-entry phases (E2, C2) between the
spirals and a time-meshed cruise. Those phases would have used the same n-body
dynamics as the cruise in a different frame, so they are merged into H. H uses
a generalized Sundman variable that adapts the step to the locally dominant
body (Section 9.4). This removes two phase junctions while keeping
per-revolution resolution near both planets.

### 9.1 Modified equinoctial elements

\[
p=a(1-e^2),\quad f=e\cos(\omega+\Omega),\quad g=e\sin(\omega+\Omega),\quad
h=\tan\tfrac i2\cos\Omega,\quad k=\tan\tfrac i2\sin\Omega,\quad
L=\Omega+\omega+\nu .
\]

The conversions to and from Cartesian states (`backend/app/phases/mee.py`) use
the equinoctial basis
\(\hat{\mathbf f}=(1-k^2+h^2,\,2hk,\,-2k)/s^2\),
\(\hat{\mathbf g}=(2hk,\,1+k^2-h^2,\,2h)/s^2\), \(s^2=1+h^2+k^2\):
\(\mathbf r=\frac{p}{w}(\cos L\,\hat{\mathbf f}+\sin L\,\hat{\mathbf g})\),
\(\mathbf v=\sqrt{\mu/p}\,[-(\sin L+g)\hat{\mathbf f}+(\cos L+f)\hat{\mathbf g}]\),
\(w=1+f\cos L+g\sin L\). Retrograde equatorial orbits (\(i=180^\circ\)) are
singular and are not supported.

With a radial-transverse-normal thrust acceleration \(\boldsymbol\Delta\), the
Gauss variational equations are
\(\dot{\mathbf x}=\sqrt{p/\mu}\,B(\mathbf x,L)\boldsymbol\Delta\) for
\(\mathbf x=(p,f,g,h,k)\), with the standard rows

\[
\begin{aligned}
B_p&=(0,\ 2p/w,\ 0),\\
B_f&=\left(\sin L,\ \tfrac{(w+1)\cos L+f}{w},\ -\tfrac{(h\sin L-k\cos L)g}{w}\right),\\
B_g&=\left(-\cos L,\ \tfrac{(w+1)\sin L+g}{w},\ \tfrac{(h\sin L-k\cos L)f}{w}\right),\\
B_h&=\left(0,\ 0,\ \tfrac{s^2\cos L}{2w}\right),\qquad
B_k=\left(0,\ 0,\ \tfrac{s^2\sin L}{2w}\right),
\end{aligned}
\]

and \(\dot L=\sqrt{\mu p}\,(w/p)^2+\sqrt{p/\mu}\,(h\sin L-k\cos L)\Delta_n/w\).

### 9.2 Averaged spiral dynamics

Over one Keplerian revolution the slow elements change little, so phases E and
C integrate the orbit-averaged rates

\[
\langle\dot{\mathbf x}\rangle=
\frac{\sum_{j}\dot{\mathbf x}(L_j)\,w_j^{-2}}{\sum_j w_j^{-2}},
\qquad L_j=\frac{2\pi j}{N_L},\ j=0,\dots,N_L-1,\ N_L=20,
\]

which is the time average \(\frac1P\oint\dot{\mathbf x}\,dt\) with
\(dt=dL/\dot L_{\rm Kepler}\), \(\dot L_{\rm Kepler}\propto w^2\), evaluated
by the trapezoidal rule. That rule converges spectrally for these periodic
integrands. Mass flow is constant over a revolution. Only the central body's
gravity is modeled in E and C: solar and third-body perturbations, and the
body's oblateness, are neglected there. This is an explicit approximation,
bounded by the switch criterion of Section 9.3.

**Steering.** Each spiral element \(k\) holds a throttle \(\sigma_k\in[0,1]\),
a variable-engine command \(c_k\) when relevant, and steering weights
\(\boldsymbol\lambda_k\in\mathbb R^5\) with \(\|\boldsymbol\lambda_k\|=1\).
At each true longitude the thrust direction is the locally optimal direction
for that weighted combination of element rates:

\[
\mathbf d(L)=\lambda_p\frac{B_p}{p}+\lambda_fB_f+\lambda_gB_g+\lambda_hB_h+\lambda_kB_k,
\qquad
\mathbf u(L)=\frac{\mathbf d}{\sqrt{\|\mathbf d\|^2+\epsilon_s^2}},\ \epsilon_s=10^{-3},
\]

and \(\boldsymbol\Delta=\sigma_k\bar T(c_k)/(1000m)\,\mathbf u(L)\). Unlike a
constant RTN direction, this family can change inclination and node on a
circular orbit, because the normal component follows the sign of
\(\cos L\) or \(\sin L\). Tangential steering is \(\boldsymbol\lambda=(\pm1,0,0,0,0)\).

**Fast angle.** The averaged model does not track the true longitude, so the
longitude at the E→H and H→C boundaries is a free decision variable. For a
near-circular spiral this is consistent with the physics: starting the thrust
up to one parking-orbit period later rotates the whole spiral about the orbit
normal, which reaches any end longitude for a delay of at most one parking
period (about 90 minutes in low Earth orbit). For the same reason the user's
initial true anomaly only sets the initial fast angle and has negligible
effect on the transfer.

**Scaling.** E uses length unit \(p_D\) (departure semilatus rectum) and time
unit \(\sqrt{p_D^3/\mu_D}\); C uses the target \(p_A\) and
\(\sqrt{p_A^3/\mu_A}\). States are \((p/\ell,f,g,h,k,m/m_0)\). The phase
duration is \(\Delta t=\Delta t_{\rm seed}\,\hat d\) with \(\hat d\geq0.01\).

**Bounds.** \(\sigma_k\in[0,1]\), \(c_k\in[0,1]\), and
\(\boldsymbol\lambda_k\in[-1,1]^5\). The normalization
\(\|\boldsymbol\lambda_k\|=1\) alone leaves its tangent directions unbounded in a
Newton step, so the box keeps the steps bounded.

**Mesh.** Each spiral uses `spiral_mesh_elements` (default 12, range 4–40)
equal elements in normalized time with degree-3 Radau collocation.

### 9.3 Switch orbits and spiral boundary conditions

A spiral ends (E) or starts (C) where the mean orbit reaches the switch
semilatus rectum

\[
p_{sw}=\min\!\left(\sqrt{\frac{\varepsilon\,\mu}{a_{T,\max}}},\ 0.1\,r_{SOI}\right),
\qquad a_{T,\max}=\frac{\bar T_{\max}}{1000\,m_{dry}},
\]

where \(\varepsilon\) is `spiral_switch_ratio` (default 0.01, maximum 0.05). At
\(p_{sw}\) thrust is at most \(\varepsilon\) times local gravity, so the
velocity change per revolution is at most about \(2\pi\varepsilon\) of the
orbital speed. \(r_{SOI}=d(\mu/\mu_{sun})^{2/5}\) uses the body's heliocentric
distance at \(t_0\). A spiral phase is omitted when \(p_{sw}<1.2\) times the
endpoint orbit's apoapsis radius (thrust too high for averaging) or when the
endpoint body is the Sun. H then starts on the fixed departure state, or ends
on the target orbit with a free anomaly in \([0,2\pi]\) as in Section 3.

Boundary conditions:

- E start: \((p,f,g,h,k)\) equal the departure orbit's elements and
  \(m=m_0\).
- E end: \(p=p_{sw,D}\).
- C start: \(p=p_{sw,A}\).
- C end: \((p,f,g,h,k)\) equal the target orbit's elements; \(L\) is free.
  This is the multi-phase form of the free arrival anomaly.
- The eccentricity is bounded, \(f^2+g^2\leq e_{\max}^2\), with
  \(e_{\max}=\max(0.7,\min(0.95,e_{\rm endpoint}+0.1))\), to keep the
  20-node average accurate.

**Clearance (per-phase Approach A).** The default clearance radius
\(1.1R\) lies above common parking orbits (\(6678<7016\) km for a 300 km Earth
orbit). The spiral is therefore required to keep its osculating periapsis
above

\[
r_{clear}=\min\!\left(0.995\,r_{p,\rm endpoint},\ \kappa_{body}R\right),
\]

that is, it may not dip below (almost) its own endpoint orbit. Periapsis
\(p/(1+e)\geq r_c\) is imposed as the pair

\[
p-r_c\geq0,\qquad (p-r_c)^2-r_c^2(f^2+g^2)\geq0,
\]

in phase units, at every node and collocation point except the fixed E initial
node and the C terminal node. The direct form with
\(e=\sqrt{f^2+g^2+\epsilon^2}\) has curvature of order \(1/\epsilon\) on circular
orbits, which is where spirals start and end, and it destabilized IPOPT. The
0.5% relief avoids a zero-slack constraint next to the fixed nodes. Third-body clearance is not checked in E and C, which stay deep
inside the endpoint body's sphere of influence.

### 9.4 Regularized n-body phase H

H uses the gravity model of Section 2 (all force bodies as point masses).
Its control on element \(k\) is a throttle \(\sigma_k\in[0,1]\) and a unit
direction \(\mathbf d_k\) with \(\mathbf d_k^T\mathbf d_k=1\) (an equality
row labelled `thrust_direction_normalization`), so that

\[
\mathbf a_T=\frac{\bar T(c_k)}{1000m}\,\sigma_k\mathbf d_k,
\qquad
\dot m=-\frac{\bar T(c_k)}{I_{sp}(c_k)g_0}\,\sigma_k .
\]

Delivered thrust and propellant flow are the same \(\sigma_k\), exactly as in
the spirals (throttle times unit-norm steering weights). The control history
reports \(\sigma_k\) as the activity fraction and \(\mathbf d_k/\|\mathbf d_k\|\)
as the direction; `maximum_direction_norm_error` reports
\(\max_k|\|\mathbf d_k\|-1|\) (at most \(10^{-7}\) at an accepted point).

This replaced the throttle cone \(\sigma_k^2\geq\|\mathbf u_k\|^2\) of the
single-phase model. At a coast element (\(\sigma_k=\mathbf u_k=0\)) the cone
row has a zero gradient, so its multiplier is undetermined and the KKT system
is degenerate; with the bound \(\sigma_k\geq0\) also active, no constraint
qualification holds there. A smoothed cone
\(\sigma_k+\epsilon\geq\sqrt{\|\mathbf u_k\|^2+\epsilon^2}\) would restore the
gradient but admits \(\|\mathbf u_k\|\) up to \(\sigma_k+\epsilon\): thrust
not paid for by propellant. Over a cruise burning about 170 kg that is about
0.017 kg for \(\epsilon=10^{-4}\), above the 0.01 kg mass tolerance of
independent verification. The unit-direction form is exact and every
constraint keeps a nonzero gradient; what remains at a coast element is a free
direction \(\mathbf d_k\), which the steering-smoothness term of Section 9.7
pins. Time is a state. The independent variable \(s\) obeys

\[
\frac{dt}{ds}=g(\mathbf r,t)=\left(\sum_{b\in\mathcal B}\frac{\mu_b}{\|\mathbf r-\mathbf r_b(t)\|^3}+\frac{1}{T_{cap}^2}\right)^{-1/2},
\]

the local dynamical time scale (seconds per radian of local mean motion). Near
a planet it equals the classical Sundman \(r^{3/2}/\sqrt{\mu}\), so a fixed
\(s\)-step gives a fixed fraction of a revolution. In heliocentric cruise it
becomes the solar time scale, capped by \(T_{cap}\) (below). With
\(\tau=s/S\in[0,1]\) and \(S\) a decision variable (\(\hat S\geq0.05\) of its
seed value),

\[
\frac{d\mathbf X}{d\tau}=S\,g(\mathbf r,t)\,
\left(\mathbf v,\ \mathbf a_g+\mathbf a_T,\ \dot m,\ 1\right).
\]

Body states inside the NLP come from cubic B-splines of the SPICE ephemeris
(6-hour knots over \([t_0,t_f]\), `backend/app/phases/nbody.py`), so they can
be evaluated and differentiated at the variable node times. Scaling:
\(\hat{\mathbf r}=\mathbf r/10^6\) km, \(\hat{\mathbf v}=\mathbf v/(1\) km/s\()\),
\(\hat m=m/m_0\), \(\hat t=(t-t_0)/10^6\) s. The NLP tolerance \(10^{-7}\) is
then 0.1 km, 0.1 mm/s, \(10^{-7}m_0\) and 0.1 s.

Controls are bounded by \(\sigma_k\in[0,1]\) and \(\mathbf d_k\in[-1,1]^3\)
in addition to the normalization. The normalization alone leaves directions
tangent to the unit sphere free in a Newton step, so the box keeps early steps
bounded (with the earlier cone, steps without such a box reached magnitudes
above 10).

Clearance in H uses the full Section 3 radii for every force body with no
exemptions, as \(d_b/(\kappa_bR_b)-1\geq0\) at every node and collocation
point. Mass is bounded below by dry mass at the same points.

### 9.5 Phase links and the n-body mesh

- E→H: \(\mathbf r_H(0)=\mathbf r_D(t_0+\Delta t_E)+\mathbf r(\mathbf x_E(1),L_{EH})\),
  likewise for velocity, \(m_H(0)=m_E(1)\), \(t_H(0)=t_0+\Delta t_E\). The
  mean elements are used as osculating elements at the switch; the
  difference is \(O(\varepsilon)\).
- H→C: \(\mathbf r_H(1)=\mathbf r_A(t_f-\Delta t_C)+\mathbf r(\mathbf x_C(0),L_{HC})\),
  likewise for velocity, \(m_C(0)=m_H(1)\), \(t_H(1)=t_f-\Delta t_C\).
- Link rows are scaled in H units.
- The boundary longitudes \(L_{EH}\) and \(L_{HC}\) are bounded to their seed
  value \(\pm1.5\pi\). This covers every angle and limits Newton steps in these
  strongly nonlinear variables.

The H mesh is non-uniform in \(\tau\) and is fixed from the seed. Element
boundaries are placed along the seed so that each element covers at most
\(2\pi/n_{rev}\) of \(s\), where \(n_{rev}\) is `elements_per_revolution`
(default 8, range 4–16), at most a change of 0.4 in \(\ln g\), and at most a
change of \(0.5\bar T\) in the seed's required thrust vector. The second
rule refines the transition from planet-dominated to Sun-dominated motion,
where \(g\) grows by two orders of magnitude within one revolution-sized
\(s\)-interval and \(t(s)\) is not polynomial-like. The third rule lets the
piecewise-constant thrust follow the seed bridge's thrust profile. Without it,
a 32-day cruise element spanning a bridge blend left velocity defects of
4 km/s in the seed, and IPOPT's first steps diverged. \(T_{cap}\) is the seed's
heliocentric bridge duration divided by
`mesh_elements`\(\cdot 2\pi/n_{rev}\), so the cruise keeps about
`mesh_elements` elements away from thrust transitions. The element count is
capped at 400 by enlarging all three limits by 25% until it fits. Each
element's seed thrust is the time average of the seed's required thrust over
the element (9 samples, trapezoid rule).

### 9.6 Seed

- E: the averaged dynamics integrated forward from the departure elements with
  tangential steering at throttle 0.95 until \(p=p_{sw,D}\). This is an
  Edelbaum spiral, which matches the rocket equation with
  \(\Delta v=v_c(p_D)-v_c(p_{sw})\).
- C: the same, integrated backward from the target elements with retrograde
  steering. The final mass is estimated from an Edelbaum budget: the
  heliocentric Edelbaum \(\Delta v\) plus the tails' \(v_c(p_{sw})\) plus the
  capture spiral.
- H: three pieces.
  - A tangential-thrust escape tail, integrated planet-relative
    (two-body plus thrust) from the E end state at longitude 0 to zero orbital
    energy.
  - A retrograde capture tail, integrated backward from the C start state
    to zero energy.
  - A heliocentric bridge between the two tail ends over the span
    \(\Delta t_B\). Two shapes are built, and the one with the smaller peak
    required acceleration (sampled at 200 points) is used:
    - Blended Lambert: the prograde zero-revolution Lambert arc between the
      two tail-end positions in \(\Delta t_B\) (long way when the prograde
      transfer angle exceeds \(\pi\)). Over the first and last 30% of the span
      it is blended into the Kepler arcs of the tail end states, with a
      quintic smoothstep weight \(w\):
      \(\mathbf r=\sum_i w_i\mathbf r_i\), so
      \(\ddot{\mathbf r}=\sum_i(w_i\ddot{\mathbf r}_i+2\dot w_i\dot{\mathbf r}_i+\ddot w_i\mathbf r_i)\).
      Thrust is needed only in the blends, about
      \(1.9\,\Delta v_\infty/(0.3\,\Delta t_B)\) at each end.
    - Cubic Hermite: a curve in heliocentric cylindrical coordinates in the
      departure orbit plane, with the angle unwrapped so that its mean rate
      matches the endpoint rates. This is the fallback when the Lambert
      problem fails or needs a larger peak.
  - The bridge's thrust is the shape's required acceleration minus solar
    gravity. It is not clipped to the engine; Section 9.7 absorbs the excess.
  - The n-body throttle is seeded at \(\min(1,\|\mathbf u_k\|)\) and the
    direction at \(\mathbf u_k/\|\mathbf u_k\|\), where \(\mathbf u_k\) is the
    element's seed thrust divided by the engine thrust and by the stage-1
    seed multiplier. On ballistic seed arcs (\(\|\mathbf u_k\|\leq10^{-9}\))
    the direction is the seed velocity direction. (The earlier cone model
    needed a throttle seed of \(\|\mathbf u_k\|+0.3\) because its row had a zero
    gradient at \(\mathbf u_k=0\); the unit-direction form has no such row.)
    With fixed epochs and poor planetary phasing, every shape needs far more
    than the engine. For example, a 405-day cruise that must cover 182° of
    heliocentric longitude needs about 16 km/s of impulsive \(\Delta v\). Stage 1
    then correctly reports \(k^*>1\).
- \(s(t)\) along the seed is integrated with steps of \(0.02\,g\).
- Additional `initial_guess_count` attempts use boundary longitudes \(\pi\)
  and \(\pi/2\).

**Neighbouring grid point.** In a porkchop grid each point is first tried
from the solution of its nearest already-solved point (fewest window steps;
ties prefer the same departure epoch, then the most recent point). Every
optimized multi-phase result carries `warm_start_data`: the scaled node and
collocation states, steering weights, throttles, commands and durations of the
spiral phases, and the boundary longitudes \(L_{EH}\), \(L_{HC}\). The grid
keeps it server side (it is removed from the point sent to the browser).

A neighbour fits when the transcription, initial mass, bodies, spiral mesh
sizes, spiral length units (the endpoint orbits) and engine kind match. The E
and C seeds of the first attempt are then the neighbour's spirals (mean
elements and masses interpolated over its nodes, its durations), the boundary
longitudes are the neighbour's, and the H seed (Section 9.6 above) and its
mesh are built as usual between those spiral end states. Inside the NLP the
spiral nodes, collocation states, weights (renormalized) and throttles are set
to the neighbour's values. So the seed is as consistent as the cold seed in H
and starts the spirals, where most of the iterations are spent, at a solved
neighbour. In an Earth–Mars test this seed's largest scaled defect was 0.73
against 0.88 for the cold seed, with exact phase links.

The n-body states are not taken from the neighbour. Mapping them to new
epochs (rotation about the orbit normal, radius scaling, time stretch,
body-relative motion inside each sphere of influence) left defects of 5 to 70
scaled units wherever the mapped path crossed from the heliocentric to the
body-relative mapping, worse than the cold seed.

If the neighbour-seeded attempt yields an accepted transfer, the cold seed
of guess 0 is skipped; otherwise it runs as well. Further `initial_guess_count`
guesses always run from cold seeds.

### 9.7 Thrust continuation

Low-thrust seeds are rarely dynamically feasible. In particular, the Hermite
bridge typically needs two to five times the available thrust. Each attempt
therefore solves two NLPs:

1. **Minimum-thrust stage.** Thrust acceleration and mass flow in phase H are
   both multiplied by a decision variable \(k\geq0.9\): an engine with \(k\)
   times the thrust at the same specific impulse. The spirals use the
   real engine, because their seeds are exact integrations at 0.95 throttle and
   are already consistent. The objective is \(\min\ k\). The seed sets \(k\) to 1.1 times its largest
   thrust demand, so the seed's thrust is attainable. If the converged
   \(k^*>1+10^{-6}\), no transfer exists for this time of flight in the
   neighborhood of the seed. The result is `infeasible`, and its `reason`
   states the thrust multiple required. The floor 0.9 ends the stage once a
   transfer with a 10% thrust margin is found. Stage 1 does not need the true
   minimum thrust, and without the floor IPOPT spent hundreds of iterations
   refining \(k\) below 1 at a barrier parameter of \(10^{-8}\). The objective
   has no mass term. A tiebreak \(-0.01\,\hat m_f\) made the stage a
   fuel-optimal solve once \(k\) reached the floor, which duplicated stage 2
   and converged as slowly.
   An IPOPT iteration callback (`FeasibleThrustStop`) ends the stage at the
   first iterate that satisfies every constraint to \(10^{-7}\) with
   \(k\leq1+10^{-6}\). The termination status is then
   `User_Requested_Stop`, and the attempt's `stopped_at_feasible_thrust` is
   true. The callback compares the constraint values \(g\) that IPOPT
   passes it with their constant bounds and reads \(k\) from \(x\); it does
   not re-evaluate the NLP. In the Earth–Mars test, IPOPT otherwise kept iterating with
   \(k\approx0.92\) and primal violation \(3\times10^{-8}\) because the dual
   residual stayed near \(10^2\).
   If IPOPT stops without converging but the last iterate satisfies every
   constraint to \(10^{-7}\), that iterate is kept. With \(k\leq1\) it
   seeds stage 2. With \(k>1\) the result is `failed`, and its `reason`
   gives the thrust multiple reached and says that a lower multiple was not
   ruled out.
2. **Maximum-mass stage.** \(k=1\) and \(\min -\hat m_f\), warm-started from
   stage 1 with the n-body throttles multiplied by \(k^*\). Delivered thrust
   \(k^*\sigma\bar T\mathbf d\) and mass flow are unchanged, so the warm start
   reproduces the stage-1 trajectory exactly and is feasible. (Since
   \(k\le1+10^{-6}\), \(k^*\sigma\) is clipped to 1; the change is below
   the feasibility tolerance.)

   **Stage-1 fallback.** If stage 2 ends with a final iterate that fails the
   acceptance checks of Section 9.8 (observed: a stage 2 that drifted to
   primal violation \(0.47\) by the iteration limit), the acceptance checks
   are applied to the stage-2 warm start instead, i.e. the stage-1 transfer at
   \(k=1\). If it passes, it is returned with optimality `not_proven`,
   `candidate_source` `minimum_thrust_stage` on the attempt, and a `reason`
   saying that its final mass was not optimized. It is verified like any
   other result.

**Steering smoothness.** Both stages add to the objective

\[
\rho\Big(\sum_k\|\mathbf d_{k+1}-\mathbf d_k\|^2
+\sum_{P\in\{E,C\}}\sum_k\|\mathbf w^P_{k+1}-\mathbf w^P_k\|^2\Big),
\qquad \rho=10^{-6},
\]

over neighbouring elements of the H directions and of the spiral steering
weights. Where the engine coasts, the steering does not affect the dynamics,
so without this term those directions are flat in the Lagrangian; IPOPT then
drifted along them. In one Earth–Mars point it took full steps for thousands of
iterations while the primal violation grew about ninefold per step and snapped
back every five iterations, with the dual residual pinned at
\(2\times10^{-4}\), above both \(10\mu\) and the acceptable tolerance. The
largest remaining residual there was a spiral steering normalization row. The
term pins coasting directions to their neighbours. Its value is reported per
attempt as `steering_smoothness_penalty` (scaled objective units, where
\(10^{-6}\) corresponds to \(10^{-6}m_0\) of final mass in stage 2), and its
effect on final mass is below the reported precision.

Both stages use the IPOPT settings of Section 5. Stage 2 enables CasADi's
`detect_simple_bounds`, so single-variable rows reach IPOPT as variable bounds
that every iterate satisfies. Stage 1 disables it: with simple-bound detection
the iteration callback received arrays whose sizes did not match its declared
\(x\) and \(g\) sizes, an out-of-bounds read that crashed the process
(access violation) depending on memory layout. Stage-1 diagnostics are
reported under the attempt's `continuation`.

**Acceptable-level termination.** At a maximum-mass optimum the engine coasts
on some elements. There the steering does not affect the dynamics (and, with
the earlier H cone \(\sigma^2-|\mathbf u|^2\ge0\), a row had zero gradient),
so the KKT system is degenerate. The H control model and the steering
smoothness term above address the cause; acceptable-level termination remains
the safeguard. IPOPT then stalls with
full steps, a primal violation near \(10^{-10}\) and a dual residual pinned
just above \(10\,\mu\), so \(\mu\) never decreases (observed: dual residual
\(1.96\times10^{-5}\) at \(\log_{10}\mu=-5.73\) for thousands of iterations).
Both stages therefore end at an acceptable point after 15 consecutive
iterations with overall scaled NLP error at most \(10^{-4}\), constraint
violation at most \(10^{-7}\) (the feasibility requirement itself),
complementarity at most \(10^{-5}\), and relative objective change at most
\(10^{-7}\) per iteration. The status is then `Solved_To_Acceptable_Level`.

### 9.8 Acceptance, outputs and verification

**Acceptance.** A stage-2 result is accepted when all of these hold:

- The maximum scaled equality residual and inequality violation are at most
  \(10^{-7}\) in each phase's local units (Sections 9.2 and 9.4).
- Sampled mass is not below dry mass.
- The clearance margin is at least \(-10^{-3}\) km. In H this covers all
  bodies; in the spirals it is the periapsis margin.

Terminal residuals are reported in physical units but are not separate
thresholds, because the terminal rows are already scaled in local units.

IPOPT convergence is not itself an acceptance condition: the checks above are
applied to the final iterate whatever the termination status, so a feasible
transfer is not discarded because IPOPT stopped at its iteration limit. Its
optimality is reported as `solver.optimality`: `optimal`
(`Solve_Succeeded`), `acceptable` (`Solved_To_Acceptable_Level`) or
`not_proven` (any other status). A `not_proven` result has
`optimization_status` `feasible_unconverged` and a `reason` saying that a
higher final mass may exist.

**Grid labels after verification.** An accepted result that fails TudatPy
verification is the grid status `unverified` (feasible false). It keeps its
optimizer final mass and propellant, its trajectory and the verification
checks, and its `reason` names the failed checks. The porkchop plot shades it
on the same colour scale as verified points and outlines it in red.

**Outputs.**

- `trajectory`: barycentric samples, each tagged with its `phase` and its
  `representation`.
  - Spiral samples (`mean_elements`) are positioned with a mean longitude
    integrated from the boundary longitude. They are for display only.
  - n-body samples (`osculating_cartesian`) come from the collocation
    polynomials.
- `control_history`: per-element segments. Spiral segments carry
  `steering_weights` and a null `thrust_direction`; n-body segments carry an
  inertial direction.
- `phases`: boundary times, the node elements and masses, the boundary
  longitudes, and the n-body start and end states.
- `arrival_phase`: the target-orbit true anomaly implied by the final mean
  longitude. It is free and only approximate.

**Verification** (`TrajectoryVerifier._verify_multiphase`):

- **Spirals.** The osculating Gauss equations, including \(\dot L\), are
  integrated with CVODES (relative tolerance \(10^{-10}\)) under the
  element-wise steering law. E starts from the departure orbit and the user's
  true anomaly; C starts from its start elements and boundary longitude. The
  end \(p\) must match within a relative `spiral_element_tolerance` (default
  0.02), and \(f,g,h,k\) within the same absolute value. Mass must match within
  `mass_tolerance_kg`, and the osculating periapsis must stay above the
  clearance radius. The fast angle is not compared.
- **n-body phase.** TudatPy propagates the optimizer's H start state with the
  piecewise-constant thrust over the H time span. The result is compared with
  the H samples (trajectory tolerances) and the H end state (terminal
  tolerances), and checked for clearance against every body.
- **Mass.** Final mass is checked against integrating the whole control
  history.
