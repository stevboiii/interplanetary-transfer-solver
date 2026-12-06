# Finite-Thrust N-Body Trajectory Optimization Formulation

**Purpose:** Define the finite-thrust, n-body transfer optimization
implemented by the current `optimization.py`, with the
departure/arrival-body collision-constraint exemption described in
Approach A.

**Status:** This document is a mathematical specification and
recommended formulation. It distinguishes the existing implementation
from the proposed Approach A modification. It is not a claim that the
current code already implements every recommended change.

------------------------------------------------------------------------

## 1. Problem definition

Given a departure epoch (t_0), arrival epoch (t_f), a departure body, an
arrival body, specified departure and target orbits, and a spacecraft
propulsion model, find a feasible finite-thrust trajectory that
maximizes final spacecraft mass.

The optimization is performed in a common inertial frame, currently
reported by the application as J2000 with origin at the Solar System
Barycenter (SSB).

The spacecraft state is

\[ `\mathbf{x}`{=tex}(t)=
```{=tex}
\begin{bmatrix}
\mathbf r(t)\\
\mathbf v(t)\\
m(t)
\end{bmatrix}
```
`\in`{=tex}`\mathbb `{=tex}R\^7, \]

where position is in km, velocity in km/s, and mass in kg.

The transfer duration is fixed:

\[ `\Delta `{=tex}t=t_f-t_0\>0. \]

The optimizer selects the arrival true anomaly (`\nu`{=tex}\_f), but
does not optimize the departure state: the departure state is fixed by
the specified departure orbit and departure epoch.

## 2. Force model: full n-body gravity plus spacecraft thrust

Let (`\mathcal `{=tex}B) be the set of gravitating bodies included in
the transfer force model. For body (i), let:

-   (`\mu`{=tex}\_i) be its gravitational parameter in km(^3)/s(^2);
-   (`\mathbf `{=tex}r_i(t)) be its ephemeris position in the same
    inertial frame as the spacecraft.

The spacecraft gravitational acceleration is

\[ `\mathbf `{=tex}a_g(`\mathbf `{=tex}r,t) =
-`\sum`{=tex}\_{i`\in`{=tex}`\mathcal `{=tex}B} `\mu`{=tex}\_i
`\frac{\mathbf r-\mathbf r_i(t)}`{=tex}
{`\left`{=tex}(\|`\mathbf `{=tex}r-`\mathbf `{=tex}r_i(t)\|\^2+`\epsilon`{=tex}\_g`\right`{=tex})\^{3/2}},
\]

where (`\epsilon`{=tex}\_g) is a small numerical regularization term
corresponding to the implementation's small addition to squared
distance. It should be sufficiently small that it has no material
physical effect on valid trajectories.

The model is an ephemeris-driven n-body model: the bodies' positions are
prescribed by ephemerides; their motion is not integrated as part of the
NLP.

**Model configuration requirement:** for ordinary interplanetary
transfers, the Sun should be included in (`\mathcal `{=tex}B). The
current code adds the departure and arrival bodies to the configured
`force_bodies`, but does not itself enforce that the Sun is present.
Validate this in request preparation rather than silently solving a
solar-system transfer without solar gravity.

All body ephemerides and spacecraft states must use the same origin,
orientation, time scale, and units.

## 3. Propulsion model and control parameterization

The current implementation uses a piecewise-constant control on each
mesh element:

-   (`\mathbf `{=tex}q_k`\in`{=tex}`\mathbb `{=tex}R\^3): thrust
    direction;
-   (a_k`\in[0,1]`{=tex}): engine activity/duty-cycle relaxation;
-   (c_k`\in[0,1]`{=tex}): normalized operating command, only for a
    variable-performance engine.

The direction constraint is

\[ `\mathbf `{=tex}q_k\^T`\mathbf `{=tex}q_k=1. \]

The actual thrust magnitude is

\[ T_k=a_k,`\bar `{=tex}T(c_k), \]

where (`\bar `{=tex}T) is the engine thrust curve. For a
constant-performance engine,

\[ `\bar `{=tex}T=T\_{`\max`{=tex}},`\qquad `{=tex}I\_{sp}=I\_{sp,0}. \]

For a variable-performance engine, the implementation uses
piecewise-linear interpolation of thrust and specific impulse over
uniformly spaced command values:

\[ `\bar `{=tex}T(c_k)=`\operatorname{interp}`{=tex}(c_k;{T_j}),
`\qquad`{=tex}
I\_{sp}(c_k)=`\operatorname{interp}`{=tex}(c_k;{I\_{sp,j}}). \]

The acceleration due to thrust is

\[
`\mathbf `{=tex}a_T(t)=`\frac{T_k}{1000\,m(t)}`{=tex}`\mathbf `{=tex}q_k,
\]

where the factor 1000 converts newtons/(kg) to km/s(\^2).

The mass flow rate is

\[ `\dot `{=tex}m(t) = -`\frac{T_k}{I_{sp}(c_k)g_0}`{=tex}, \]

where

\[ g_0=9.80665 {`\rm m/s^2`{=tex}}. \]

For a constant-performance engine, (I\_{sp}(c_k)) is replaced by the
fixed engine specific impulse.

The continuous duty-cycle variable is a relaxation: it permits any
activity between zero and one. It does **not** model a discrete on/off
engine with a nonzero minimum throttle. If a physical engine has a
minimum operating thrust, the disjunctive choice between off and
on-at-or-above-minimum-thrust requires a separate mixed/disjunctive
treatment; it should not be represented as an ordinary continuous lower
bound without considering the resulting loss of the coast option.

### 3.1 Recommended simplification for debugging

The current direction-plus-activity parameterization is retained in the
transcription below so that the formulation matches the existing
implementation. A later alternative is to optimize the three
thrust-vector components directly and impose a thrust-norm bound. That
is a separate reformulation and is not silently substituted here.

## 4. Boundary conditions

### 4.1 Departure state

The departure orbit service supplies the departure state at (t_0):

\[ `\mathbf `{=tex}x_0=
```{=tex}
\begin{bmatrix}
\mathbf r_0\\
\mathbf v_0\\
m_0
\end{bmatrix}
```
. \]

Here (`\mathbf `{=tex}r_0) and (`\mathbf `{=tex}v_0) are the barycentric
inertial position and velocity of the spacecraft on the specified
departure orbit, and (m_0) is the specified initial mass.

The initial condition is fixed:

\[ `\boxed{\mathbf x(t_0)=\mathbf x_0.}`{=tex} \]

### 4.2 Arrival orbit

Let the arrival body's ephemeris state at (t_f) be

\[ `\mathbf `{=tex}r_A(t_f),`\qquad `{=tex}`\mathbf `{=tex}v_A(t_f). \]

The target orbit is described by its specified orbital elements. The
current implementation uses

\[ a_A=R_A+h_A, \]

where (R_A) is the arrival body's reference radius and (h_A) is the
request's `target_orbit.altitude_km`. This corresponds to interpreting
the supplied altitude as the altitude associated with the semimajor
axis. For an eccentric orbit, this is **not** the same as specifying
periapsis altitude. If the UI means periapsis altitude (h_p), use
instead

\[ a_A=`\frac{R_A+h_p}{1-e_A}`{=tex}. \]

This semantic choice must be made explicit in the API and UI.

Given eccentricity (e_A), semilatus rectum

\[ p_A=a_A(1-e_A\^2), \]

and optimized arrival true anomaly (`\nu`{=tex}\_f), define

\[ r_A\^{orb}=`\frac{p_A}{1+e_A\cos\nu_f}`{=tex}. \]

The perifocal position and velocity are

\[ `\mathbf `{=tex}r\_{pf}=
```{=tex}
\begin{bmatrix}
r_A^{orb}\cos\nu_f\\
r_A^{orb}\sin\nu_f\\
0
\end{bmatrix}
```
, \]

\[ `\mathbf `{=tex}v\_{pf} = `\sqrt{\frac{\mu_A}{p_A}}`{=tex}
```{=tex}
\begin{bmatrix}
-\sin\nu_f\\
e_A+\cos\nu_f\\
0
\end{bmatrix}
```
. \]

Let (`\mathbf `{=tex}R\_{pf`\rightarrow `{=tex}I}) be the rotation
constructed from the target orbit's inclination, RAAN, and argument of
periapsis. Then the desired barycentric terminal state is

\[ `\mathbf `{=tex}r_f\^{tar} = `\mathbf `{=tex}r_A(t_f)+
`\mathbf `{=tex}R\_{pf`\rightarrow `{=tex}I}`\mathbf `{=tex}r\_{pf}, \]

\[ `\mathbf `{=tex}v_f\^{tar} = `\mathbf `{=tex}v_A(t_f)+
`\mathbf `{=tex}R\_{pf`\rightarrow `{=tex}I}`\mathbf `{=tex}v\_{pf}. \]

The arrival anomaly is a decision variable:

\[ 0`\leq`{=tex}`\nu`{=tex}\_f`\leq2`{=tex}`\pi`{=tex}. \]

The terminal position and velocity are constrained to the selected
target-orbit state:

\[ `\boxed{
\mathbf r(t_f)=\mathbf r_f^{tar}(\nu_f),\qquad
\mathbf v(t_f)=\mathbf v_f^{tar}(\nu_f).
}`{=tex} \]

Final mass is not prescribed; it is optimized subject to the dry-mass
bound.

## 5. Continuous-time optimal control problem

The continuous-time problem represented by the transcription is:

\[
`\boxed{\max_{\mathbf q(\cdot),a(\cdot),c(\cdot),\nu_f} m(t_f)}`{=tex}
\]

subject to

\[ `\dot{\mathbf r}`{=tex}=`\mathbf `{=tex}v, \]

\[ `\dot{\mathbf v}`{=tex} = `\mathbf `{=tex}a_g(`\mathbf `{=tex}r,t) +
`\frac{a(t)\bar T(c(t))}{1000m(t)}`{=tex}`\mathbf `{=tex}q(t), \]

\[ `\dot `{=tex}m = -`\frac{a(t)\bar T(c(t))}`{=tex} {I\_{sp}(c(t))g_0},
\]

the departure and arrival boundary conditions above, and

\[ m\_{dry}`\leq `{=tex}m(t)`\leq `{=tex}m_0, \]

\[ 0`\leq `{=tex}a(t)`\leq1`{=tex}, \]

\[ \|`\mathbf `{=tex}q(t)\|\_2=1, \]

and, for variable-performance engines,

\[ 0`\leq `{=tex}c(t)`\leq1`{=tex}. \]

The controls are piecewise constant over each mesh element in the
current direct-collocation implementation.

The problem is a fixed-time, finite-thrust, fuel-optimal transfer with a
prescribed initial state and a terminal state constrained to a target
orbit. It is not a free-final-time problem, and it does not optimize
departure-orbit phase.

## 6. Collision-avoidance / minimum-distance path constraints

For each force body (i), define a required minimum distance

\[ d\_{i,min}=s_iR_i, \]

where (R_i) is the body's reference radius, and

\[ s_i=
```{=tex}
\begin{cases}
s_{sun}, & i=\text{Sun},\\
s_{body}, & \text{otherwise}.
\end{cases}
```
\]

For bodies to which the ordinary clearance rule applies,

\[ `\boxed{
\|\mathbf r(t)-\mathbf r_i(t)\|_2\geq d_{i,min}.
}`{=tex} \]

### 6.1 Approach A: exempt endpoint bodies from their endpoint clearance constraints

The departure and arrival orbits are intentional close approaches to
their respective bodies. Therefore, the ordinary body-radius safety
constraint must not contradict the specified orbit at the boundary.

Use the following explicit exemption:

-   Do not impose the departure-body minimum-distance constraint at the
    initial state (t=t_0).
-   Do not impose the arrival-body minimum-distance constraint at the
    terminal state (t=t_f).
-   Retain all other body clearance constraints at those endpoints.
-   Retain departure-body clearance constraints at all noninitial path
    samples.
-   Retain arrival-body clearance constraints at all nonterminal path
    samples.
-   Retain the Sun and all other force-body clearance constraints
    throughout the trajectory.

In set notation, for body (i), impose

\[
\|`\mathbf `{=tex}r(t)-`\mathbf `{=tex}r_i(t)\|*2`\geq `{=tex}d*{i,min}
\]

at every path-constraint sample, except:

\[ (i=`\text{departure body}`{=tex}, t=t_0) \]

and

\[ (i=`\text{arrival body}`{=tex}, t=t_f). \]

**Important limitation of this endpoint-only version:** if the specified
parking orbit is inside the configured safety radius, the first interior
sample can still violate the departure-body constraint, and the last
interior sample can still violate the arrival-body constraint. This is
intentional in the strict endpoint-only definition; it does not exempt
an entire first or last mesh element. If that occurs, the safety-radius
policy must be revised to represent the physically intended
departure/arrival corridor, rather than silently widening the exemption.

This Approach A exemption should be applied consistently in both NLP
constraint construction and post-solve minimum-distance verification.
Otherwise, the optimizer may solve a problem that the independent
feasibility checker rejects.

## 7. Direct Radau collocation transcription

### 7.1 Normalized time and mesh

Define normalized time

\[ `\tau`{=tex}=`\frac{t-t_0}{\Delta t}`{=tex}`\in[0,1]`{=tex}. \]

Divide the interval into (N) equal elements, each of width

\[ h=`\frac{1}{N}`{=tex}. \]

Use degree-(d) Radau collocation, with the current implementation
setting (d=3).

Let the collocation roots be

\[ c_0=0,`\quad `{=tex}c_1,`\ldots`{=tex},c_d, \]

where (c_1,`\ldots`{=tex},c_d) are the Radau points returned by the
collocation-point routine.

### 7.2 Decision variables

For each mesh node (k=0,`\ldots`{=tex},N), define

\[ `\mathbf `{=tex}X_k`\in`{=tex}`\mathbb `{=tex}R\^7. \]

For each element (k=0,`\ldots`{=tex},N-1) and collocation point
(j=1,`\ldots`{=tex},d), define

\[ `\mathbf `{=tex}X\_{k,j}`\in`{=tex}`\mathbb `{=tex}R\^7. \]

For each element, define piecewise-constant controls

\[
`\mathbf `{=tex}q_k`\in`{=tex}`\mathbb `{=tex}R\^3,`\quad `{=tex}a_k`\in`{=tex}`\mathbb `{=tex}R,
\]

and, for variable-performance propulsion,
(c_k`\in`{=tex}`\mathbb `{=tex}R).

Also define the scalar arrival anomaly (`\nu`{=tex}\_f).

The initial node state is fixed to the departure state. The terminal
node's position and velocity are constrained to the target orbit; its
mass remains free.

### 7.3 Collocation polynomial

For element (k), construct the degree-(d) Lagrange polynomial through
the element-start state and its collocation states:

\[ `\mathbf `{=tex}X_k(`\sigma`{=tex}) = `\sum`{=tex}*{r=0}\^{d}
L_r(`\sigma`{=tex})`\mathbf `{=tex}X*{k,r}, \]

where

\[ `\mathbf `{=tex}X\_{k,0}=`\mathbf `{=tex}X_k,`\qquad`{=tex}
`\mathbf `{=tex}X\_{k,j}=`\text{collocation state }`{=tex}j. \]

The derivative coefficients are

\[ C\_{rj}=L_r'(c_j), \]

and the continuity coefficients are

\[ D_r=L_r(1). \]

### 7.4 Collocation dynamics constraints

Let
(`\mathbf `{=tex}F(`\mathbf `{=tex}X\_{k,j},`\mathbf `{=tex}q_k,a_k,c_k,`\tau`{=tex}\_{k,j}))
be the normalized-time state derivative at collocation point (j), where

\[ `\tau`{=tex}\_{k,j}=`\frac{k+c_j}{N}`{=tex}. \]

For every element (k) and collocation point (j), impose

\[ `\boxed{
h\mathbf F(\mathbf X_{k,j},\mathbf q_k,a_k,c_k,\tau_{k,j})
-
\sum_{r=0}^{d}C_{rj}\mathbf X_{k,r}
=0.
}`{=tex} \]

For constant-performance engines, omit (c_k) from the function
arguments.

### 7.5 Mesh continuity constraints

For each element (k), impose

\[ `\boxed{
\mathbf X_{k+1}
-
\sum_{r=0}^{d}D_r\mathbf X_{k,r}
=0.
}`{=tex} \]

These constraints connect the end of one collocation polynomial to the
next mesh node.

### 7.6 Control constraints

For every element,

\[ `\mathbf `{=tex}q_k\^T`\mathbf `{=tex}q_k=1, \]

\[ 0`\leq `{=tex}a_k`\leq1`{=tex}, \]

and, for variable-performance propulsion,

\[ 0`\leq `{=tex}c_k`\leq1`{=tex}. \]

### 7.7 Mass constraints

At all mesh nodes, collocation points, and additional path-check
samples, impose

\[ `\boxed{m_{dry}\leq m\leq m_0.}`{=tex} \]

In the current implementation, mass is represented by the seventh state
component and scaled by the initial mass.

### 7.8 Path-constraint sampling

The current implementation checks state path constraints at:

-   Every mesh node;
-   Every Radau collocation point;
-   Three additional points per element at local coordinates (0.25),
    (0.5), and (0.75).

At each such sample, apply the mass and applicable minimum-distance
constraints from Section 6.

These discrete checks do not mathematically guarantee that a constraint
is satisfied at every instant between samples. A later mesh-refinement
or dense-trajectory verification stage should check for between-sample
violations.

## 8. Nondimensionalization used by the implementation

Let:

-   (L\^\*) be the characteristic length;
-   (T\^\*) be the characteristic time;
-   (V^*=L\^*/T^\*) be the characteristic velocity;
-   (M\^\*=m_0) be the characteristic mass;
-   (`\mathbf `{=tex}r\_{ref}) and (`\mathbf `{=tex}v\_{ref}) be the
    position and velocity origins, currently the departure body's
    barycentric state at departure.

Define

\[ `\hat{\mathbf r}`{=tex} =
`\frac{\mathbf r-\mathbf r_{ref}}{L^*}`{=tex}, \]

\[ `\hat{\mathbf v}`{=tex} =
`\frac{\mathbf v-\mathbf v_{ref}}{V^*}`{=tex}, \]

\[ `\hat `{=tex}m=`\frac{m}{M^*}`{=tex}, `\qquad`{=tex}
`\tau`{=tex}=`\frac{t-t_0}{T^*}`{=tex} \]

for physical-time scaling. The transcription's independent mesh
coordinate is normalized to (\[0,1\]), so the physical transfer duration
appears as the factor (`\Delta `{=tex}t/T\^\*).

For interplanetary transfers, the current code uses (L\^\*=1) AU and
solar gravitational parameter to define

\[ T\^*=`\sqrt{\frac{(L^*)^3}{\mu_{sun}}}`{=tex}, `\qquad`{=tex}
V\^*=`\frac{L^*}{T^*}`{=tex}. \]

For same-body transfers, it uses a characteristic length based on the
larger departure/target semimajor axis and the departure body's
gravitational parameter.

The normalized state derivative with respect to normalized mesh time
(`\tau`{=tex}\_m`\in[0,1]`{=tex}) is

\[ `\frac{d\hat{\mathbf r}}{d\tau_m}`{=tex} =
`\frac{\Delta t}{T^*}`{=tex} `\left`{=tex}( `\hat{\mathbf v}`{=tex} +
`\frac{\mathbf v_{ref}}{V^*}`{=tex} `\right`{=tex}), \]

\[ `\frac{d\hat{\mathbf v}}{d\tau_m}`{=tex} =
`\frac{\Delta t}{T^*}`{=tex}
`\frac{(T^*)^2}{L^*}`{=tex}`\mathbf `{=tex}a, \]

\[ `\frac{d\hat m}{d\tau_m}`{=tex} = `\frac{\Delta t}{T^*}`{=tex}
`\frac{T^*}{M^*}`{=tex}`\dot `{=tex}m. \]

Here (`\mathbf `{=tex}a) is the physical acceleration in km/s(\^2), and
(`\dot `{=tex}m) is in kg/s. These expressions are the normalized
dynamics supplied to the collocation equations.

All equality and inequality constraints should be dimensionless or
scaled to numerically comparable magnitudes. In particular, position,
velocity, mass, and distance residuals must be scaled consistently
before being passed to the NLP solver.

## 9. Objective function

The current code minimizes negative normalized final mass:

\[ `\boxed{
\min_{\mathbf z} J(\mathbf z)=-\hat m_N.
}`{=tex} \]

Since the initial mass is fixed, this is equivalent to maximizing final
mass:

\[ `\max `{=tex}m(t_f). \]

It therefore minimizes propellant consumption for the fixed transfer
time and the specified boundary conditions.

This objective does not independently minimize time, total delta-v, peak
thrust, or trajectory length.

## 10. Complete finite-dimensional NLP

Collect all mesh states, collocation states, controls, and arrival
anomaly into the decision vector

\[ `\mathbf `{=tex}z= `\left`{=tex}{
`\mathbf `{=tex}X_k,`\mathbf `{=tex}X\_{k,j},
`\mathbf `{=tex}q_k,a_k,c_k,`\nu`{=tex}\_f `\right`{=tex}}, \]

omitting (c_k) for constant-performance engines.

The resulting NLP is

\[ `\boxed{
\begin{aligned}
\min_{\mathbf z}\quad
&-\hat m_N\\[1mm]
\text{subject to}\quad
&\mathbf X_0-\hat{\mathbf x}_0=0,\\
&\mathbf X_N^{rv}-\hat{\mathbf x}_{target}^{rv}(\nu_f)=0,\\
&h\mathbf F(\mathbf X_{k,j},\mathbf q_k,a_k,c_k,\tau_{k,j})
-\sum_{r=0}^{d}C_{rj}\mathbf X_{k,r}=0,\\
&\mathbf X_{k+1}-\sum_{r=0}^{d}D_r\mathbf X_{k,r}=0,\\
&\mathbf q_k^T\mathbf q_k-1=0,\\
&0\leq a_k\leq1,\\
&0\leq c_k\leq1\quad\text{(variable engine only)},\\
&\hat m_{dry}\leq\hat m\leq1
\quad\text{at all prescribed state samples},\\
&\|\mathbf r-\mathbf r_i(t)\|_2\geq d_{i,min}
\quad\text{at all applicable path samples},\\
&0\leq\nu_f\leq2\pi.
\end{aligned}
}`{=tex} \]

Here (`\mathbf `{=tex}X_N\^{rv}) denotes the position and velocity
components of the final state. The mass component of
(`\mathbf `{=tex}X_N) is not fixed by the terminal orbit constraint.

The body-distance constraints use the Approach A endpoint exemptions
defined in Section 6.1.

## 11. Initial guess

The current code attempts a Lambert-based initial guess for the first
attempt and linear interpolation for fallback/alternative attempts.

The Lambert seed is a two-body, Sun-centered reference trajectory. It is
transformed to the barycentric frame, corrected with a cubic Hermite
position/velocity correction to match the selected endpoint states, and
assigned approximate departure/arrival burn activity and a mass history.

This is an initialization heuristic, not a dynamically feasible solution
of the full n-body finite-thrust problem. The Hermite correction does
not guarantee that the corrected acceleration equals the n-body
gravitational acceleration plus the selected thrust acceleration.

The optimizer should therefore report initial collocation defects before
solving. For each element and collocation point, evaluate

\[ `\mathbf `{=tex}d\_{k,j} =
h`\mathbf `{=tex}F(`\mathbf `{=tex}X\_{k,j},`\mathbf `{=tex}u_k,`\tau`{=tex}*{k,j}) -
`\sum`{=tex}*{r=0}\^{d}C\_{rj}`\mathbf `{=tex}X\_{k,r}. \]

Report separate maximum position, velocity, and mass defect norms, and
identify the element and collocation point at which each maximum occurs.

A large isolated defect should be investigated locally. It should not be
hidden by reporting only an aggregate maximum.

## 12. Solver and post-solve verification

The current implementation uses CasADi's `Opti` interface with IPOPT.
The configured solver tolerances and maximum iteration count are
numerical settings, not part of the physical problem definition.

After a solver returns a candidate, independently evaluate:

1.  Maximum absolute equality residual;
2.  Minimum inequality margin / maximum inequality violation;
3.  Terminal position residual in km;
4.  Terminal velocity residual in km/s;
5.  Minimum mass over checked samples;
6.  Minimum distance to each force body and the corresponding clearance
    margin;
7.  Whether IPOPT reported successful convergence.

A candidate should be accepted only if the solver converged and all
independently checked feasibility criteria pass.

The current implementation uses these acceptance thresholds:

-   Maximum NLP constraint violation: (10\^{-7}) in the scaled NLP;
-   Terminal position residual: (0.01) km;
-   Terminal velocity residual: (10\^{-5}) km/s;
-   Minimum mass: not below dry mass;
-   Minimum distance margin: no worse than (-10\^{-3}) km at checked
    samples.

These are implementation thresholds and should be revisited against the
desired physical accuracy and numerical conditioning.

A successful IPOPT termination is not by itself a substitute for
independent trajectory verification. Conversely, a failed IPOPT
termination does not prove that the physical transfer is infeasible.

## 13. Interpretation of the supplied failed-run defect values

For one `Maximum_Iterations_Exceeded` case, the reported position and
velocity defect residuals were

\[ 1.115`\times10`{=tex}^4,`\qquad 3.079`{=tex}`\times10`{=tex}^3, \]

while the other reported values were below (10\^{-5}), and the reported
inequality violations were zero.

The units of these two residuals should be confirmed from the diagnostic
that produced them. In the current initial-guess diagnostic routine,
position defects are reported in km and velocity defects in km/s.

If these are indeed the initial-guess maximum defects, the pattern
indicates a highly localized defect rather than uniformly poor
feasibility across the mesh. The diagnostic should be extended to
identify the exact element, collocation point, and state component
responsible.

If instead these are final-iterate residuals, they indicate that the
returned iterate still has a large dynamics equality residual even
though the inequality constraints are satisfied. The `inf_pr` value
reported by IPOPT is a solver-level aggregate and should not be assumed
to be identical to an individual dimensional defect diagnostic.

In either case, zero inequality violations do not establish feasibility:
the collocation dynamics and boundary equalities must also be satisfied.

## 14. Important implementation checks before treating this as the production formulation

1.  **Endpoint exemptions:** implement Approach A in both
    path-constraint construction and minimum-distance post-checking.
2.  **Sun inclusion:** explicitly validate that the Sun is in the
    force-body set for interplanetary transfers.
3.  **Frame consistency:** verify that all ephemeris states, departure
    states, target states, and force-body positions use the same
    inertial frame and origin.
4.  **Orbit altitude semantics:** specify whether eccentric-orbit
    altitude means semimajor-axis altitude or periapsis altitude.
5.  **Initial-guess diagnostics:** report the worst defect's element,
    collocation point, and component, not only its magnitude.
6.  **Path verification:** check the optimized trajectory densely
    between collocation samples before declaring it physically safe.
7.  **Control interpretation:** document that (a_k`\in[0,1]`{=tex}) is a
    continuous duty-cycle relaxation and that the current formulation
    has no nonzero minimum-thrust constraint.
8.  **NLP scaling:** keep state, objective, and constraint scales
    numerically balanced, and report residuals in both scaled and
    physical units.

------------------------------------------------------------------------

## 15. Scope and limitations

This formulation assumes:

-   Fixed departure and arrival epochs;
-   Fixed departure state from the specified departure orbit;
-   A target arrival orbit with free true anomaly;
-   Prescribed ephemerides for all gravitating bodies;
-   Newtonian point-mass gravity with the configured bodies;
-   Piecewise-constant thrust controls over mesh elements;
-   Continuous duty-cycle relaxation;
-   Constant or piecewise-linearly interpolated engine performance;
-   No atmospheric drag, lift, finite body shape, shadowing, thermal
    constraints, engine warm-up, or discrete engine switching unless
    separately added.

The formulation is a direct-collocation nonlinear program. It is not a
Lambert solver, patched-conic model, or impulsive maneuver model.
Lambert's problem is used only to construct an initial guess.
