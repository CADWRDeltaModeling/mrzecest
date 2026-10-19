# Refined proposal: Monismith-like dynamics for the salinity–outflow estimator

## 1. Purpose and scope

Test whether direct intrusion-length dynamics improve the slow response of the Martinez EC estimator, especially freshening during flow pulses and salinity return during subsequent recession. Retain AFTERSIM's compact fitted profile and stage-derived tidal displacement. No measured or modeled velocities are required.

The first experiment changes only the memory law. It compares Monismith's prismatic integral model with the current nonlinear antecedent-flow routing under a common equilibrium relation and matched reference response time. A second experiment may estimate one exponent that connects the two laws.

This is a proposal, not a demonstrated improvement. The theoretical basis of the integral model motivates the test; predictive performance must decide whether to adopt it.

## 2. Evidence motivating the comparison

Monismith (2017) derives intrusion dynamics by integrating a tidally averaged salt balance under assumptions of a self-similar salinity field and a specified dependence of dispersion on intrusion length. Chen (2015) explains asymmetric adjustment through nonlinear landward salt transport. Neither result uniquely establishes the correct closure for a station EC estimator in the Bay-Delta.

The 2021 survey of X2 models gives a qualified performance concern. With recalibration, Monismith's RMSE was 3.51, 3.72, and 4.40 km for water years 1968–1999, 2000–2009, and 2010–2017. Corresponding Hutton-model values were 3.46, 3.33, and 3.75 km (Table 4). Monismith was competitive, but Hutton performed better in these comparisons. These X2 comparisons are not a direct test of our tidal Martinez EC construction.

Our particular motivation is overly early salinity return after spring recession. Longer low-flow memory could help, but errors in supplied outflow and other omitted processes can produce the same residual. A new memory law should therefore be evaluated before introducing inverse flow corrections.

## 3. A common equilibrium relation

Define dimensionless intrusion length and adjusted outflow by

$$
\ell=\frac{L}{L_0},\qquad q=\frac{Q_c}{Q_0},\qquad k=-\frac{1}{p}
$$

Here L and L0 have the same length units, Qc and Q0 have the same flow units, and Q0 is a fixed positive reference flow. Use the working intrusion exponent p = −0.19 initially, so k ≈ 5.26. L0 is the equilibrium intrusion scale at Q0.

Both memory laws will have the same positive-flow equilibrium:

$$
\ell_{\mathrm{eq}}=q^{-1/k}=q^p
$$

Use the existing subtidal storage adjustment, with consistent units:

$$
Q_c(t)=Q_{\mathrm{NDO}}(t)-A_s\frac{d\bar z}{dt}
$$

Qc may temporarily be zero or negative. Do not apply the equilibrium formula to such forcing; evolve the dynamical state instead.

## 4. Two directly comparable memory laws

### 4.1 Monismith's prismatic dynamics

Write the dimensional-time evolution as

$$
\frac{d\ell}{dt}=\frac{1}{k\tau_0}\left(\ell^{-k}-q\right)
$$

The positive parameter tau0 is the local e-folding time for small perturbations near the reference equilibrium q = ell = 1. Time and tau0 must use the same units.

This is a reparameterization of Monismith's prismatic model. His dispersion exponent n equals k − 1, approximately 4.26 for p = −0.19. This n is distinct from AFTER-D's station-flow exponent. Monismith's illustrated Bay application uses n = 5, corresponding to p = −1/6; that published exponent can be included later as a sensitivity test.

### 4.2 Current antecedent-flow dynamics in the same coordinate

The present routing is

$$
\frac{dG}{dt}=\frac{G(Q_c-G)}{\beta}
$$

With ell = (G/Q0)^p and tau0 = beta/Q0, this becomes exactly

$$
\frac{d\ell}{dt}=\frac{1}{k\tau_0}\ell\left(\ell^{-k}-q\right)
$$

Thus the two models differ by the multiplier ell, after matching their equilibrium relation and reference response time. Both already provide nonlinear memory and asymmetric finite-amplitude responses. Asymmetry alone is not a reason to prefer Monismith.

### 4.3 Local response times

Linearization about a positive-flow equilibrium gives

| Memory law | Local equilibrium e-folding time |
|---|---|
| Monismith | tau_eq = tau0 q^(p−1) |
| Current G-model | tau_eq = tau0 q^(−1) |

For p = −0.19, the flow powers are −1.19 and −1.00. With matched tau0, Monismith adjusts more slowly at low-flow equilibria and faster at high-flow equilibria. The difference is modest and does not by itself guarantee better recession behavior. These are local equilibrium times; large-event trajectories must be integrated explicitly.

## 5. Retain the tidal observation model

Use the existing stage-filter construction at station i:

$$
\xi_i(t)=\sum_j b_{ij}z_{T,i}(t-\delta_j)
$$

$$
\widehat S_i(t)=F_c\left(\frac{X_i-\xi_i(t)}{L(t)}\right)
$$

Positive displacement gives saltier sampling. The filter output is an effective displacement analogue, not a measured trajectory. Preserve the zero-mean displacement convention and do not introduce a freely fitted constant displacement.

Use the same profile basis, monotonicity constraint, reference-concentration anchor, station coordinates, freshwater background convention, and extrapolation rules in both models. Fix the spatial origin for the initial comparison. A freely shifted origin would introduce another means of compensating for profile and length changes.

Where Martinez and Carquinez observations are available, test a shared slow state and common profile, with station-specific displacement filters. This supplies a stronger spatial check than a Martinez-only fit, although station measurement differences must still be considered.

## 6. Interpretation and tidal averaging

Initially interpret L as an effective intrusion coordinate with Monismith-like dynamics. A station fit does not independently validate geographical X2 or close an integrated salt budget.

Monismith's profile describes tidally and cross-sectionally averaged salinity. Our centered curve is sampled by tidal displacement. In general,

$$
\left\langle F_c\left(\frac{X-\xi}{L}\right)\right\rangle\ne F_c\left(\frac{X}{L}\right)
$$

For zero-mean displacement and nearly fixed L,

$$
\langle S\rangle\approx F_c(X/L)+\frac{\langle\xi^2\rangle}{2L^2}F_c''(X/L)
$$

Compute daily or subtidal predictions by averaging or filtering the complete subdaily prediction with the same operator used for observations. Do not identify centered EC with daily mean EC.

Enforcing consistency between this averaged prediction, cross-sectional salinity, and integrated salt storage is a separate, more demanding extension. It should not be claimed from the first empirical comparison.

## 7. Zero flow, negative flow, and zero length

### 7.1 Zero flow is allowed

At q = 0, Monismith's equation has the positive-state solution

$$
\ell(t)=\left[\ell(0)^{k+1}+\frac{k+1}{k\tau_0}t\right]^{1/(k+1)}
$$

Length grows increasingly slowly. There is no finite zero-flow equilibrium and no finite-time blowup. Prolonged zero flow exposes a physical limitation: this idealization permits indefinite inland intrusion and does not represent a finite upstream boundary.

The current G-model also has no finite zero-flow intrusion equilibrium. In the common coordinate, its zero-flow solution is

$$
\ell(t)=\left[\ell(0)^k+\frac{t}{\tau_0}\right]^{1/k}
$$

### 7.2 Negative flow is allowed transiently

For negative q, both terms in Monismith's equation drive increasing intrusion. This requires no artificial positive flow floor. Sustained negative flow has no equilibrium and eventually takes the model beyond its intended physical domain.

### 7.3 Zero length is singular

The term ell^(−k) diverges as ell approaches zero from above. Under finite forcing, the continuous dynamics repel a positive state from zero. An explicit numerical step can nevertheless overshoot to an invalid nonpositive length during strong freshening.

Implementation requirements are:

- Initialize L strictly above zero; never initialize it by evaluating an equilibrium power at nonpositive flow.
- Use a positive-state integration strategy. Log-length integration enforces positivity but can remain stiff near zero; a suitable implicit solver is another option.
- For piecewise constant forcing, backward Euler gives a strictly increasing scalar residual with exactly one positive root. A bracketed positive-root solve is a practical candidate.
- Verify numerical convergence during high-flow events and brief negative-flow episodes. Do not conceal failed integration by clipping the state.
- Fail explicitly on missing forcing, nonfinite states, or invalid profile coordinates. Preserve intended support for finite zero and negative forcing.

At high positive flow the equilibrium length remains positive but may lie outside the calibrated self-similar profile regime. Mathematical admissibility is not evidence of physical accuracy there.

## 8. Staged fitting and comparison

### Stage A: verify and compare the dynamics

Fix p, L0, and tau0 identically in both models. Use constant flow, paired upward/downward steps, isolated pulses, and recessions. Include zero-flow intervals, brief negative forcing, and a strong freshening event.

Check the common equilibrium, reference e-folding time, zero-flow analytical solutions, positivity, and integration convergence. Confirm numerical agreement between the transformed G equation and direct G routing. These checks establish that observed differences come from the intended memory law.

### Stage B: swap the memory law with the observation model fixed

Hold the existing profile and tidal taps fixed. Compare state trajectories and EC during selected events. This diagnoses the direction of change but is not the final predictive contest, because the observation model was fitted under the original dynamics.

### Stage C: refit both models with equal flexibility

Use identical data, weights, profile complexity, tap structure, parameter constraints, and optimization effort. Initially fix p = −0.19 and fit response speed separately from equilibrium scale. Keep the same storage-adjustment treatment in both models. Omit optional energy adjustments in both for this first comparison; the observed tidal stage still drives displacement.

Use continuous state propagation through calibration and validation records. Supply adequate antecedent forcing and assess sensitivity to initialization. Do not reset the state to salinity observations at withheld event boundaries.

Do not route Qc through G and then through Monismith's equation. The new law replaces the existing memory mechanism.

## 9. Validation and decision criteria

Withhold whole events and years. Emphasize the conditions motivating the change rather than relying solely on an aggregate subdaily RMSE.

| Target | Diagnostics |
|---|---|
| Flow-pulse freshening | Timing, minimum EC, magnitude of retreat, event bias |
| Post-pulse and spring recession | Return timing, threshold crossings, persistent EC bias |
| General station prediction | Daily and subdaily RMSE and bias by salinity regime |
| Tidal prediction | Range, asymmetry, and envelope behavior |
| Spatial coherence | Martinez–Carquinez consistency under a common state |
| Parameter separation | Sensitivity among tau0, L0, initial state, profile shape, and tap gain |

Use event- or year-level uncertainty summaries rather than treating 15-minute residuals as independent evidence. Retain Monismith if withheld recovery improves consistently without material losses in freshening, tidal prediction, or stability. If results are indistinguishable, there is no predictive reason to replace the current routing.

Keep inverse flow corrections outside primary fitting. After fitting, apply the same inverse procedure and regularization to both models. Smaller wet-year June–July corrections would support improved recession memory. Report the August–October historical contrast separately. Absolute inferred corrections remain conditional on the model and cannot establish flow-accounting error by themselves.

## 10. One optional response-law extension

If neither fixed memory law adequately captures event behavior, consider

$$
\frac{d\ell}{dt}=\frac{1}{k\tau_0}\ell^\gamma\left(\ell^{-k}-q\right)
$$

- gamma = 0: prismatic Monismith dynamics
- gamma = 1: current G-model dynamics

The equilibrium relation and reference e-folding time remain unchanged. The local equilibrium time is

$$
\tau_{\mathrm{eq}}=\tau_0q^{-1+p(1-\gamma)}
$$

Estimate gamma only after evaluating the two fixed cases. First examine a profile of validation skill and fitted tau0 across gamma to determine whether the records can distinguish state dependence from response speed. A free gamma is an empirical generalization, not automatically a salt-balance closure justified by Monismith's prismatic assumptions.

## 11. Later extensions

Only after choosing the baseline memory law, test tidal-energy modulation of landward transport, for example

$$
\frac{d\ell}{dt}=\frac{1}{k\tau_0}\left[M(E)\ell^{-k}-q\right]
$$

Use a positive multiplier with M(Eref) = 1. Stage-derived energy is an empirical proxy; do not impose a velocity-based mixing law as though velocity were observed. This extension changes both equilibrium intrusion and transient response and should be assessed accordingly.

Test energy-dependent excursion scaling separately before combining it with dynamical energy modulation. Otherwise the two mechanisms may explain the same fortnightly residual. Likewise, defer variable geometry, free origins, and variable downstream end members until the simple comparison establishes a specific need.

## 12. Recommended first deliverable

Implement the two fixed memory laws behind the same slow-state interface, retain the current tidal observation model, and produce a matched-equilibrium event comparison followed by equally flexible refits. The resulting evidence should answer whether the extra low-flow memory improves salinity return and whether a response exponent beyond the two fixed choices is identifiable.

## Sources

- Monismith, S. (2017). *An integral model of unsteady salinity intrusion in estuaries*. Journal of Hydraulic Research. DOI: 10.1080/00221686.2016.1274682. Especially the similarity assumptions, prismatic dynamics, geometry extension, and Bay application.
- Chen, S.-N. (2015). *Asymmetric Estuarine Responses to Changes in River Forcing: A Consequence of Nonlinear Salt Flux*. Journal of Physical Oceanography, 45, 2836–2847. DOI: 10.1175/JPO-D-15-0085.1.
- *A Survey of X2 Isohaline Empirical Models for the San Francisco Estuary* (2021). San Francisco Estuary and Watershed Science, 19(4), Article 3. DOI: 10.15447/sfews.2021v19iss4art3. Especially Table 4 and the dynamic-response and flow-perturbation comparisons.
- Project note: *AFTER-D and AFTERSIM: antecedent flow and tidal sampling of a salinity profile*, supplied as `gmodel_dsg_aftersim_conceptual_report(1).md`.
- Earlier proposal: *A tidal salinity extension of Monismith (2017)*, supplied as `monismith_2017_tidal_extension(1).md`.

The common-coordinate transformation, matched-tau0 comparison, and gamma family above are derived for this proposal. The tidal coupling and fitted centered profile are proposed extensions, not a formulation demonstrated in Monismith (2017).
