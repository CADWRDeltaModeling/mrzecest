# Tidal salinity from a smooth profile and filtered stage

## Purpose

Predict subdaily salinity or electrical conductivity at a fixed station by sampling a slowly evolving longitudinal profile with a tidal displacement inferred from stage. The intended application includes tidal maxima, minima, asymmetry, and envelopes, rather than ending with a daily mean.

Displacement is an empirical filtration analog. No observed or modeled velocities are required or proposed. Its physical interpretation motivates the model, but its fitted magnitude need not be a uniquely identified water-parcel excursion.

The proposed model combines Ateljevich's (2001) stage-filter displacement construction with the normalized-distance, approximately self-similar salinity-field concept discussed by Monismith et al. (2002) and used by Hutton et al. (2016). A small spline replaces the prescribed Denton/Hutton profile. This is a proposed extension, not a formulation demonstrated in those papers.

## Model structure

Let physical distance increase upstream. At a station located at $X_0$, define

$$
X(t)=X_0-\xi(t)
$$

Positive $\xi$ represents upstream displacement of the profile: during flood the station samples a more downstream, generally saltier part of the centered profile.

Retain antecedent outflow as the slow state:

$$
\frac{dG}{dt}=\frac{[Q(t)-G(t)]G(t)}{\beta}
$$

Here $Q$ is outflow, $G$ represents its history, and $\beta$ controls adjustment time. Initial conditions and units must be specified. The power-law scale below requires positive $G$; a nonpositive state is an explicit model-domain failure, not something to conceal with clipping.

As an initial intrusion-scale relation, use

$$
L(t)=c\left[\frac{G(t)}{G_{\mathrm{ref}}}\right]^b
$$

The reference flow makes the power-law argument dimensionless, $c$ has distance units, and normally $b<0$. This is an initial empirical choice, not a necessary consequence of self-similarity.

Infer tidal displacement using a compact stage filter:

$$
\xi(t)=\sum_{k=1}^{m}a_k z_T(t-\ell_k)
$$

Here $z_T$ is the selected tidal stage signal, $\ell_k$ are fixed tap lags, and $a_k$ are fitted coefficients. Stage units, distance units, band selection, and lag convention must be explicit. A lagged filter supports operational prediction; any future-stage taps require an available stage forecast. The filter output has a defined zero-mean tidal convention, with no freely fitted displacement offset.

The normalized sampling coordinate is

$$
r(t)=\frac{X_0-\xi(t)}{L(t)}
$$

Predict the response with one smooth profile:

$$
\widehat S(t)=F(r(t))=S_b+\exp[f(r(t))]
$$

where $S_b$ is a specified freshwater background and

$$
f(r)=\sum_{j=1}^{K}\theta_j B_j(r)
$$

is a small spline basis. Monotone decreasing $f$ gives a monotone decreasing longitudinal salinity profile. The exponential link enforces $\widehat S>S_b$; it is a modeling choice, not a required physical law. The response can be EC or salinity, but its units and background must remain consistent throughout fitting and use.

## How flow and tide interact

At zero displacement, the station occupies

$$
r_c(t)=\frac{X_0}{L(t)}
$$

Sustained low flow increases $L$, moves the station toward smaller normalized distance, and raises salinity. Higher flow contracts the profile and moves the station toward its fresher portion. Thus flow does adjust the profile experienced at the station, even though the curve in normalized distance is fixed.

The tide samples around this moving center:

$$
r(t)=r_c(t)-\frac{\xi(t)}{L(t)}
$$

The scale $L$ stretches or contracts the profile in physical distance; $\xi$ translates it tidally. Both affect the physical gradient.

For small excursion,

$$
S'(t)\approx-\frac{\xi(t)}{L(t)}F'(r_c(t))
$$

For a symmetric displacement amplitude $A$, holding the slow state fixed during the excursion, the exact range is

$$
\Delta S=F\left(\frac{X_0-A}{L}\right)-F\left(\frac{X_0+A}{L}\right)
$$

and its small-excursion approximation is

$$
\Delta S\approx\frac{2A}{L}|F'(X_0/L)|
$$

As salinity advances, the station can move from a flat freshwater portion into a steeper part of the curve, increasing tidal salinity range. Further advance stretches the physical gradient and may reach a flatter saline portion, flattening or reducing the range. This behavior is available to the model; self-similarity alone does not guarantee it.

Evaluating the full nonlinear curve also produces flood–ebb asymmetry and additional frequencies in salinity even if the stage filter is linear. These emerge from profile curvature rather than independently fitted salinity constituents.

## Centered values and temporal means

Fit the entire model against subdaily observations. Then

$$
S_c(t)=F\left(\frac{X_0}{L(t)}\right)
$$

is the centered value by construction. The temporal mean is calculated from the complete prediction and is generally different from $S_c$.

For a zero-mean displacement and a slow state held fixed over the averaging interval,

$$
\langle S\rangle\approx F(r_c)+\frac{\langle\xi^2\rangle}{2L^2}F''(r_c)
$$

Curvature therefore makes the mean depend on excursion strength. The sign depends on local curvature. A separate conversion of a mean-calibrated profile into a centered profile is unnecessary when the profile and filter are refitted jointly to instantaneous observations.

If $L$ is anchored to a specified concentration crossing, it describes that crossing of the centered profile. It is not automatically the corresponding isohaline of the temporally averaged field.

## What replaces Denton's profile and Hutton's variable downstream value?

Denton supplies a station-specific exponential dependence on antecedent flow. Hutton combines that dependence with a power-law relation between intrusion length and flow, producing an exponential-power spatial profile whose exponent is tied to the intrusion-flow exponent. Approximate self-similarity motivates scaling by intrusion length but does not uniquely require that functional shape.

The spline releases that restriction. Spatial slope and curvature are estimated independently of the exponent controlling $L(G)$. Denton/Hutton-like behavior can be approximated if the data support it, without requiring it in advance. This avoids treating the simple prescribed profile as a complete theoretical description of the estuary.

Likewise, a fitted common curve can absorb some behavior that Hutton represents through a variable effective downstream value. A fixed station experiences different values as its normalized coordinate changes; an explicit variable $S_o$ may therefore be unnecessary for predicting the observed domain.

There is a precise limitation: with one fixed $F$, the actual endpoint $F(0)$ is fixed. A genuine flow-dependent Golden Gate value, or different expected salinities at the same normalized coordinate under different flow conditions, cannot be represented by strict self-similarity alone. Hutton's variable endpoint will not necessarily emerge in full from a one-dimensional smooth. An upper plateau is also learned only if observations span it.

Start with the single curve. If blocked validation reveals systematic residual dependence on flow at fixed $r$, consider a small, penalized departure from self-similarity, such as

$$
\log(\widehat S-S_b)=f(r)+h(r,\log[G/G_{\mathrm{ref}}])
$$

The additional term should be constrained so it cannot duplicate the main profile and should be introduced only when evidence requires it. This is an optional later extension, not part of the initial model.

## Fitting and identifiability

Conditional on the slow-state parameters and filter taps, the profile is a conventional penalized spline fit. Joint estimation is nonlinear because the taps and intrusion parameters change the spline's input coordinate.

An alternating fit can update the spline conditional on the coordinate, then update the slow-state and filter parameters conditional on the spline. A joint optimizer is another option. Neither approach guarantees a unique optimum; multiple sensible initializations are appropriate.

Use a response-scale observation model suitable for the data. An exponential mean link does not require taking logarithms of observations or fitting least squares to log salinity. That distinction matters when observations approach $S_b$.

Important constraints and interpretation limits are:

- **Scale:** $c$ and the horizontal scale of an unrestricted spline are redundant. Fix $c$ or anchor $F(1)=S_*$ for a specified concentration crossing supported by the data. The coordinate must retain a fixed upstream-distance origin.
- **Centering:** exclude a free constant displacement. Specify how tidal stage and displacement are centered and how slow stage effects are handled.
- **Profile versus excursion:** at one station, the leading tidal response constrains displacement times physical gradient. Curvature and multiple flow regimes add information, but filter gain and profile shape may remain weakly separated.
- **Complexity:** use few knots, a roughness penalty, and preferably monotonicity over the relevant branch. A very flexible curve can conceal coordinate-model deficiencies.
- **Coverage:** predictions outside the sampled normalized-coordinate range require a declared extrapolation rule. Do not interpret an unsupported tail as an observed estuary profile.

These limits need not prevent useful tidal prediction. They do limit claims that the inferred excursion or profile is independently measured physical truth.

## A transparent, reproducible few-knot model

A GAM is a fitting framework, not a requirement for an opaque prediction package. Once fitted, this model can be exported as a short deterministic function.

For example, a cubic spline can be written on each knot interval as

$$
f(r)=d_{j0}+d_{j1}(r-\kappa_j)+d_{j2}(r-\kappa_j)^2+d_{j3}(r-\kappa_j)^3
$$

for $\kappa_j\le r<\kappa_{j+1}$. A knot table and four coefficients per interval reproduce the fitted curve without the fitting library. Monotonicity must hold between knots, not merely at the knot values.

The exported specification should contain:

1. The exact update rule for $G$, time step, units, initialization, and parameters.
2. The equation and constants for $L(G)$, including the spatial anchor.
3. The stage preprocessing definition, tap lags, and filter coefficients.
4. The spline knot locations and interval coefficients, or a fully specified basis and coefficient vector.
5. The response link, $S_b$, calibrated coordinate range, and extrapolation behavior.
6. A small set of reference inputs and expected outputs verifying equivalence to the fitted model.

AI can help document and translate this specification, but exact replication comes from publishing coefficients and conventions. Refitting the same model additionally requires the objective, penalty, constraints, and fitting data definition.

For interpretation, show the learned profile against normalized distance, its physical gradient for several flow states, and the filter's amplitude and phase response in the diurnal and semidiurnal bands. These displays expose the mechanisms more clearly than a list of spline coefficients alone.

## Initial model and evaluation

The initial model is: antecedent-flow dynamics, a power-law intrusion scale, the compact stage-tap filter, and one small monotone profile spline fitted jointly to subdaily response. No velocity input is included.

Validate on withheld time blocks spanning fresh, intermediate, and saline conditions, including changes in outflow and tidal beating. Assess daily/subtidal mean, maxima and minima, tidal range, phase, flood–ebb asymmetry, and diurnal/semidiurnal envelopes. Randomly splitting individual timestamps would overstate independence and predictive skill.

Compare with the original exponential-profile tidal formulation. The key question is whether freeing the spatial curve improves tidal prediction across regimes while retaining a compact, stable, inspectable model.

## Sources and status

- Ateljevich (2001), *Improving Salinity Estimates*, Chapter 11: especially the centered-versus-mean argument, stage-to-displacement filter, and nested estimation in Sections 11.3–11.5.
- Hutton et al. (2016), *Nine Decades of Salinity Observations in the San Francisco Bay and Delta: Modeling and Trend Evaluation*: Eqs. (1)–(6), especially the antecedent-flow, intrusion-scale, spatial-profile, and variable-endpoint constructions. The paper refers to Hutton (2014) for fuller model documentation; that memorandum was not examined here.
- Monismith, Kimmerer, Burau, and Stacey (2002), *Structure and Flow-Induced Variability of the Subtidal Salinity Field in Northern San Francisco Bay*, Journal of Physical Oceanography 32, 3003–3019. Approximate mean-field self-similarity supports normalized distance; it does not establish the proposed spline or its centered-profile interpretation. [USGS publication record](https://pubs.usgs.gov/publication/70024105).

The spline substitution, joint centered-profile fit, and export specification above are proposed modeling choices developed from these ideas.
