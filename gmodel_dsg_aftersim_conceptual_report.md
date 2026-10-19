# AFTER-D and AFTERSIM: antecedent flow and tidal sampling of a salinity profile

## Abstract

AFTER-D and AFTERSIM estimate subdaily electrical conductivity (EC) at Martinez from antecedent outflow and water level. Both represent tidal concentration variation as sampling of a longitudinal salinity profile by a stage-derived displacement. They share nonlinear outflow memory, an empirical flow response, and adjustments for subtidal filling and draining. AFTER-D prescribes an exponential-power profile and links its shape to the intrusion–flow exponent. AFTERSIM estimates a compact monotone profile in normalized distance, allowing its slope and curvature to vary independently of that prescribed shape. A working intrusion exponent of p=−0.19 is supported by joint Martinez–Carquinez calibration and a comparison of binned station profiles, and agrees with Hutton et al. (2016). AFTERSIM improves calibration skill and tidal-profile flexibility. Interpretation of performance outside the calibration period requires additional care: inverse flow-equivalent corrections reveal a common historical discrepancy that obscures differences between the models in unadjusted withheld scores.

## 1. Purpose and conceptual basis

Salinity–outflow relationships and intrusion-length models have a long history in San Francisco Bay–Delta science and modeling. Their development reflects two closely connected needs: understanding how freshwater flow organizes the estuarine salinity field, and representing that response in tools for ecological assessment and water management. A central indicator is X2, the distance upstream from the Golden Gate to the near-bottom 2-psu isohaline. The early Kimmerer–Monismith relationship linked X2 to outflow history, providing a practical means of reconstructing its position as freshwater discharge changed (Kimmerer and Monismith, 1993; Jassby et al., 1995).

This work developed alongside the use of X2 as an indicator of estuarine habitat conditions. Jassby et al. (1995) documented associations between X2 and several measures of biological production, abundance, and survival, including larval fish survival and the abundance of multiple fish and invertebrate groups. X2 consequently offered a common physical coordinate for relating freshwater flow to ecological conditions. These relationships do not imply that a particular salinity directly controls every biological response: isohaline position also reflects the location and extent of habitat within the estuary’s bathymetry and the transport processes accompanying freshwater flow.

Intrusion-length models also provide a way to investigate estuarine transport. In the Bay–Delta and other estuaries, relationships between intrusion length and river discharge—including power-law relationships—have been used to examine the balance between seaward freshwater transport and landward salt transport. The sensitivity of intrusion length to discharge helps constrain interpretations of circulation, mixing, and geometry, although an observed exponent does not uniquely identify a transport mechanism. The temporal response matters as well: salinity may adjust slowly enough that present intrusion depends strongly on previous flows rather than current discharge alone (Monismith et al., 2002; Lerczak et al., 2009).

A parallel development describes salinity at fixed stations rather than the position of an isohaline. Denton and Sullivan’s (1993) antecedent-flow or G-model combines an equilibrium-inspired salinity–flow relationship with a nonlinear memory state, G, representing the history of outflow. This construction recognizes that the same present outflow can accompany different salinities depending on preceding conditions. An empirical exponent in the station relationship provides additional flexibility in concentration sensitivity to antecedent flow (Ateljevich, 2001). The G-model supplies the slow-response foundation for the Martinez boundary generator and for both formulations considered here.

Hutton et al.’s (2016) Delta Salinity Gradient model (DSG) connects this fixed-station approach to intrusion-length modeling. DSG combines antecedent-flow routing with a power-law intrusion scale and a prescribed salinity profile in normalized distance. It thereby relates concentrations at different stations through a common spatial construction. Its profile exponent is linked to the intrusion–flow exponent so that, with fixed end members "upstream" and "downstream", station concentrations retain the original G-model’s exponential dependence on G. This connection provides a useful starting point for AFTER-D and AFTERSIM, the models described here: both retain antecedent-flow memory and normalized-distance sampling, while differing in how strongly they prescribe the concentration profile.

A complementary modeling application is the synthesis of salinity boundary conditions at Martinez for Delta models such as DSM2. The Martinez boundary salinity generator represents the influence of the downstream estuary without requiring that the Delta model explicitly resolve the entire Bay. Its antecedent-flow and tidal components were developed by Ateljevich (2001) and subsequently recalibrated by Sandhu and Zhou (2015). This application requires more than an estimate of intrusion length or daily-mean concentration: the boundary must reproduce the slow response to changing outflow together with tidal timing, range, and asymmetry.

The approach considered here addresses these requirements by combining a slowly evolving salinity field with tidal sampling of that field. Antecedent flow represents the memory of freshwater forcing, while a compact filter of water level supplies an effective tidal displacement. Subtidal filling and draining are represented through an area-based adjustment to outflow, and tidal-energy terms allow additional modulation over the spring–neap cycle. Tidal concentration changes then depend on the slope and curvature of the profile sampled by the displacement. A curved profile produces asymmetric concentration fluctuations and a temporal mean that generally differs from the concentration at zero displacement.

The two formulations differ principally in their description of the longitudinal profile. AFTER-D uses a prescribed exponential-power curve. It extends the Ateljevich (2001) construction with flow adjustments, an explicit relationship among the spatial-profile, station-flow, and intrusion exponents, and tidal modulation represented through full profile evaluation or a first- or second-order approximation. AFTERSIM uses a fitted monotone curve. Its name refers to self-similarity: the salinity field retains a common shape in normalized distance as its physical length scale changes.

The resulting framework brings together the G-model’s outflow memory, DSG’s connection between intrusion length and spatial concentration, and Ateljevich’s stage-derived tidal displacement. AFTER-D uses a generalized DSG-type profile with an empirical station-flow exponent and a prescribed relationship among the flow, profile, and intrusion exponents. AFTERSIM retains the common normalized coordinate while estimating a monotone concentration curve. Approximate self-similarity supports this shared spatial framework without requiring either a particular profile shape or the original G-model’s exponential-in-G station dependence.

### 1.1 From a steady salinity profile to antecedent flow

The G-model begins with an idealized balance between seaward advection and landward dispersion. With constant cross-sectional area A, longitudinal dispersion coefficient K, and steady positive outflow Q, the one-dimensional solution is

$$
S(X)=s_b+(s_o-s_b)\exp\left(-\frac{QX}{AK}\right)
$$

The physical decay length is AK/Q. Increasing outflow contracts the salinity field; increasing dispersion stretches it. Equal inland increments reduce excess salinity by the same fraction. This simple exponential profile is a useful organizing approximation, although real estuarine geometry and dispersion vary in space and time.

Salinity does not immediately attain the equilibrium associated with current outflow. Denton and Sullivan replace steady Q in the concentration relation with antecedent flow G, calculated by nonlinear routing. At a station i, the resulting relation is

$$
S_i(t)=s_{b,i}+(s_{o,i}-s_{b,i})\exp[-\alpha_i G_i(t)]
$$

The station coefficient α_i summarizes the spatial attenuation, while G_i supplies memory. Independent station calibrations may use different α_i, end members, and routing parameters. Such fits can predict individual station records without necessarily defining one coherent spatial salinity field.

Ateljevich (2001) includes an empirical flow exponent n,

$$
S_i(t)=s_b+(s_o-s_b)\exp[-\alpha_iG(t)^n]
$$

This exponent changes the sensitivity of concentration to antecedent flow. It compensates empirically for departures from the simplest exponential-in-flow relation; it does not change the routing equation itself. Both AFTER formulations retain this freedom in flow response, explicitly through n in AFTER-D and through the fitted curve in AFTERSIM.

### 1.2 Intrusion length and normalized profile

The idealized G-model can also be written as an intrusion length and a common normalized curve. For a chosen reference concentration S_ref, let

$$
\tau_{\rm ref}=\ln\left(\frac{S_{\rm ref}-s_b}{s_o-s_b}\right)<0
$$

The distance at which the steady profile reaches S_ref is

$$
L=-\tau_{\rm ref}\frac{AK}{Q},\qquad
S=s_b+(s_o-s_b)\exp\left(\tau_{\rm ref}\frac{X}{L}\right)
$$

Thus normalized-distance similarity is already available in the idealized exponential profile, with L proportional to Q⁻¹. A more general empirical intrusion law and profile allow weaker flow dependence and spatial curvature:

$$
L=c(G/G_{\rm ref})^p,\qquad
S=s_b+(s_o-s_b)\exp[\tau_{\rm ref}(X/L)^m]
$$

At a fixed station, this profile has exponential-in-G^n dependence when n=−mp. Hutton et al. (2016) preserves the original n=1 station dependence by setting m=−1/p. AFTER-D permits n to differ from one while retaining this exponent relationship. AFTERSIM retains the normalized coordinate but estimates the profile rather than prescribing its exponential-power shape.

The resulting distinction is between the memory of outflow, the flow dependence of intrusion length, and the concentration curve in normalized distance. These are related modeling choices, but evidence for one does not independently establish the others.

## 2. Common model components

The common framework includes an empirical flow response, subtidal storage adjustment, and stage-derived tidal displacement. These components address different aspects of the observed EC signal.

| Component | Role | Model representation |
|---|---|---|
| Antecedent state G | Carries outflow history through nonlinear routing | Nonlinear routing with a specified initial state |
| Empirical flow sensitivity | Allows departure from the simplest exponential-in-G station law | Explicit global G^n in AFTER-D; an effective local sensitivity learned through the curve in AFTERSIM |
| Subtidal storage adjustment | Accounts for filling and draining using filtered stage and an effective area | An effective area multiplies the subtidal stage derivative |
| Stage-filter taps | Supply tidal gain and phase through effective displacement | No velocity observations or modeled trajectories are required |
| Tidal-energy adjustments | Allow response to vary with spring–neap conditions | Equivalent-flow adjustment in AFTER-D; coordinate and excursion scaling in AFTERSIM |
| Flow correction Δq | Diagnoses flow-equivalent discrepancies under a fixed fitted model | External inverse analysis, rather than an independently observed flow correction |

The energy adjustments act at different points in the two formulations. AFTER-D permits an energy-related equivalent-flow correction before routing; AFTERSIM scales the intrusion coordinate and excursion after routing. Both use stage-derived energy as an empirical predictor of spring–neap response.

## 3. Common flow and tidal coordinates

Let X increase upstream from a declared origin. EC is expressed in µS/cm. Denote freshwater background by s_b and a prescribed downstream end member, where used, by s_o.

A common storage-adjusted forcing is

$$
q_c(t)=q_{\rm NDO}(t)-A_s\frac{d\bar z}{dt}
$$

Here A_s is an effective storage area and $\bar z$ is subtidal stage. Rising stage reduces seaward flow; falling stage increases it. Stage, time, and area units are converted consistently with outflow in cfs.

Antecedent flow evolves as

$$
\frac{dG}{dt}=\frac{G(q_c-G)}{\beta}
$$

At positive constant forcing, G approaches q_c. Near equilibrium its response time is β/q_c: high-flow adjustment is faster than low-flow adjustment. Positive G can coexist with transient negative forcing. Integration in log G preserves positivity without truncating negative forcing.

Define the intrusion scale by

$$
L=c\left(\frac{G}{G_{\rm ref}}\right)^p,\qquad p=-0.19
$$

The reference flow makes the power dimensionless, and c has length units. The intrusion exponent p corresponds to Φ₂ in Hutton et al. (2016). Its adopted value, −0.19, is supported by the spatial calibration described in Section 6.

Stage filtration supplies displacement:

$$
\xi(t)=\sum_k a_k z_T(t-\ell_k),\qquad
r(t)=\frac{X_0-\xi(t)}{L(t)}
$$

Positive ξ means saltier sampling. The displacement has a zero-mean tidal convention and no freely fitted constant shift. It is a filtration analogue inferred from stage and EC.

Both models can be organized as S=F(r). At a single station L is an effective profile scale. A geographical interpretation as X2 requires validation against spatial observations and a consistent tidal-averaging convention.

## 4. AFTER-D: a prescribed profile with tidal modulation

For fixed end members and a reference concentration S_ref, define

$$
\tau_{\rm ref}=\ln\left(\frac{S_{\rm ref}-s_b}{s_o-s_b}\right)<0
$$

AFTER-D's prescribed profile is

$$
F_D(r)=s_b+(s_o-s_b)\exp(\tau_{\rm ref}r^m)
$$

Substitution of the intrusion law gives

$$
\ln\left(\frac{S-s_b}{s_o-s_b}\right)
=\tau_{\rm ref}\left(\frac{X_0-\xi}{c}\right)^m
\left(\frac{G}{G_{\rm ref}}\right)^n,\qquad n=-mp
$$

Thus

$$
p=-\frac{n}{m},\qquad m=\frac{n}{0.19}
$$

The same G^n scales the centered and displaced contributions. At zero displacement this is the familiar exponential-in-G^n station relation. The prescribed m–n–p relationship makes its spatial and tidal interpretation explicit.

This is a generalization of Hutton's fixed-end-member construction. Hutton fixes n=1, which implies m≈5.2 for this intrusion exponent. AFTER-D permits a fitted station exponent n while retaining the prescribed relationship. The performance evaluation in Section 7 uses m=2.9 and fitted n=0.549, giving p=−n/m≈−0.189. Thus its fitted exponent ratio closely approximates the adopted value.

### First- and second-order tidal versions

Write Y=ln[(S−s_b)/(s_o−s_b)] and Y_c=τ_ref(X₀/L)^m. Then

$$
Y=Y_c\left(1-\frac{\xi}{X_0}\right)^m
$$

The first-order approximation is

$$
Y\approx Y_c\left(1-m\frac{\xi}{X_0}\right)
$$

The second-order version adds

$$
Y\approx Y_c\left[1-m\frac{\xi}{X_0}
+\frac{m(m-1)}{2}\left(\frac{\xi}{X_0}\right)^2\right]
$$

These are expansions of the log-excess profile. Exponentiating even the first-order version produces nonlinear concentration variation. Full evaluation retains all orders and requires a valid profile coordinate; a noninteger power must not be evaluated on an inadmissible negative distance. The performance results in Section 7 use full profile evaluation.

AFTER-D draws on the common-power displacement construction in Ateljevich (2001), with the profile shape and flow adjustments specified explicitly. 

A pinned end member and zero log intercept avoid an exact amplitude redundancy. If both are free, only (s_o−s_b) exp(β₀) is identified. A variable downstream end member introduces an additional dependence on flow or intrusion length beyond a single common curve.

## 5. AFTERSIM: a fitted self-similar profile

AFTERSIM retains the same general coordinate construction and estimates a compact monotone curve:

$$
S=F_{\rm SIM}(r)=s_b+\exp[f(r)],\qquad
f(1)=\ln(S_{\rm ref}-s_b)
$$

A small spline represents log excess EC, with a concentration ceiling available for bounded predictions. Either representation retains a common concentration curve in r. Self-similarity concerns this common curve; it does not depend on the choice of exponential link.

AFTERSIM does not require globally constant m and n. Local slope measures can be defined, and under the common-coordinate hypothesis their ratio still reflects p, but they can vary along the fitted curve. In the evaluated fit, local m was about 3.0–3.7 across the usual Martinez range, with local n about 0.56–0.82. These values depend on the end-member convention used to define them. Agreement on p does not require agreement with Hutton's n=1 or its implied m.

The optional energy version uses

$$
G_e=G(E/E_{\rm ref})^{-\kappa},\qquad
\xi_e=\xi(E/E_{\rm ref})^{-\gamma},\qquad
L=c(G_e/G_{\rm ref})^p
$$

E is the low-pass of squared tidal stage. These are empirical coordinate adjustments, not measurements of mixing or stratification. With nonzero energy adjustments the model retains a common curve, while L depends on both G and E; it is no longer a flow-only scaling law.

### Centered concentration, range, and mean

For either model, r_c=X₀/L and S_c=F(r_c). Locally,

$$
S\approx F(r_c)-F'(r_c)\frac{\xi}{L}
+\frac12 F''(r_c)\frac{\xi^2}{L^2}
$$

Slope sets leading tidal amplitude. Curvature produces asymmetry and a difference between the centered concentration and temporal mean. For zero-mean displacement and a nearly fixed slow state,

$$
\langle S\rangle\approx F(r_c)
+\frac{\langle\xi^2\rangle}{2L^2}F''(r_c)
$$

The temporal mean therefore follows from averaging the complete tidal prediction. AFTERSIM estimates the slope and curvature from the common fitted profile; AFTER-D prescribes how they relate.

## 6. Estimation of the intrusion exponent

The adopted exponent p=−0.19 follows from spatial consistency between Martinez and Carquinez. A single-station record provides weak information about p because changes in the exponent can be compensated by reshaping the fitted profile and rescaling displacement. With a shared profile, two stations constrain the combination

$$
\frac{\ln(X_m/X_c)}{p}
$$

Station positions and the distance origin must therefore be specified to estimate p.

### Joint station calibration

Martinez and Carquinez were fixed at 54 and 45 km from the Golden Gate, respectively. The joint calibration grid tested p=−0.11, −0.14, −0.18, and −0.22, spanning values both less negative and more negative than the adopted exponent. A parabola through the weighted calibration objective gave a minimum at −0.189. The individual station minima were −0.196 at Martinez and −0.185 at Carquinez; both calibration biases crossed zero near −0.186. These results support p=−0.19 for the Martinez–Carquinez reach.

### Binned-profile comparison

A separate diagnostic compared daily station EC in the coordinate

$$
v=\ln(X/X_{\rm ref})-p\ln(G_e/G_{\rm ref})
$$

where X_ref and G_ref are fixed reference scales and G_e is the energy-adjusted antecedent state. This coordinate is proportional to log normalized distance up to an additive constant. Comparing binned station means avoids fitting the concentration spline, although it retains the estimated flow and energy coordinates. The smallest Martinez–Carquinez discrepancy occurred near p=−0.19 in both the calibration and the longer historical window.

### Literature agreement and spatial scope

The station-based estimate agrees closely with Hutton et al.'s Sacramento-branch exponent of approximately −0.193. Together, the joint calibration, binned-profile comparison, and literature agreement support the adopted value. Agreement on the intrusion exponent does not independently establish Hutton's prescribed profile shape or its n=1 station dependence.

Mallard Island comparisons indicate a steeper flow dependence in Suisun Bay. The joint model grids extended to −0.22 without bracketing the optimum there. The binned diagnostic gave minima of −0.22 for the calibration window and −0.25 for the longer window, with interpolated estimates around −0.23 to −0.24. These results suggest reach dependence or limitations of one origin and one power law across Carquinez Strait and Suisun Bay.

Distance uncertainty also matters: changing the Carquinez coordinate from 45 to 44.5 km changes the inferred exponent magnitude by about 6%. The adopted p is consequently a working scale for the Martinez application, rather than a universal Bay–Delta constant.

## 7. Deterministic comparison and the role of Δq inversion

The evaluation used DSM2 NDOI net of Suisun Marsh channel depletions, calibration from 2015-05-05 to 2025-09-01, and withheld evaluation from 2004-08-09 to 2015-05-04. EC residuals were evaluated at 15-minute resolution. The two configurations use equal residual weights; AFTERSIM includes its energy terms. AFTER-D uses the prescribed-profile configuration with s_o=60,000 µS/cm, m=2.9, and fitted n=0.549.

| Metric, µS/cm unless stated | AFTER-D | AFTERSIM |
|---|---:|---:|
| 15-minute calibration RMSE | 2163 | 2095 |
| 15-minute withheld RMSE | 2627 | 2610 |
| Daily calibration RMSE | 1474 | 1406 |
| Daily withheld RMSE | 2156 | 2138 |
| Calibration RMSE above 10,000 µS/cm | 2242 | 2154 |
| Calibration bias | +69 | +10 |
| Fresh-end log10 NSE, NDO above 60,000 cfs | 0.275 | 0.645 |

AFTERSIM improves these measures, although the unadjusted withheld 15-minute RMSE difference is small. Tidal range and envelope behavior remain important diagnostics: the AFTER-D fit underestimates range by roughly 4,000–5,000 µS/cm over centered EC of 2,640–15,000 µS/cm. Overall RMSE alone does not expose that behavior.

### 7.1 Inversion for a flow-equivalent discrepancy

Inversion asks what correction Δq(t), added to the supplied outflow, would make a fixed EC model reproduce the observations. The corrected antecedent state satisfies

$$
\frac{dG}{dt}=\frac{G[q_c(t)+\Delta q(t)-G]}{\beta}
$$

Positive Δq means additional outflow is needed to reduce modeled EC toward the observations. The profile, stage-filter coefficients, and deterministic routing parameters remain fixed. The inversion therefore estimates a discrepancy conditional on the calibrated model, rather than recalibrating its salinity–outflow relationship.

The problem is ill posed: different flow trajectories can produce similar antecedent states and concentrations. Regularization restricts the correction's magnitude and time variation. Two procedures provide complementary estimates with different regularization assumptions.

### 7.2 State-space inversion: UKF and RTS smoothing

The state-space procedure estimates antecedent flow and a slowly varying flow correction from subdaily EC. In its flow-only interpretation, the essential state is

$$
\mathbf{x}(t)=[\ln G(t),\Delta q(t)]
$$

An unscented Kalman filter propagates uncertainty through nonlinear routing and the EC profile, then updates the state when observations are available. A backward Rauch–Tung–Striebel smoother allows later observations to inform earlier corrections, accounting for the lag between a flow change and its salinity response. The smoothed reconstruction is therefore retrospective; the forward filter provides the causal estimate.

For the AFTERSIM inversion evaluated here, Δq follows a long-memory Ornstein–Uhlenbeck prior: it varies persistently but tends toward zero where EC supplies little information. Observation uncertainty combines absolute and relative EC error, allowing for unresolved tidal misfit. Additional antecedent-state noise and a persistent concentration-departure state are available, but both compete with Δq for residual variation. A flow-only interpretation requires those competing error channels to be disabled or constrained explicitly.

A separate regularized correction implementation uses a Matérn-3/2 prior for Δq and its rate of change, suppressing short-period fluctuations more strongly than the Ornstein–Uhlenbeck prior. This is an alternative within the state-space procedure; the long-record AFTERSIM results below use the Ornstein–Uhlenbeck formulation.

Posterior uncertainty and information gain matter as much as the fitted correction. Near the freshwater end member, EC changes little with G, so the observations provide weak evidence about outflow. A small correction in such a period may reflect the zero-centered prior rather than an accurate flow record.

### 7.3 Direct inversion: seasonal and continuous time splines

The second procedure specifies Δq as a low-dimensional spline and fits its coefficients by repeated forward evaluation of the unchanged EC model. The objective uses equally weighted daily-mean EC residuals on the concentration scale, together with a zero-centered coefficient penalty. The coefficient prior standard deviation is 3,000 cfs; an optional second-difference penalty controls additional roughness. Gauss–Newton uncertainty estimates are adjusted for autocorrelation in daily residuals.

A seasonal representation takes the form

$$
\Delta q(t)=A_y(t)C[\operatorname{doy}(t)]
$$

where C is a common seasonal curve and A_y is a year multiplier. The seasonal curve is fitted first with unit multipliers, followed by the multipliers with the curve held fixed. A periodic version joins the calendar year smoothly; grouped versions permit different shapes by era or water-year class.

A continuous time spline instead uses

$$
\Delta q(t)=\sum_j\theta_j B_j(t)
$$

with monthly knots over the full record. It does not impose a repeated seasonal shape. Years influence neighboring periods through spline continuity and antecedent-flow memory, rather than through a common annual pattern. This makes the continuous spline a useful cross-check on the state-space reconstruction.

The distinction is consequential in wet years. Shared seasonal shapes borrow information across years and can impose a pattern on periods where EC is uninformative. In the continuous spline and state-space approaches, weakly informed periods tend toward the zero-centered prior. Agreement between these two methods is consequently more persuasive than agreement among variants sharing one seasonal template, although both still depend on the same EC model and observations.

### 7.4 Inferred corrections and the historical shift

With AFTERSIM fixed and DSM2 NDOI net of Suisun Marsh channel depletions as the forcing, the state-space smoother and continuous spline generally agree within about 100–300 cfs on per-year corrections where EC is informative. Their largest differences occur during wet-year spring recessions and early summer.

The clearest common result is an August–October difference between 2005–2012 and 2013–2024. The table gives mean corrections added to the supplied outflow. C/D/BN denotes critical, dry, and below-normal Sacramento water years; W/AN denotes wet and above-normal years.

| Season | Era | Water-year group | State-space Δq, cfs | Continuous-spline Δq, cfs |
|---|---|---|---:|---:|
| Aug–Oct | 2005–2012 | C/D/BN | +1026 | +1139 |
| Aug–Oct | 2005–2012 | W/AN | +1159 | +1115 |
| Aug–Oct | 2013–2024 | C/D/BN | −28 | +15 |
| Aug–Oct | 2013–2024 | W/AN | +48 | −102 |
| Jun–Jul | 2005–2012 | C/D/BN | +878 | +589 |
| Jun–Jul | 2013–2024 | C/D/BN | −206 | −282 |
| Jun–Jul | 2005–2012 | W/AN | +3186 | +2565 |
| Jun–Jul | 2013–2024 | W/AN | +1660 | +1228 |

In August–October the inferred era difference is approximately 1,000–1,100 cfs and is similar across water-year groups. The difference exceeds the wet/dry contrast within either era. Seasonal-shape fits give a consistent August–October result when the eras are separated. Small mean corrections during the later period are partly expected because the EC model was calibrated on 2015–2025; the early-to-late difference is more informative than either absolute level.

The initial seasonal fits provide a compatible shorter-window result. For selected summers in 2014–2016 and 2020–2022, mean July–October corrections to DSM2+SMCD outflow were −14 to −82 cfs. For 2007–2009 they were +570 to +1,190 cfs, or about 16–26% of supplied outflow. Corrected outflow variants converged substantially despite differences in their original values.

June–July is less stable. Wet-year corrections are positive in both eras, but their magnitudes differ appreciably between procedures. They indicate that modeled salinity returns too early during the recession from high spring flow. Underestimated outflow and insufficient model memory can both produce this result; known high-flow EC bias further limits a literal flow-error interpretation. Monthly spline corrections also leave the fortnightly tidal-range deficit largely unresolved, so a slow Δq does not explain all model residuals.

### 7.5 Robustness and interpretation

Sensitivity analyses varied outflow source, model formulation, energy terms, and calibration window. Across the tested configurations, the August–October late-minus-early correction remained negative, with magnitude approximately 750–1,300 cfs. June–July retained a similar era difference for C/D/BN years, while wet-year estimates were more model dependent.

Reversing the calibration era moved the correction's absolute level but preserved its contrast. In the state-space August–October comparison, the later-calibrated model required about +1,080 cfs early and zero late; the earlier-calibrated model required about +150 cfs early and −910 cfs late. The era contrasts were therefore approximately −1,080 and −1,060 cfs. The salinity record identifies a relative discrepancy more robustly than it identifies which era's flow is correct.

The two procedures share observations, forcing, and the deterministic EC model. Their agreement supports the stability of the inferred discrepancy to regularization choice; it does not independently validate the model or prove an outflow-accounting change. Δq can represent actual outflow error, consumptive-use error, or omitted transport behavior. A common residual shift at Martinez and Carquinez supports a shared cause without uniquely identifying it.

### 7.6 Withheld performance under a simplified flow adjustment

The inverse results motivate a simple sensitivity test: add 1,000 cfs before 2013 and reevaluate the fixed EC model. This constant adjustment approximates the August–October discrepancy; it is not a substitute for the time-varying inversion, particularly during spring recession and wet-year early summer.

For AFTERSIM, the results are

| Withheld metric, µS/cm | Original outflow | +1,000 cfs before 2013 |
|---|---:|---:|
| 15-minute RMSE | 2610 | 2239 |
| 15-minute bias | +1311 | +476 |
| Daily RMSE | 2138 | 1668 |
| Daily bias | +1307 | +469 |

The 15-minute calibration-to-withheld RMSE gap falls from about 515 to 145 µS/cm. Residual bias remains, consistent with the inversion's larger and more variable corrections in some seasons. Extending the adjustment into 2013–2015 makes that interval worse, supporting the temporal distinction identified by inversion.

The unadjusted withheld scores remain the measure of prediction with the supplied outflow record. The augmented-flow scores show how strongly a shared historical discrepancy affects that evaluation. Together, the two inversion procedures and the sensitivity test indicate that out-of-fit model comparisons are difficult to interpret without examining the flow-equivalent residual structure. These adjusted scores are diagnostic, because the discrepancy was inferred using the salinity observations themselves.

## 8. Discussion

AFTER-D and AFTERSIM provide two compact representations of the same basic process: a slowly evolving salinity profile sampled by tidal displacement. AFTER-D is closely related to the Ateljevich (2001) approach, with a prescribed spatial shape and a linked m–n–p relationship. AFTERSIM estimates the common curve, allowing slope and curvature to respond more flexibly to the concentration regimes represented in the calibration data.

The evaluated AFTERSIM configuration improves calibration RMSE, bias, and fresh-end skill. The augmented-flow evaluation shows that much of its calibration-to-withheld penalty is associated with the common historical discrepancy. Tidal range, asymmetry, and envelope statistics remain essential alongside overall RMSE because they test the profile-sampling mechanism directly.

Several interpretation limits apply to both models. At one station, displacement gain and profile gradient can compensate. Intrusion scaling depends on the distance origin and station coordinates. Storage and energy effects can be correlated. A successful station fit therefore supports local EC prediction more directly than it establishes a unique physical excursion or a geographical X2 relation.

The inverse Δq analysis adds a complementary diagnostic by expressing residual changes in flow-equivalent units. It helps distinguish persistent, shared discrepancies from local concentration errors and makes out-of-fit comparisons more informative. Attribution to outflow accounting, consumptive use, or transport change requires evidence beyond salinity alone.

## References

Denton, R. A., and Sullivan, G. D. (1993). *Antecedent Flow-Salinity Relations: Application to Delta Planning Models.* Contra Costa Water District.

Ateljevich, E. (2001). “Improving Salinity Estimates at the Martinez Boundary.” Chapter 11, *Methodology for Flow and Salinity Estimates in the Sacramento–San Joaquin Delta and Suisun Marsh*, 22nd Annual Progress Report.

Hutton, P. H., Rath, J. S., Chen, L., Ungs, M. J., and Roy, S. B. (2016). “Nine Decades of Salinity Observations in the San Francisco Bay and Delta: Modeling and Trend Evaluations.” *Journal of Water Resources Planning and Management*, 142(3), 04015069.

Monismith, S. G., Kimmerer, W., Burau, J. R., and Stacey, M. T. (2002). “Structure and Flow-Induced Variability of the Subtidal Salinity Field in Northern San Francisco Bay.” *Journal of Physical Oceanography*, 32, 3003–3019.
