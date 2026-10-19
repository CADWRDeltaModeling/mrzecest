
# The AFTER (Antacedent Flow Tidal EC Reconstruction) Approach

## Requirements

The goals of the project are:

- Surriciently accurate empirical model of surface EC at Martinez based on outflow estimates and tidal properties (subtidal change and energy)
- Simple and fast re-training using integrated training tools
    - Should be able to retrain based on landscape/sea level change using Bay-Delta SCHISM
    - No expensive PEST apparatus or knowledge
    - Minimal machine learning and avoidance of relationships that cannot be written as formulas
    - Should utilize:
        - the original Ateljevich (2001) GLE training approach to reduce dimensionality
        - a full least squares for touch up with lazy evaluation of g()
        - quantify the advantages of doing this touch up
        - describe the significant shifts in training ability in recent years as more salinity-outflow states have been visited
- Fast and numerically safe integration: e.g. no negative values
- Full real time capability, migrating from an in-house Extended Kalman Filter to an Unscented Kalman Filter
- Address previous proposals such as flow inverse modeling and questions about whether salinity outflow relationships at Martinez have visibly changed

## mrzecest

The Delta Modeling Section has for years used emprical estimators at Martinez to fill in historical records and synthesize boundary
conditions for planning models using DSM2. The goal of this description is to describe changes to the formulation, numerical integration,
tuning and evaluation of this model and to describe sample applications that might present themselves from having the tool.

The discussion arises around the package `mrzecest`. 

The estimator uses a few things, derived from [Chapter 11 of the 22nd Annual Progress Report](https://sitesreservoirproject.riptideweb.com/references/REF23/Volume%202/App05A1_Surface_H2O_Model_Assum/Ateljevich_2001_Chapter_11_Improving_Salinity_Estimates.pdf):
The formulation is revised here.

`mrzecest` estimates electrical conductivity (EC) at Martinez using Net Delta Outflow (NDO) and tidal information.  
The formulation follows the conceptual framework developed in Chapter 11 of the 2001 Annual Progress Report, 
expressed in a modern, internally consistent form suitable for fitting and operational evaluation.

The estimator combines:
- **Antecedent transport dynamics** (a modification of the Denton *g-model*),
- **Tidal phasing effects** represented through a lagged elevation filter,
- **Energy-dependent stratification effects** that modulate effective transport,
- A **log-linear EC kernel** with physically interpretable bounds, mapping
  antecedent transport and tidal phase to EC between background and ocean salinity.

Two deterministic variants are maintained:

- **AFTER `revised_pinned`** (`example/model_ndoi_smcd_pinned.yaml`): the log-linear
  kernel with a logistic tidal gate and the stratification correction, described in the
  next several sections.
- **AFTERSYM** (`example/model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml`): the same antecedent-flow
  machinery with the tide treated as a displacement along a self-similar salinity profile,
  plus spring–neap terms on the intrusion length and the tidal displacement.
  It is the better model, and the recommended one; see
  [AFTERSYM: Self-Similar Profile Kernel](#aftersym-self-similar-profile-kernel).
  The version without the spring–neap terms is kept as
  `example/model_ndoi_smcd_ssgam_b0.19_k7.yaml`.

The package ships in two layers:

1. **Deterministic estimator** (`mrzecest.ec_boundary`) — the physically-based
   g-model + EC kernel described below. Fit once, evaluated forward with no
   dependence on observed EC.
2. **Data-assimilation layer** — an Unscented Kalman Filter / unscented RTS
   smoother that assimilates observed EC on top of the deterministic backbone,
   for gap-filling and for estimating error in NDOI. For AFTERSYM it is
   `mrzecest.ssgam_filter`; see
   [Data Assimilation with AFTERSYM](#data-assimilation-with-aftersym). The
   original layer for revised_pinned, `mrzecest.ec_filter`, is described in
   [Data Assimilation Layer](#data-assimilation-layer-ukf--urts-smoother-revised_pinned).



### Contents

- [Overview of the Algorithm](#overview-of-the-algorithm)
- [Inputs and Preprocessing](#inputs-and-preprocessing)
- [Modified Net Delta Outflow](#modified-net-delta-outflow)
- [Antecedent Transport (g-Model)](#antecedent-transport-g-model)
- [Stratification and Energy Effects](#stratification-and-energy-effects)
- [EC Kernel](#ec-kernel)
- [Model Fitting](#model-fitting)
- [AFTERSYM: Self-Similar Profile Kernel](#aftersym-self-similar-profile-kernel)
- [Getting Started](#getting-started)
- [Lessons Learned (deterministic kernel)](#lessons-learned)
- [Data Assimilation with AFTERSYM: Gap Filling and NDOI Error](#data-assimilation-with-aftersym)
- [Data Assimilation Layer (UKF / URTS Smoother, revised_pinned)](#data-assimilation-layer-ukf--urts-smoother-revised_pinned)
- [Applications: NDO Bias Estimation under the "Right Model, Wrong Flow Assumption"](#inverse)
- [Applications: Has The Salinity-Outflow Relationship Changed](#early-late)
- [Multivariate Extension: Martinez and Carquinez](#multivariate-extension)
- [Project Status](#project-status)

---



## Overview of the Algorithm

At a high level, the estimator proceeds in four stages:

1. **Construct physically meaningful features** from NDO and water level data.
2. **Evolve antecedent flow g(t)** using a nonlinear storage model that integrates outflow into a salinity-relevant history of outflow.
3. **Apply stratification-dependent corrections** tied to tidal energy and transport regime.
4. **Map transport and tidal phase to EC** through a bounded log-linear kernel.

Each step is described below.

---

## Inputs and Preprocessing

### Required Inputs

- **Net Delta Outflow (NDO)**  
  A regular time series (15-minute or hourly) representing Delta outflow in cfs. Common sources are Dayflow, DSM2 input 
  or SCHISM input. 

- **Water surface elevation at Martinez**  
  A regular time series at the same temporal resolution as NDO, with sufficient padding to support filtering.

No internal interpolation or gap filling is performed. Inputs must be complete and uniformly sampled.

---

### Feature Construction

All filtering and derived quantities are built once using a common routine:

- **Subtidal elevation**  
  A cosine–Lanczos low-pass filter applied to water level.

- **Tidal elevation**  
  The residual between raw elevation and subtidal elevation. It contains the tidal part just
  as the subtidal elevation represents the "net" part.

- **Tidal energy proxy**  
  A low-pass filtered version of squared tidal elevation. The idea of "tidal energy" is somewhat loosely
  used in Delta practice. Some practicioners have referred to tidal range as "energy" and it is certainly
  a reasonable but rather noisy proxy (not great if you are differencing in time). The time series sense 
  of "energy" is usually a smoothed form of the mean squared signal around its tidal mean. An implementation of 
  tidal energy calculation is provided in the vtools3 package. The formula looks like this:

$$
E(t) = \text{LP}_{40h}\!\left[\big(z(t) - \text{LP}_{40h}[z](t)\big)^2\right]
$$

  i.e. the tidal (non-subtidal) part of elevation, $z_{\text{tidal}} = z - \langle z\rangle$, is squared
  and then passed back through the same 40-hour cosine–Lanczos low-pass used for subtidal elevation. This
  is exactly the `energy` computed in `mrzecest.ec_boundary.build_features` (via `vtools3`'s `cosine_lanczos`)
  and is what feeds the energy weighting $w_{\text{energy}}(t)$ below.

- **Time derivative of subtidal elevation**  
  A centered finite difference, used to represent volumetric filling and draining effects on outflow.

- **Lagged tidal matrix**  
  A set of phase-shifted tidal elevations:

$$
z_k(t) = z\bigl(t + (k_0 - k)\,\Delta t\bigr)
$$

These are **not summed initially**; the summation happens inside the EC kernel.

  The spacing of these lags — a compact, uniform comb of taps spanning roughly
  $\pm(k_0)\Delta t$ around zero lag (e.g. `dt=3h`, `k0=6`, `filter_length=13` in
  [`example/model.yaml`](example/model.yaml) spans $\pm18\,\text{h}$ in 3 h steps) —
  is inspired by the Munk and Cartwright (1966) **response method** for tidal
  analysis/prediction. Rather than fitting each tidal species (semidiurnal,
  diurnal, ...) separately with its own harmonic constituents, the response
  method convolves a single compact set of lagged-input weights against the
  raw (or gravitational) forcing and lets that one lag structure implicitly
  capture the response across species. The EC kernel borrows exactly this
  idea: instead of decomposing $z(t)$ into individual tidal constituents and
  fitting per-species amplitude/phase response, it fits one small set of
  lag coefficients $a_k$ against the raw tidal elevation and lets the fit
  discover whatever species-dependent phase/amplitude response is present in
  the data. Munk and Cartwright's own treatment is explicitly species-by-species
  (separate response weights for each tidal band); here a single lag structure
  is asked to do that job across all species at once, which is a real
  simplification — but it appears to work well enough in practice to be worth
  the compactness it buys.

This design ensures strict time alignment and eliminates ambiguity about where filtering occurs.

---

## Modified Net Delta Outflow

The estimator works with a modified outflow signal that attempts to account for volumetric
filling and draining of the Delta has modulating outflow:

$$
q_{\text{base}}(t) = \text{NDO}(t) + c_{\text{area}} \,\frac{d}{dt}\langle z \rangle
$$

where:
- $\langle z \rangle$ is subtidal elevation,
- $c_{\text{area}}$ is a fitted coefficient representing effective estuarine surface area.

At this stage, no tidal-energy correction is applied. This “base” signal defines the transport regime.

---

## Antecedent Transport (g-Model)

Transport memory is represented by the antecedent flow component of the Denton *g-model*:

$$
\frac{dg}{dt} = \frac{g\,(q - g)}{\beta}
$$

This equation describes how antecedent transport $g(t)$ evolves toward the current forcing $q(t)$ with a characteristic time scale controlled by $\beta$. 
It is appropriate to call this `g` but neither Denton nor Ateljevich consider the full AFTER framework to be "the g-model". 

In discrete time, the model is solved using an implicit trapezoidal (Crank–Nicolson) scheme, which is stable and preserves positivity for realistic parameter ranges. 
The model can survive period of negative outflow, which is fairly common both in the field and in the model input when things like the filling and draining (area-based)
correction or energy is considered. In this case simply delaying or anticipating the start of integration by a week usually does the trick. 
Once the model gets Cranking it usually traverses periods of negative q very well, producing positive g (the continuum equation does not have the negative g problem,
that is just an artifact of integration). 
Do NOT floor the modeified inflow -- it is a natural reaction, but it is significant and not correct.  

The result is a smooth, history-aware transport proxy that responds gradually to changes in NDO.

### Why the discrete solve is done in log-space

The continuous ODE has an important structural property: $g=0$ is an unstable
equilibrium when $q>0$, but a **stable, attracting** equilibrium when $q<0$. In
other words, the true continuous solution, started positive, never crosses zero —
even while the driving $q(t)$ swings negative — because the $g\,(q-g)/\beta$
right-hand side itself shrinks to zero as $g\to 0^+$ and never pushes through.
That guarantee is easy to lose when you discretize naively.

**The original discretization solved directly for $g_i$.** Applying trapezoidal
(Crank–Nicolson) to the ODE as written gives a *quadratic* equation in the unknown
$g_i$:

$$
g_i - g_{i-1} = \frac{\Delta t}{2\beta}\Big[g_{i-1}(q_{i-1}-g_{i-1}) + g_i(q_i-g_i)\Big]
$$

which was solved in closed form via the quadratic formula. The problem: under a
transient negative $q_i$, the discriminant can go negative (no real root) or the
selected root can come out negative — a discrete artifact with no continuous
counterpart. Since $g$ feeds forward as $g_{i-1}$ into the next step, **one bad
step poisons every subsequent step**, and there is no way to recover without ad
hoc clamping (which introduces its own bias and hides the underlying issue).

**The fix: substitute $u=\log(g)$ and solve for $u_i$ instead.** Since
$du/dt = \dot g / g = (q-g)/\beta$, the ODE in $u$ is:

$$
\beta\,\frac{du}{dt} = q(t) - e^{u}
$$

Applying the *same* trapezoidal rule to this equivalent equation gives, per step
($a \equiv \Delta t / (2\beta)$):

$$
u_i - u_{i-1} = a\Big[(q_{i-1}-e^{u_{i-1}}) + (q_i - e^{u_i})\Big]
$$

which is one scalar nonlinear equation in $u_i$ alone. Writing it as a root-find,

$$
F(x) = x - c + a\,e^{x} = 0, \qquad c = u_{i-1} + a\,(q_{i-1}-e^{u_{i-1}}+q_i),
$$

$F'(x) = 1 + a\,e^{x} > 0$ everywhere, so $F$ is **strictly increasing** (and
convex) for *any* real $q_i$ — the root always exists, is unique, and Newton's
method (seeded from $u_{i-1}$, which is an excellent guess since $a$ is tiny in
practice) converges reliably and quickly, typically in a handful of iterations.
The result is easy to translate back to regular $g(t)$.

The key benefit of the change is not just numerical convenience or accuracy,
but rather that it keeps the computations alive and relevant through low
flow periods: because $g_i =
e^{u_i}$ for *any* real $u_i$, positivity is enforced by construction — the
transformed unknown has no positivity constraint to violate in the first place,
so the discrete solve can never produce a negative or complex $g$, matching the
true continuum behavior exactly. Simpler hand-coded methods 
have either episodically failed (go negative and never recover)
or had the failures patched over with floors and ceilings that affect high salinity behavior.
This is even more likely when adjustments such as filling and draining are used on NDOI.

---

## Stratification and Energy Effects

### Motivation

Observed EC behavior shows that transport efficiency changes with tidal energy and flow regime. Specifically, at Martinez salinity
intrusion "explodes" during very weak neap tides when flow is modest and the longitudinal gradient is near Martinez. During these
periods, the time scale of transport is practically zero. In 3D we usually see very large (e.g. 10psu in practical salinity units) 
surface-bottom stratification at local sites. The stratification builds from tide cycle to tide cycle, an incipient form of 
what is sometimes called "runaway stratification". 

Rather than applying tidal energy as a direct additive term, the estimator adjusts **effective transport** in a regime-aware manner.

The term "front" below refers both to the physical environment conditions (salinity front is passing Martinez) and to the way the 
effect is modeled as an adjstment to $g_{\text{thr}}$, with the adjustment activated for low-medium values of salinity and then 
ramped away at values above 20ms/cm. For higher values of salinity, the dominant transport mechanisms are variants
of tidal stirring and the jet-sink balance at Benicia. Salinity intrusion is driven more by spring tide at that point, and the
effect is hard to incorporate because of colinearity with other factors such as subtidal filling and draining.

---

### Transport Regime Weighting

A **soft frontal weight** is constructed from the base transport:

$$
w_{\text{front}}(t)
= \frac{1}{1 + \exp\!\left[-\frac{g_{\text{base}}(t) - g_{\text{thr}}}{\alpha\,g_{\text{thr}}}\right]}
$$

- $g_{\text{thr}}$ is the transport level corresponding to a reference EC (e.g. 20 mS/cm) under mean tidal conditions.
- The transition width scales with $g_{\text{thr}}$, making the weighting dimensionless and robust.

This smoothly distinguishes background conditions from strong frontal exchange.

---

### Energy Weighting

Tidal energy modulates the strength of stratification effects:

$$
w_{\text{energy}}(t) = \frac{1}{1 + E(t)/E_{\text{ref}}}
$$

Low-energy conditions allow stronger stratification influence; high-energy conditions suppress it.

---

### Stratification Correction

The final correction applied to transport is:

$$
\Delta q(t) = c_{\text{energy}} \; w_{\text{front}}(t)\; w_{\text{energy}}(t)
$$

The **effective forcing** driving the g-model becomes:

$$
q(t) = q_{\text{base}}(t) - \Delta q(t)
$$

The g-model is then recomputed using this corrected forcing.

---

## EC Kernel

Electrical conductivity is modeled with a bounded log-linear kernel. The tidal
term is scaled by a **bounded logistic gate** $W(g)\in[0,1]$ (this replaces an
earlier, unbounded $g^{n_{\text{tide}}}$ factor — see *Lessons Learned*):

$$
\ln\!\left(\frac{EC(t) - S_b}{S_o - S_b}\right)
= \beta_0 + \beta_1 \, g(t)^{n_{\text{mean}}}
+ W\!\big(g(t)\big) \sum_{k} a_k \, z_k(t)
$$

$$
W(g) = \sigma\!\left(\frac{g - g_{\text{thr}}^{\text{tide}}}{\text{width\_frac\_tide}\;\cdot\;g_{\text{thr}}^{\text{tide}}}\right),
\qquad \sigma(x) = \frac{1}{1 + e^{-x}}
$$

where:
- $S_o$ is ocean EC,
- $S_b$ is background (river) EC,
- $\beta_0$ and $\beta_1$ are fitted mean-term coefficients,
- $n_{\text{mean}}$ controls sensitivity of the mean EC response to transport,
- $g_{\text{thr}}^{\text{tide}}$ and $\text{width\_frac\_tide}$ set the location and sharpness of the tidal gate,
- $a_k$ are lagged tidal coefficients.

Linearizing the exponential shows the observable EC tidal amplitude is
approximately $(EC - S_b)\,W(g)\times(\text{tidal swing})$: it **vanishes toward
fresh** through the $(EC - S_b)$ prefactor, and holds a **bounded plateau at high
salinity** because $W(g)$ is bounded and rises with $g$ (falls with salinity).

Note: the exponential form guarantees a *lower* bound $EC \ge S_b$ (a floor); it
does **not** by itself impose the upper bound $EC \le S_o$. In practice the fitted
coefficients keep the exponent negative.

---

## Model Fitting

Fitting is performed in two nested steps:

1. **Outer optimization**  
   Searches over physically meaningful nonlinear parameters:
   - $\log_{10}\beta$
   - $n_{\text{mean}}$
   - tidal-gate threshold $g_{\text{thr}}^{\text{tide}}$ and fractional width
   - area coefficient
   - energy coefficient
   - (optionally) ocean salinity

2. **Inner conditional fit**  
   Given $g(t)$, the EC kernel is fit using a Gamma GLM with a log link.

This separation keeps the optimization stable and interpretable, while allowing flexible nonlinear structure.

---

## AFTERSYM: Self-Similar Profile Kernel

AFTERSYM keeps the AFTER inputs, the area-adjusted outflow and the log-space g-model, and
the compact comb of lagged stage taps. It replaces the EC kernel, the tidal gate and the
stratification correction with one idea: **the station samples a slowly evolving,
self-similar salinity profile at a position displaced by the tide.**

Code: [`src/mrzecest/ssgam.py`](src/mrzecest/ssgam.py) (model, kernel, YAML),
[`src/mrzecest/ssgam_fit.py`](src/mrzecest/ssgam_fit.py) (fitting),
[`example/fit_ssgam.py`](example/fit_ssgam.py) (driver). `ec_est_yaml` recognizes an
AFTERSYM YAML (`tide: model: ssgam`) and dispatches to it, so existing evaluation scripts
work unchanged.

### Concept

- **Tide as displacement.** Ateljevich (2001) interpreted the filtered-stage term as a
  tidal displacement of the salinity field past the station, equivalently a trace-back of
  the water at Martinez. AFTERSYM takes that literally: the stage taps produce a
  displacement $\xi(t)$ in kilometres.
- **Self-similar profile.** Monismith et al. (2002) showed that the subtidal salinity field
  in northern San Francisco Bay is approximately self-similar in distance normalized by an
  intrusion length. Hutton et al. (2016) use an exponential-power profile whose shape is
  tied to its intrusion-flow exponent. AFTERSYM keeps the normalized coordinate but lets
  the data choose the profile shape with a small monotone spline. The exponential-power
  profile is one special case.
- **Centered, not averaged.** The profile and the displacement are fitted together to
  15-minute data, so the profile is the *tidally centered* profile by construction. Daily
  means are computed from the prediction. There is no separate conversion between mean and
  centered values, and no tidal gate: the way tidal range changes with salinity follows
  from the profile shape.

### Formulation

$$
L(t) = c\,\left(\frac{G(t)}{G_{\text{ref}}}\right)^{b}, \qquad
\xi(t) = \sum_k a_k\, z_k(t), \qquad
r(t) = \frac{X_0 - \xi(t)}{L(t)}, \qquad
EC(t) = S_b + \exp\!\big(f(r(t))\big)
$$

- $G$ is the antecedent outflow from the g-model, driven by the area-adjusted NDO
  $q_{\text{base}}$ (no stratification term).
- $L$ is the intrusion length scale (km). $X_0 = 54$ km is Martinez's distance from the
  Golden Gate, and $G_{\text{ref}} = 10{,}000$ cfs.
- $\xi$ is the tidal displacement (km), positive upstream. Upstream displacement means the
  station samples water from farther seaward, which is saltier.
- $f$ is a cubic B-spline in the normalized coordinate $r$ with **non-increasing
  coefficients**, so the profile decreases monotonically everywhere, including between
  knots. Beyond its outer knots it continues as a straight line on the log scale.
- **Anchor:** $S_b + e^{f(1)} = 2640$ µS/cm, enforced exactly by the parameterization.
  $L$ is therefore the X2 of the centered surface-EC profile implied at Martinez. It is a
  scale, not a calibrated X2.
- $S_b = 200$ µS/cm. There is no ocean end-member parameter.

### What self-similarity means at a single station

Because $L$ is a power of $G$, the model can be rewritten exactly as

$$
EC(t) = H\!\left(G\,(1 - \xi/X_0)^{-1/b}\right), \qquad H(G) = F\big(X_0/L(G)\big)
$$

where $H$ is the centered rating curve against antecedent outflow. The tide acts as a
multiplicative change to $G$, which is the trace-back interpretation. Two consequences:

- **The tidal response is the slope of the rating curve.** To first order
  $\partial EC/\partial\xi \propto dH/d\log G$. Tidal range is near zero when the station
  is on the flat fresh tail, largest in the mid-range, and tapers toward high salinity.
  This modulation of tidal range is a consequence of the profile, not a fitted gate.
- **The exponent $b$ is not identifiable from one station.** It trades off almost exactly
  against the gain of the taps; fits with $b$ from $-0.11$ to $-0.19$ are
  indistinguishable. It is fixed at $-0.19$, the value supported by the two-station fit; see
  [Stipulating $b = -0.19$](#stipulating-b---019).

[`example/self_similar_gate_diagnostic.py`](example/self_similar_gate_diagnostic.py)
tests the first consequence directly. It bins days by $\log G$ and computes
$R = (\text{EC range}/\xi\text{ range}) / |dH/d\log G|$, which should be constant.
Observed $R$ is flat (about 0.20 per km) for daily-mean EC above about 12,000 µS/cm,
about 25–35% higher between 2,500 and 8,500 µS/cm, and somewhat higher on neap than on
spring tides. Self-similarity is therefore a good description on the saline side and an
approximation on the fresh side.

### Fitting approach

The AFTER two-step (outer Powell search plus inner Gamma GLM) does not carry over: the
taps now sit inside the profile coordinate $r$, so the kernel is no longer linear in
them. AFTERSYM is fitted by weighted least squares on the EC scale
(`scipy.optimize.least_squares`, TRF) in two stages:

1. **Profile stage.** With $G$, $c$ and the taps held at their starting values, fit only
   the spline. Conditional on the coordinate this is a small monotone regression and
   converges quickly.
2. **Joint stage.** Fit everything together: $\log_{10}\beta$, $\log c$, the spline
   decrements and the 13 taps (about 22 parameters).

Details:

- **Monotonicity and anchor.** The spline coefficients are
  $\theta_j = \theta_1 - \sum_{i<j} e^{\phi_i}$, and $\theta_1$ is solved in closed form
  so that $f(1)$ meets the anchor. The optimizer works on unconstrained $\phi$.
- **Fixed:** `area_coef` (−4e9), $b$, $X_0$, $G_{\text{ref}}$, $S_b$, the anchor, and the
  knot vector (cubic, 7 basis functions, interior knots at quantiles of the starting $r$).
- **Weights:** equal. A relative error model (`--error-abs`, `--error-rel`, same form as the
  AFTER touch-up) is available; it improves the fresh end but introduces a negative
  calibration bias.
- **g caching.** Only $\beta$ touches the g-model integration, so $G$ is cached by
  $\beta$; every other Jacobian column reuses it.
- **Starting values.** A previous AFTERSYM model, or any model with taps in kilometres.
  $c$ is initialized from days whose daily-mean EC is near 2,640 µS/cm, the knots from
  quantiles of the resulting $r$, and the spline from a log-scale least-squares fit.
- Calibration window 2015-05-05 to 2025-09-01, as for AFTER.

```powershell
cd example
python .\fit_ssgam.py --seed model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml --energy both
python .\dsg_evaluate.py --plot-models pinned ssgam_b0.19_k7_energy
```

Fitted values (AFTERSYM): $\log_{10}\beta = 10.13$, $c = 75.9$ km ($X_0 = 54$ km). $L$ reaches
$X_0$ (the centered profile crosses 2,640 µS/cm at Martinez) near $G \approx 60{,}000$ cfs.

### Results against revised_pinned

This comparison is for AFTERSYM without the spring–neap term ($\kappa = 0$); see the
next section for its effect.

`ndoi_smcd` input; calibration 2015-05-05 to 2025-09-01, withheld 2004-08-09 to
2015-05-04. RMSE, MAE and bias in µS/cm unless noted.

| Subset | Window | revised_pinned RMSE / bias / NSE | AFTERSYM RMSE / bias / NSE |
|---|---|---|---|
| 15-min, all | calibration | 2159 / 230 / 0.953 | **2137 / 10 / 0.954** |
| 15-min, all | withheld | 2686 / 1476 / 0.918 | **2643 / 1322 / 0.921** |
| daily, all | calibration | 1521 / 227 / 0.973 | **1452 / 8 / 0.975** |
| daily, all | withheld | 2233 / 1471 / 0.932 | **2171 / 1318 / 0.935** |
| 15-min, EC > 10,000 | calibration | **2160** / −47 / **0.884** | 2207 / −117 / 0.879 |
| 15-min, EC > 10,000 | withheld | **2575** / 1293 / **0.825** | 2606 / 1243 / 0.821 |
| 15-min log10, NDO > 60,000 | calibration | 0.539 / 0.414 / 0.085 | **0.319 / 0.090 / 0.679** |
| 15-min log10, NDO > 60,000 | withheld | 0.554 / 0.450 / 0.029 | **0.317 / 0.130 / 0.683** |

- **Overall:** slightly better in both windows, with the calibration bias essentially gone.
  The withheld bias (+1,300) is the post-2013 shift toward saltier Martinez EC at the same
  outflow, common to every model.
- **Fresh end:** much better. Log-scale NSE above 60,000 cfs rises from near 0 to 0.68,
  and log10 RMSE in the 2017, 2019, 2023 and 2025 wet seasons falls from 0.35–0.51 to
  0.25–0.29.
- **Tidal range against NDO** now has the observed shape, peaking near 70,000 cfs;
  revised_pinned's tidal range varies little with flow in that range.
- **High salinity:** about 1–2% worse above 10,000 µS/cm.

### Spring–neap response of the tidal excursion

**Diagnostic.** [`example/summer_residual_drivers.py`](example/summer_residual_drivers.py)
regresses AFTERSYM's May–October residuals (2014–2016, 2020–2022) on candidate
drivers: tidal energy $E$ (40-hour low-pass of squared tidal stage), filling/draining,
filtered stage, and optionally wind. Findings:

- About 13–37% of the in-season daily-mean residual lies at roughly 7–31-day periods.
- Tidal energy is the leading driver there: positive in every year (pooled r = 0.42, no
  lag). At spring tides the model is too fresh, at neaps too salty. Filtered stage
  (r = 0.37, 2-day lead) and filling/draining (r = −0.27) follow; together they explain
  27% of that band.
- The tidal-range shortfall is concentrated at neaps (r = −0.52 with energy). Modeled
  displacement scales linearly with stage amplitude, so modeled range falls too far when
  the tide is weak.

**Terms.** Two one-parameter spring–neap terms, with $E_{\text{ref}}$ the May–October
median energy (2.51 ft²):

$$
L = c\left(\frac{G\,(E/E_{\text{ref}})^{-\kappa}}{G_{\text{ref}}}\right)^{b},
\qquad
\xi_{\text{eff}} = \xi\,(E/E_{\text{ref}})^{-\gamma}
$$

- $\kappa > 0$: spring tides act on the intrusion length like less outflow, so the daily
  mean is saltier at springs.
- $\gamma > 0$: displacement grows less than linearly with tidal amplitude.
- $\kappa = \gamma = 0$ is the original model.

**Fits** (equal weights, seeded from AFTERSYM):

| Subset | Window | $\kappa = \gamma = 0$ | $\kappa$ only ($\kappa$ = 0.134) | $\kappa$ + $\gamma$ ($\kappa$ = 0.14, $\gamma$ = 0.20) | $\gamma$ only ($\gamma$ = 0.17) |
|---|---|---|---|---|---|
| 15-min RMSE, all | calibration / withheld | 2137 / 2643 | 2109 / 2620 | **2102 / 2617** | 2132 / 2640 |
| daily RMSE, all | calibration / withheld | 1452 / 2171 | 1410 / 2142 | **1407 / 2139** | 1452 / 2169 |
| daily RMSE, EC > 10,000 | calibration / withheld | 1463 / 2133 | 1395 / 2087 | **1394 / 2085** | 1465 / 2133 |
| 15-min log10 NSE, NDO > 60,000 | calibration / withheld | 0.679 / 0.683 | 0.644 / 0.646 | 0.645 / 0.648 | **0.681 / 0.686** |

- **The gain comes from the intrusion-length term.** $\kappa$ alone delivers nearly all
  of it; adding $\gamma$ changes RMSE by 3–7 µS/cm, and $\gamma$ on its own changes the
  statistics very little.
- With $\kappa$, daily RMSE improves in most water years, most in the post-2013 dry and
  moderate years (2018 1404 to 1310, 2022 1229 to 1156, 2015 1475 to 1415, 2013 1922 to
  1837), and the 2015 and 2022 summer biases shrink. 2007 and 2024 are slightly worse.
- The $\kappa$ value comes from a first fit that put the exponent on $L$ directly
  ($\delta = 0.015$). That looked negligible, and the term was briefly removed. But $L$
  enters through $G^{b}$ with $b = -0.11$ (the value then in use), so $\delta = 0.015$ is equivalent to
  $\kappa = \delta/|b| \approx 0.14$ on outflow: at E = 2 E_ref, about a 10% reduction in
  effective outflow. The term is now restored in that outflow form.
- With $\kappa$, the model beats revised_pinned above 10,000 µS/cm (daily 1395 against
  1452). The fresh end gives back a little (log NSE 0.68 to 0.64; wet-season log10 RMSE
  up about 0.02 in 2017, 2019 and 2023), but stays far ahead of revised_pinned. A likely
  cause is that $\kappa$ also acts at high flow, where springs-saltier is not the
  governing mechanism.

**Diagnostic after the fits** (May–October, 2014–2016 and 2020–2022):

| Measure | $\kappa = \gamma = 0$ | $\kappa$ only | $\kappa$ + $\gamma$ |
|---|---|---|---|
| band residual vs energy, pooled r | 0.42 | 0.04 | −0.04 |
| band residual, joint $R^2$ (energy, filling, stage) | 0.27 | 0.12 | 0.13 |
| tidal-range residual vs energy, pooled r | −0.52 | −0.50 | **−0.16** |
| tidal-range residual vs energy, slope (µS/cm per ft²) | — | −1280 | **−386** |
| mean tidal-range residual (µS/cm) | — | 1703 | 1467 |

- $\kappa$ removes the spring–neap signal from the daily mean; $\gamma$ removes most of
  the neap tidal-range shortfall. Each term does its own job and leaves the other's
  diagnostic alone.
- The range shortfall persists in the drought years 2021 (r = −0.28) and 2022 (−0.43).
- What remains in the 7–31-day band is stage-related: filtered stage leads the residual
  by 3 days (r = 0.33, positive every year) and filling/draining is negative at no lag
  (r = −0.29). The model is too fresh while the Delta fills, peaking near the stage
  maximum, which suggests the storage (area) adjustment is undersized or mistimed. Wind
  is not ruled out.
- The modeled tidal range is still about 1,500 µS/cm too small on average, independent
  of tidal energy.

**Decision.** Both terms are adopted: AFTERSYM is now
`example/model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml` (`fit_ssgam.py --energy both`;
$\log_{10}\beta = 10.13$, $\kappa = 0.137$, $\gamma = 0.208$, $E_{\text{ref}} = 2.51$
ft²). $\kappa$ is adopted for the EC statistics; $\gamma$ adds little to RMSE but
corrects the spring–neap scaling of tidal range.

**Open.**
1. Storage: refit with a larger or free `area_coef` and check whether the stage-related
   band correlations shrink.
2. The constant tidal-range shortfall (an excursion-gain question).
3. Possibly fade $\kappa$ out at high flow to recover the fresh-end loss.
4. A hybrid tide, combining the revised_pinned gate with the displacement along the
   profile, is still unexplored.

### Known limitations

- **100–170 kcfs.** The daily mean is too salty (about 800 against 460 µS/cm at
  110 kcfs), and floods still produce high-tide spikes of 1,000–2,500 µS/cm where the
  observed EC stays near 200. Observed EC drops abruptly between 90 and 110 kcfs; the
  model declines smoothly. Errors there are small in EC units, so the equal-weight
  objective gives them little weight.
- **About 50 kcfs.** Tidal range is somewhat low, consistent with the higher $R$ found on
  the fresh side by the diagnostic.
- **Drought tidal peaks** are a little low (about 36–37k against 38–40k µS/cm).
- **Neap tidal range in summer** was 2,000–4,000 µS/cm too small without the energy
  terms. Modeled range swung from about 9–10k at neaps to 15k at springs; observed range
  stays near 12–15k. A flow correction does not touch this; the energy-scaled
  displacement ($\gamma$, above) removes most of the spring–neap part, leaving a roughly
  constant shortfall of about 1,500 µS/cm.
- **Spring–neap in the daily mean.** AFTERSYM has no stratification term like
  revised_pinned's; the energy term on the intrusion length ($\kappa$, above) is its
  counterpart, acting the opposite way: springs saltier. Roughly 14-day EC events in
  June–August (e.g. 2016, 2020, 2022) are not explained by tidal energy once $\kappa$ is
  in; they track filtered stage, and summer wind remains a candidate.
- **Data assimilation.** See
  [Data Assimilation with AFTERSYM](#data-assimilation-with-aftersym); the older
  `ec_filter` layer remains for revised_pinned.
- **Variants examined and not adopted:** flow-dependent excursion factors
  ($1 - k\sqrt{q}$, and a flood/ebb-asymmetric version) were fitted with $k \approx 0$;
  fresh-end error weighting improves the fresh end and withheld statistics but gives a
  calibration bias of about −530 µS/cm.

---

## Getting Started

### Fitting a Model

```python
from mrzecest.ec_boundary_fit import fit_mrz_ecest
from mrzecest.fitting_util import build_model_from_fit, write_model_yaml

x_res, coefs, ypred, front_spec, glm_result = fit_mrz_ecest(
    "fitting_config.yaml",
    elev=elev_series,
    ndo=ndo_series,
    ec_obs=observed_ec
)

model = build_model_from_fit(
    "fitting_config.yaml",
    x_res,
    coefs,
    front_spec=front_spec
)

write_model_yaml(model, "model.yaml")
```

---

## Testing

Main test files (`python -m pytest tests/ -o addopts=""`, see below for environment
setup):

- **`tests/test_gcalc.py`** (2 tests) -- the g-model ODE integrator (`gcalc`)
  against a closed-form analytical solution. For a constant NDO drive, `beta *
  dg/dt = g*(q-g)` reduces exactly to the logistic equation, whose solution is
  known in closed form. One test checks the numerical solution tracks the
  logistic curve to tight tolerance; the other confirms genuine second-order
  convergence by halving the time step (1h -> 15min) and checking the error
  shrinks by the expected ~4x factor, not just a fortuitous match at one
  resolution.
- **`tests/test_touchup.py`** (5 tests) -- the LS touch-up refinement
  (`touchup_least_squares`): pack/unpack round-tripping of the flat parameter
  vector, that the touch-up never increases SSE relative to the GLM seed fit,
  that bounds are respected, that a fixed `b0` is honored (excluded from the
  optimized vector), and the `compare_metrics` reporting helper.
- **`tests/test_read_model_yaml.py`** (2 tests) -- `model.yaml` validation,
  including that a missing `front` block is rejected.
- **`tests/test_ec_filter.py`** (12 tests) -- the UKF/URTS data-assimilation
  layer; see [Testing](#testing-1) under Data Assimilation Layer below for
  detail.
- **`tests/test_ssgam.py`** -- AFTERSYM: monotone and anchored profile, linear
  tails, the identity $EC(G,\xi) = H(G(1-\xi/X_0)^{-1/b})$, YAML round trip through
  `ec_est_yaml`, and recovery of a known model by the two-stage fit.
- **`tests/test_ssgam_filter.py`** (7 tests) -- the AFTERSYM UKF/RTS smoother:
  rejection of non-AFTERSYM models; with no observations it reproduces AFTERSYM's
  $G$ and EC; recovery of an injected NDO error, with the transport correction
  attributed to the flow error when there is no G error; a 3-day gap under a perfect
  model stays on the model; with the default flow-error configuration, gaps in EC
  from a biased NDO are filled much better than by AFTERSYM; the optional EC
  departure bridges gaps under a slow multiplicative error; and noisy fresh-water
  observations leave most of the flow error's prior uncertainty in place.

## Lessons Learned

Notes accumulated while revising the tidal formulation. These record *why* the
current form looks the way it does, and which alternatives were tried and rejected.

### Tidal term: bounded gate, not an unbounded power
- The original tidal factor $g^{n_{\text{tide}}}$ is **unbounded**. Pushed toward the
  values needed to place the amplitude correctly, it drove the inner Gamma–IRLS
  fit to the saturation rails (predicted ratio $\to 0/1$), producing
  `NaN`/`inf` weights and "estimation infeasible" failures. Normalizing
  ($ (g/g_{\text{ref}})^{n_{\text{tide}}} $) fixed the *scaling* but not the IRLS
  infeasibility.
- Replacing it with a **bounded logistic gate** $W(g)=\sigma((g-g_{\text{thr}}^{\text{tide}})/(\text{width\_frac\_tide}\cdot g_{\text{thr}}^{\text{tide}}))$
  keeps the inner GLM feasible everywhere, keeps the tidal design column linear
  (so the two-stage GLM still applies), and is physically interpretable: the
  threshold sets the salinity of the amplitude "knee" (~EC 10 mS/cm ↔ $g\approx20{,}000$ cfs) which
  is the threshold where amplitude stops growing and in fact starts to mildly decrease relative
  to average EC and outflow. A **fitted** width controls how flat the high-salinity plateau is.

### The observable tidal amplitude is multiplicative
- Linearizing the kernel, the EC tidal amplitude is $\approx (EC-S_b)\,W(g)\times$(tidal swing).
  It **must vanish as the estuary freshens** through the $(EC-S_b)$ prefactor.
- Consequence: an **un-gated additive** tidal term is unphysical — it would keep
  oscillating on fully fresh water. Tried and **rejected**.
- The fresh-side rise is handled by $(EC-S_b)$; the high-salinity roll-off (rarely
  reached at Martinez) is handled by $W(g)$. With $n_{\text{tide}}>0$-style rising
  behavior the amplitude is a broad interior bump, **not** monotone — there was no
  "contradiction" in the original sign.

### Tidal factor tied to the mean: the generalized DSG kernel
- **Form.** Setting $n_{\text{tide}} = n$ removes the unboundedness. With $\beta_0 = 0$,
  $y = g^n(\beta_1 + \sum_k a_k z_k)$: the ratio of the tidal to the mean term no longer
  depends on $g$, and $EC \le S_o$ holds whenever $\sum_k a_k z_k < -\beta_1$, a condition on
  the tide alone. To first order this is the DSG kernel (`tide: model: dsg`),
  $y = \beta_1 g^n (1+\xi/x)^m$, which is bounded for every tide because the tide multiplies
  the mean term. It is also the 2001 chapter's first form, before its final equation dropped
  n from the tidal factor.
- **What it generalizes.** Hutton's station relation with n free (Hutton's linked profile
  forces n = 1), the tide as a displacement, and the AFTER flow chain and stratification
  correction. In this family $b = -n/m$. m is set by hand (`--exponent`) as $n/|b|$ and is
  not enforced during the fit. At one station m only shapes the tidal asymmetry: m = 7 and
  m = 2.9 differ by about 10 µS/cm.
- **Weights.** `fit_dsg_touchup.py` defaults to an error model of 50 µS/cm + 10%, which
  favours the fresh end. With $S_o$ pinned at 60,000 it gave a calibration RMSE of 2,914;
  equal weights (`--error-abs 1000 --error-rel 0`) gave 2,174.
- **Pin $S_o$.** Free, it follows the weighting: 39,000 (fresh-weighted), 51,000 (abs
  1,200), 53,800 (equal weights). With equal weights, free (53,800, n = 0.61) and pinned at
  60,000 (n = 0.55) differ by 7 µS/cm: the same `so`–`b1`–`npow` ridge as revised_pinned.
- **Result** (`model_ndoi_smcd_dsg_so60_eq_m29.yaml`: $S_o$ = 60,000, equal weights,
  m = 2.9, x = 54 km; fitted n = 0.549, so n/m = 0.19). RMSE / bias in µS/cm:

  | | revised_pinned | DSG, m = 2.9 | AFTERSYM |
  |---|---|---|---|
  | 15-min, cal / withheld | 2159 / 2686 | 2163 / 2627 | **2095** / **2610** |
  | daily, cal / withheld | 1521 / 2233 | 1474 / 2156 | **1406** / **2138** |
  | 15-min EC > 10,000, cal | 2160 | 2242 | **2154** |
  | log10 NDO > 60,000 NSE, cal | 0.085 | 0.275 | **0.645** |
  | calibration bias | 230 | 69 | 10 |
  | tidal range error, EC 2,640–15,000 | −1,600 to −2,500 | −3,900 to −4,950 | −2,400 to −3,400 |

- It ties revised_pinned at 15 minutes with two fewer tidal parameters, is better daily,
  withheld and at the fresh end, and slightly worse above 10,000 µS/cm. Its weakness is the
  tidal range at moderate salinity, about twice the gate's shortfall: the data want a tidal
  factor that grows faster than $g^n$ through that range and then levels off, which is what
  the gate supplies. AFTERSYM gets it from the profile slope.

```powershell
python .\fit_dsg_touchup.py --so 60000 --so-fixed --error-abs 1000 --error-rel 0 --exponent 2.9 --x-station 54 --tag dsg_so60_eq_m29
```

### Memory law: Monismith (2017) dynamics for G (tried, not adopted)
- **Form** (`monismith_refined_proposal.md`, `src/mrzecest/memory_law.py`). The family
  $d\ell/dt = \ell^{\gamma}(\ell^{-k} - q)/(k\tau_0)$ for $\ell = L/L_0$, $k = -1/b$, maps exactly to
  $d\ln G/dt = (G/g_{\text{ref}})^{m}(Q_c - G)/\beta$ with $m = -b(1-\gamma)$, $\tau_0 = \beta/g_{\text{ref}}$.
  $\gamma = 1$ is the g-model, $\gamma = 0$ Monismith's prismatic law. Equilibrium and $\tau_0$ at
  $g_{\text{ref}}$ are shared, so the profile, taps and `beta_log10` keep their meaning and no
  parameter is added. Model key `memory_gamma` (`g_model` section; absent = 1),
  `fit_ssgam.py --memory-gamma`. The UKF, seasonal inverse and `fit_ssgam_multi` reject
  `memory_gamma != 1`.
- **Where it acts.** Relative to the g-model, the response rate is scaled by
  $(G/g_{\text{ref}})^{0.19}$: slower below 10,000 cfs, faster above. Martinez sits at 10,000 µS/cm
  near G ≈ 26,000 cfs and at 5,000 near 44,000 (steady profile), so in the regime of interest
  Monismith is 10–30% *faster*, not slower.
- **Results** (refits from the same seeds, b = −0.19). 15-min RMSE cal / withheld:

  | | no energy | with energy (AFTERSYM) |
  |---|---|---|
  | γ = 1 (g-model) | 2128 / 2636 | 2095 / 2610 |
  | γ = 0 (Monismith) | 2126 / 2629 | 2092 / 2601 |
  | γ = 2 | 2145 / 2658 | – |
  | γ = 3 | 2182 / 2697 | – |

  The refit moves `beta_log10` against γ (10.132, 10.121, 10.106, 10.086 for γ = 0–3), which
  cancels most of the change in response speed. Monismith costs a little at the fresh end
  (log10 NDO > 60,000 NSE, cal, 0.645 → 0.625 with energy).
- **Salinity return after spring freshening** (`example/memory_event_diagnostics.py`): every
  model returns salinity early, median about 7 days at 5,000 µS/cm (cal and withheld) and 2
  (cal) to 10 (withheld) days at 10,000. The lag is unchanged within about a day across γ = 0–3,
  with or without energy. The early return is not a memory-law effect; candidates are spring
  outflow accounting (consistent with the positive wet-year Jun–Jul flow error) or an omitted
  process.
- **Flow pulses** (same script, 40 pulses): the minimum EC is too salty, log10(model/obs)
  0.12 cal and 0.25 withheld; Monismith reduces this slightly (0.10 / 0.22). Timing of the
  minimum is within about 2 days.

```powershell
python fit_ssgam.py --seed model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml --energy both --memory-gamma 0
python memory_event_diagnostics.py --models ssgam_b0.19_k7_energy ssgam_b0.19_k7_energy_mg0 --thresholds 5000 10000 15000
```

### Observed amplitude–salinity shape (from the diagnostic)
- Tidal EC amplitude rises steeply to subtidal EC $\approx$ 10 mS/cm, then a broad
  **high plateau** (~14–16 mS/cm) with a slight decline; the fully-marine roll-off
  is essentially **unobserved** (subtidal EC tops out ~31 mS/cm; marine saturation
  is rare, fresh saturation is common). So we fit the rise + plateau and do **not**
  impose a marine roll-off in range. A single logistic gate with fitted width
  reproduces this; the gentle mid-hump is a minor, cosmetic residual.

### Objective function matters
- The inner **Gamma deviance (log link)** is a *relative-error* measure dominated by
  low-EC points, so it under-weights high-EC amplitude — leaving a ~15% low bias on
  the plateau. **RMSE / least-squares** value high-EC absolute error.
- Up-weighting the GLM toward high EC (`var_weights = y**weight_power`) was tried to
  lift the plateau. It **destabilized the outer fit** (the search re-solved and
  collapsed `energy_coef`) and worsened the rising limb without lifting the plateau —
  **reverted** (`weight_power = 0`; knob retained). The ~2 mS/cm plateau bias is
  accepted as cosmetic.
- With the improved gate, the GLM and least-squares objectives **reconciled**
  (per-sample deviance became ~equal) — a good sign the *form* improved rather than
  one objective being traded for another.

### Fitting window / data
- Originally we fit on **2004–2016**, but we ultimately found that the the saltier, 
  narrower 2018–2024 window contains a better and broader variety of regimes. To put 
  it simply, it is fairly easy to fit the late period and match a lot of the early period but
  not vice-versa. Also, the 2014-2016 drought and possibly its shoulder years seem
  seem to stand out as an anomaly either way.
- **DSM2** historical model based NDOI originally ended at 2018-01. Extended DSM2 NDOI series
  (with and without Suisun Marsh channel depletions, SMCD) now run through 2026-07, so DSM2 and
  **Dayflow** (through ~2025-09) can be fit on the same 2015–2025 window. See
  [NDO source comparison](#ndo-source-comparison-dayflow-vs-dsm2-vs-dsm2smcd) below.
- Fixing $\beta_0=0$ anchors $S_b$ as the asymptotic-low EC. The least-squares
  "touch-up" honors this (`fit_run.inner.b0.fix`).

### NDO source comparison (Dayflow vs DSM2 vs DSM2+SMCD)
- Martinez is seaward of Suisun Marsh, so the physically appropriate input is NDO **net of
  Suisun Marsh channel depletions** (`ndoi_smcd` in `example/ndo_chooser.py`). DSM2 without
  SMCD (`dsm2`) was kept only as a control to isolate the SMCD effect.
- Inputs: DSM2 NDOI runs ~700–900 cfs above Dayflow in Jun–Sep and ~700 cfs below in
  Nov–Feb. SMCD lowers DSM2 by ~150–250 cfs in summer and ~500 cfs in October — small
  next to the DSM2–Dayflow difference.
- Fit on 2015-05 to 2025-09 and scored on that window and on a held-out 2004-08 to 2015-05
  window, including **swapped-input** runs (each fitted model driven by every NDO source):
  - **Fit window**: DSM2-family inputs beat Dayflow (~2,160–2,200 vs ~2,350 µS/cm
    15-min RMSE; ~13% better daily). A Dayflow-fitted model also scores better when
    driven by DSM2/SMCD NDO than by its own input, so the gain is in the input, not
    in parameters adapting to it.
  - **Held-out window**: the ranking reverses — Dayflow input is best, SMCD input worst,
    regardless of model. Most of the reversal is WY2009–2010 (DSM2-family ~3,100–3,500
    vs Dayflow ~2,500–3,000), plus smaller losses in WY2005 and 2007.
  - SMCD vs plain DSM2 is within ~10–25 µS/cm in the fit window and ~70 µS/cm worse
    held-out — smaller than year-to-year variation. The choice between them rests on
    physics (Martinez is below the marsh), not on skill.
- Held-out 15-min RMSE across all variants is ~2,500–2,800 µS/cm, about the 2,828 µS/cm
  reported by Ateljevich (2001) for a 1993–94 validation. That earlier figure came from a
  short, adjacent, drought-adjacent fit/validation pair with strongly autocorrelated
  residuals (AR1 ≈ 0.9), so it should be read as one draw from a period-sensitive
  distribution rather than as a benchmark.

### Parameter identifiability: `so`, `area_coef`, `b1`
- **Check that bounded parameters actually moved.** In the original config `so` started
  *on* its upper bound (`x0: 0.55`, bound 0.55) and `area_coef` started next to its
  bound. Three fits on different NDO sources returned `so` = 54,680.706456… and
  `area_coef` = −2,998,107,942.82… identical to every digit: Powell took one bounded
  step and never revisited them. Start `x0` inside the bounds and compare against `x0`.
- **`so` profile** (other outer parameters held at fitted values, inner GLM refit):
  deviance minimum ~57,700 µS/cm for all sources, but shallow; RMSE in EC units
  prefers ~52,500 (the Gamma-deviance vs absolute-error tradeoff again). Freed to
  [45k, 65k] jointly with the other parameters, `so` **ran to the 65k bound** with
  `b1` roughly doubling to compensate — the "bolts for that boundary" behavior the
  original config comment warned about. With $\beta_0=0$, `so`, `b1` and `npow` lie
  on a ridge: the data constrain the EC(g) curve over the observed range of `g`,
  not the three separately. **Pinned at `so` = 60,000** (upper end of ocean EC).
- **`area_coef`**: the deviance kept improving past the old −3e9 bound (Monismith
  estimate). Freed to [−8e9, 0], it settled at −6.6e9 to −7.6e9, with `energy_coef`
  also roughly doubling. Independently, regressing (gauged western-Delta outflow at
  Rio Vista + Threemile + Jersey Point + Dutch Slough, and SCHISM-modeled subtidal flow
  at Martinez/Chipps from the 2014 hindcast) minus daily NDO on $d\,\text{elev\_filt}/dt$
  gives $|A| \approx 4.0\times10^9$ ft², with a good fit at ~2–10 day periods
  (`example/ndo_area_coef_from_gauges.py`, `example/ndo_area_coef_from_schism.py`).
  **Pinned at −4.0e9** (config sign convention).
- **The tidal-filter phase corroborates the 4e9 value.** At 1 and 2 c/d the `afilt`
  gain/phase was essentially identical across baseline, free and pinned fits, even
  though the individual taps changed sign pattern completely (the response, not the
  taps, is what is identified). Below ~0.8 c/d it was not: baseline ≈ +5 dB/0°;
  free-`area_coef` fit −10 to −20 dB with a **180° phase flip** and a notch near
  0.72 c/d; pinned at −4e9, +1 to +3 dB/0° (notch near 0.75 c/d remains). The
  sign-flipped low-frequency response is the filter cancelling an oversized
  filling/draining correction, so the extra area beyond ~4e9 was compensation, not
  physics.
- **Pinned result** (`example/fitting_config_pinned.yaml`, `so` = 60k,
  `area_coef` = −4e9), referred to elsewhere as **revised_pinned**:
  `area_coef` = −4e9): matches or beats the free fit with physically sensible values.
  15-min RMSE, matched input, baseline → free → pinned:

  | Window | Dayflow | DSM2 | DSM2+SMCD |
  |---|---|---|---|
  | Fit 2015–2025 | 2368 → 2347 → 2351 | 2195 → 2175 → 2167 | 2188 → 2163 → 2161 |
  | Held-out 2004–2015 | 2548 → 2493 → 2504 | 2655 → 2637 → 2614 | 2727 → 2706 → 2686 |

- **What `b1` means.** With $\beta_0=0$ the tidally centered mean is
  $\overline{EC} = S_b + (S_o-S_b)\exp(b_1 g^n)$. `b1` is not a time rate (that is
  $\beta$); from the steady advection–dispersion profile behind the G-model,
  $-b_1 \approx x_{\text{MRZ}}/(KA)$ for $n=1$ — distance to Martinez in dispersion
  units, i.e. how far up the salinity profile Martinez sits per unit outflow. A more
  readable form is the outflow e-folding scale $g_e = (-1/b_1)^{1/n}$ (reported as
  `g_efold` by `example/compare_ndo_fits.py`). With `so` pinned, $g_e$ ≈ 8,030 (Dayflow),
  8,380 (DSM2), 8,150 cfs (DSM2+SMCD). It is comparable across fits only with `so` and
  `npow` fixed; drift in $g_e$ between periods would indicate a change in $x/(KA)$
  (dispersion, geometry, sea level) or NDO accounting errors absorbed into it. `b1`
  matters most for extrapolation to very low outflow, where EC approaches `so`.

### Fitting/comparison tools
- `example/fitting_example.py --ndo-source {dayflow,dsm2,ndoi_smcd} --config <yaml> --tag <name>`
  writes `model_<src>[_<tag>].yaml`, `freqresp_*` and `fit_eval_*`; tags keep variants apart
  so fits can run concurrently.
- `example/compare_ndo_fits.py [--tag ...]`: NDO differences, parameters (incl. `g_efold`),
  frequency responses, and RMSE for every model × NDO input × window.
- `example/profile_so.py`: deviance/RMSE profiles over `so` and `area_coef`.
- `example/plot_ec_series.py [--tag ...]` and `example/plot_ndo_series.py`: interactive
  Bokeh HTML of observed vs estimated EC and of daily NDO by source.

### LS touch-up performance: g-caching Jacobian (implemented)
- `touchup_least_squares` calls `scipy.optimize.least_squares` (TRF). Previously
  it passed no `jac`, so SciPy finite-differenced the Jacobian: ~`n+1` residual
  evaluations per Jacobian for the ~20-parameter vector (6 outer + `b1` + 13
  `afilt`, `b0` fixed). Each residual evaluation is a full forward pass
  dominated by two sequential `gcalc` integrations over the fit window, so one
  Jacobian ≈ ~21 forward integrations — the bottleneck of every LS iteration.
- **Code-verified dependency structure**: of the 6 outer params, only
  `beta_log10`, `area_coef`, and `energy_coef` actually feed the `g`-model
  integration (`ndomod_base`/`gcalc`, twice per forward pass). The other 3 outer
  params (`npow`, `g_thr_tide`, `so`) plus all inner linear params (`b0`, `b1`,
  `afilt`) only affect `ec_kernel` *given* an already-computed `g` — so 17 of
  the ~20 columns never need to touch `gcalc` at all.
- **Implemented fix**: `touchup_least_squares` now passes a custom `jac=` to
  `least_squares`. The forward pass is split into `compute_g(beta_log10,
  area_coef, energy_coef)` (the expensive integration) and
  `residual_given_g(g, ...)` (the cheap kernel-only tail), with a single-slot
  cache on `g` keyed by the exact `(beta_log10, area_coef, energy_coef)` triple.
  The custom Jacobian is still a forward-difference (not a hand-derived
  analytic/adjoint gradient — same numerical behavior as before), but it only
  re-runs `compute_g` for the 3 g-affecting columns and reuses the cached `g`
  for the other 17. Measured on the synthetic fixture in
  `tests/test_touchup.py`: **170 actual `gcalc` calls** for a fit that would
  need **~778** with the old uncached finite-diff Jacobian — about a **4.6×**
  reduction in integrations, better than the earlier ~3× estimate because
  `npow`/`g_thr_tide`/`so` turned out not to need `g` either.
- A **full adjoint** (reverse sweep through the `gcalc` recurrences + gate +
  kernel) would still get the whole Jacobian in ~1-2 passes instead of ~4
  (fewer integrations, plus cleaner Gauss–Newton steps from an exact vs.
  finite-diff gradient), at the cost of hand-deriving the reverse of the
  implicit trapezoidal `g`-recurrence (numba doesn't autodiff) and a
  gradient-check harness. Given the g-caching fix already removes most of the
  redundant integration, the adjoint is not currently planned — the outer
  Gamma-GLM Powell search (many inner IRLS fits) is likely the bigger
  wall-clock cost in practice, and an adjoint does nothing for that.

### GLM outer-loop performance: warm-start + IRLS tolerance (implemented)
- Confirmed via profiling (`example/glm_call_profile.py`) that the g-model
  integration (`gcalc`, numba-JIT) is **not** the outer-loop bottleneck: it
  runs in ~23ms/call steady-state on the full ~254k-row fit window. The
  bottleneck is the **inner Gamma-GLM fit** (`sm.GLM(...).fit()`, IRLS) inside
  `_fit_glm_given_g`, at ~3-4s/call, called twice per `outer_fit` evaluation.
- **Warm start**: `_fit_glm_given_g` accepts a `start_params` vector, and
  `outer_fit` caches the previous outer-iterate's converged GLM params
  (module-level `_warm_start` dict, reset per `fit_mrz_ecest` call) and passes
  them as the next call's IRLS starting point. Since consecutive Powell
  iterates are usually nearby in parameter space, this cuts IRLS iterations
  substantially: measured ~5.5× faster when re-fitting at the *same* point,
  ~30% faster at a realistic *nearby* (perturbed) point.
- **IRLS tolerance mismatch**: statsmodels' `GLM.fit()` default `tol=1e-8`
  converges the inner deviance to near machine precision (~26 IRLS iterations
  on this dataset) — far tighter than the outer Powell optimizer's own
  `tol=5e-3` can even use. Swept `glm_tol` from `1e-8` down to `1e-3` and
  found the converged deviance/params are unchanged to ~1e-8 relative or
  better at *every* tested value (rel_diff on deviance ~2e-16, i.e. machine
  precision, at all tolerances tested) — no accuracy is actually being bought
  by the tight default. `_fit_glm_given_g`'s `glm_tol` default was loosened
  from `1e-8` to `1e-4` (~26 -> ~19 IRLS iterations, ~25% faster per call),
  which is safe enough to apply everywhere, including the final reported fit.
- These two fixes are complementary and stack: warm-start reduces how many
  IRLS iterations are needed to *start* converging from a good point; the
  looser tolerance reduces how many iterations "converged" requires once
  close. Diagnosing this kind of nested-optimizer slowdown is a case where
  microbenchmarking isolated pieces (with explicit JIT warm-up vs.
  steady-state separation) is far more efficient than repeatedly re-running
  the full multi-minute end-to-end fit.

---

## Data Assimilation with AFTERSYM

The data-assimilation layer for AFTERSYM serves two purposes:

1. **Gap filling** of the Martinez EC record, keeping observed values and filling
   missing ones with an estimate that follows the observations on either side of a
   gap.
2. **NDOI error estimation**: a slowly varying error in outflow, read from how far
   the observed EC departs from AFTERSYM.

Both use one engine and one configuration,
[`src/mrzecest/ssgam_filter.py`](src/mrzecest/ssgam_filter.py): an Unscented Kalman
Filter forward pass and an unscented Rauch–Tung–Striebel (RTS) smoother. AFTERSYM's
fitted parameters are held fixed; only the state is estimated. The departure of
observed EC from AFTERSYM is carried by a **flow error** on NDO, passed through the
g-model. One
run therefore gives both products: the smoothed EC fills gaps and the flow error is the
NDOI error estimate. The forward pass alone is the real-time estimate; the smoother
also uses later observations and is the hindcast estimate. Outflow is DSM2 NDOI net
of Suisun Marsh channel depletions (`ndoi_smcd`), the input AFTERSYM was fitted with.

The older layer built on revised_pinned is described in
[Data Assimilation Layer (revised_pinned)](#data-assimilation-layer-ukf--urts-smoother-revised_pinned).
The design carries over its main findings: the flow discrepancy as the carrier of
model error (it worked best there too), the 80-day / 500 cfs prior, and tuning by
held-out error rather than likelihood.

### State

$$
x = [\log G,\; b_q,\; d]
$$

- **$G$**, the antecedent outflow, is stepped forward with the same log-space
  Crank–Nicolson g-model as the deterministic estimator, driven by
  $q + b_q$, where $q$ is the area-adjusted NDO. An optional **G error**
  (`g_error_per_day`, off by default) adds a random walk directly to $\log G$ at each
  step, for transport error that is not outflow error. It is off because it competes
  with the flow error: its kicks fade only through the g-model's own pull toward the
  forcing (about 30 days at 5,000 cfs, 8 days at 20,000 cfs), so it is not a fast
  term and takes slow content that belongs to the flow error (see
  [the partition](#partition-between-flow-error-and-g-error)).
- **$b_q$** (cfs), the **flow error**, is a mean-reverting (Ornstein–Uhlenbeck)
  process with memory $\tau_q$ and stationary standard deviation $\sigma_q$:

$$
b_{q,k+1} = \phi_q\, b_{q,k} + w_k,\qquad \phi_q = e^{-\Delta t/\tau_q},\qquad
w_k \sim N\!\left(0,\ \sigma_q^2(1-\phi_q^2)\right)
$$

  It reaches EC only through the g-model lag. Without information it relaxes to zero
  with e-folding time $\tau_q$.
- **$d$**, the **EC departure**, is optional and off by default (`sigma_dep = 0`): a
  persistent model error added to $\log(EC - S_b)$, OU with memory `tau_dep_days`.
  It is model error, not observation error. It helped 6-hour gaps in one window but
  made the results depend on its memory; see the backtest results.

### Observation

The observation is AFTERSYM itself, compared with observed EC on the EC scale:

$$
EC = S_b + \exp\!\big(f(r) + d\big), \qquad
r = \frac{X_0 - \xi_{\text{eff}}}{L\!\left(G\,(E/E_{\text{ref}})^{-\kappa}\right)}
$$

with $f$, $L$, $\xi_{\text{eff}}$ and the energy terms exactly as in
[AFTERSYM](#formulation). Observed EC is used as is, including values below
$S_b = 200$.

**Observation error** (the only use of that term here) is set on the EC scale, in the
same form as the fitting error model, at the predicted EC:

$$
R_k = \sigma_{\text{abs}}^2 + \left(\sigma_{\text{rel}}(EC_k - S_b)\right)^2
$$

It is not part of the state and is not carried anywhere.

- Fresh water carries almost no information about outflow: at 150,000 cfs EC changes
  by about 2 µS/cm per 1,000 cfs. The test suite checks that noisy fresh observations
  leave $b_q$ near its prior.
- An earlier version compared on the log scale, $\log(EC - S_b)$, with observations
  below $S_b$ floored. With only the flow error left to absorb it, the floor biased
  fresh observations and pushed $b_q$ up by hundreds of cfs in wet periods. Comparing
  on the EC scale removes the floor.
- $\sigma_{\text{rel}}$ also stands for AFTERSYM's tidal-scale misfit, which is not
  white. Set too small (0.05), the model-error states followed each tidal-phase
  residual and carried it into gaps, where it changes sign every few hours; gap
  filling was then worse than AFTERSYM alone. 0.2 is about AFTERSYM's 15-minute
  misfit relative to $EC - S_b$.

### Settings

One configuration serves both workflows (`SsgamFilterConfig()` defaults), except that the
NDOI-error run inflates the observation error (below):

| Setting | `SsgamFilterConfig` field | Default |
|---|---|---|
| Flow error memory, std | `tau_q_days`, `sigma_q_cfs` | 80 d, 500 cfs |
| G error, random walk on $\log G$ per day | `g_error_per_day` | 0 (off) |
| EC departure memory, std | `tau_dep_days`, `sigma_dep` | 5 d, 0 (off) |
| Observation error, absolute and relative | `error_abs`, `error_rel` | 150 µS/cm, 0.2 (gap filling); 500 µS/cm, 0.5 (`ndo_correction_example.py`) |

With both optional states off, the flow error carries all of the model error. The
flow error memory and spread are insensitive in the backtests (20–80 days,
500–800 cfs within about 2%), and the G error changes gap filling by less than 1% on
average. Evaluate changes with the backtest below, by held-out 15-minute RMSE;
the revised_pinned work found that likelihood favors degenerate settings.

**Observation error for NDOI error.** The 150 µS/cm, 0.2 setting was tuned for gap
filling. For NDOI error it made `dq` rough and over-confident at flows above 20 kcfs,
where EC barely responds to outflow: the 15-day high-pass std of `dq` was 815 cfs, the
reported `dq_sd` was about 150 cfs, and 62% of days had |`dq`| above 3,000 cfs, with the
UKF and the long spline differing by 4,400 cfs rms. A plausible cause is that 15-minute
observations are treated as independent while AFTERSYM's misfit is correlated over days.
With 500 µS/cm and 0.5 the high-pass std falls to 151 cfs, the gap to the spline to
2,075 cfs, and the share above 3,000 cfs to 46%, at the cost of daily EC RMSE rising from
1,122 to 1,223 µS/cm. `dq_sd` rises only to about 230 cfs, so it remains too small above
20 kcfs; read `dq` there as sign-only and prefer the long spline for magnitude.

### Partition between flow error and G error

The smoothed transport correction splits exactly into two parts:

$$
\log\frac{G_{\text{smooth}}}{G_{\text{det}}} =
\underbrace{\log\frac{G_{\text{flow}}}{G_{\text{det}}}}_{\text{flow error}} +
\underbrace{\log\frac{G_{\text{smooth}}}{G_{\text{flow}}}}_{\text{G error}}
$$

where $G_{\text{flow}}$ is the g-model re-integrated with $q$ + `dq` (column
`g_flow`). `transport_partition(res)` reports the standard deviation of each part,
in total and at periods under 30 days, and both scripts print it. With the G error
off (default) the second part is zero. The diagnostic is what led to turning it off.
With `--g-error-per-day 0.01`:

| Run | Flow error: std / under 30 d | G error: std / under 30 d |
|---|---|---|
| 2016 May–Dec backtest | 0.080 / 0.0010 | 0.069 / 0.0113 |
| 2021 Jun–Dec backtest | 0.035 / 0.0005 | 0.043 / 0.0060 |
| 2022 May–Dec backtest | 0.043 / 0.0009 | 0.039 / 0.0072 |
| 2021 NDOI smoke run (hourly) | 0.061 / 0.0011 | 0.032 / 0.0047 |

The G error took nearly all short-period transport correction, but also a slow part
as large as the flow error's (larger in 2021): a small, nominally fast term taking
content that belongs to the slow one. That slow part would be missing from `dq`.
Without the G error, the flow error still stays slow (its prior memory is 80 days)
and gap filling is unchanged.

### Programmatic use

```python
from mrzecest.ssgam_filter import (
    SsgamFilterConfig, compute_ssgam_drivers, run_ssgam_filter, transport_partition,
)

drivers, model = compute_ssgam_drivers(ndo, elev, "model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml")
res = run_ssgam_filter(drivers, model, ec_obs, SsgamFilterConfig())
print(transport_partition(res))
```

- `ndo` and `elev` follow the same contract as `ec_est_yaml` (regular 15-minute or
  hourly; `elev` padded by 9 days). `ec_obs` is the observed EC; NaN or missing
  samples are simply not assimilated.
- `drivers` holds the area-adjusted NDO, displacement, tidal energy and the
  deterministic $G$ and EC. Compute it once and reuse it when trying several
  settings or gap masks.
- `res` columns: `ec_obs`, `ec_det` (AFTERSYM), `ec_filt` (real-time),
  `ec_smooth` with 95% band `ec_lo`/`ec_hi`, `g_det`, `g_smooth`, `g_flow`, `dq` and
  `dq_sd` (flow error and its posterior std, cfs) and `dep_smooth`. EC estimates
  are $S_b + \exp(\text{mean of } f(r) + d)$; the band reflects state uncertainty
  only.
- Speed: about 2 s per two months at 15 minutes, so 21 years take a few minutes;
  `--freq 1h` in the examples is about 4x faster.

### Workflow 1: filling gaps in Martinez EC

Run from `example/` with `PYTHONPATH` including `../src`. First check the settings on
synthetic gaps in a window with good data, then fill the real gaps:

```powershell
cd example
python .\fill_mrz_ec.py --start 2021-06-01 --end 2021-12-31 --backtest
python .\fill_mrz_ec.py --start 2021-06-01 --end 2021-12-31
```

**Backtest** (`--backtest`) evaluates the filled 15-minute record, the product used
as a model boundary condition. It punches synthetic gaps into the observations
(`--gaps`, default `21D:1,7D:3,2D:5,6h:8`, sized for a window of about half a year;
placed longest first, at least `--min-spacing` apart, default 3 days), runs the
smoother without them, and scores three estimates on the withheld 15-minute samples,
by gap length: the smoother, AFTERSYM alone and linear interpolation. It reports:

- `rmse_*`, `bias_*`: total 15-minute error, the headline measure;
- `sub_*`, `tid_*`: a diagnostic split of that error for gaps of 2 days or longer.
  `sub` is the RMSE of the 40-hour cosine–Lanczos low-pass of the estimate minus
  that of the observations; `tid` is the RMSE of the remainder. Shorter gaps are
  within the filter's reach of observed data and are not split.

Results are printed and written to `ec_fill/backtest_<start>_<end>[_<tag>].csv`, with a
warning if some requested gaps did not fit in the window. Vary `--start`/`--end` and
`--seed` (with `--tag` to keep the CSVs apart) across windows and gap draws.

**Fill** writes `ec_fill/mrz_ec_filled_<start>_<end>.csv` (15-minute):

| Column | Meaning |
|---|---|
| `ec` | the filled record: observed EC where present, otherwise `ec_smooth` |
| `source` | `obs` or `filled` |
| `ec_smooth`, `ec_lo`, `ec_hi` | smoothed estimate and 95% band |
| `ec_det` | AFTERSYM alone |
| `ec_realtime` | forward-only estimate (what a real-time run would have produced) |
| `dq` | smoothed flow error (cfs) |

and a plot with the daily record (filled spans shaded) and a 15-minute zoom on the
longest gap. The run starts `--spinup-days` (default 60) before `--start` so the
transport state settles; the spin-up is not reported. Observed EC is used as
stored, without interpolation or clipping. Both modes also print the flow error / G
error partition.

Inside a gap the smoothed estimate starts from the observed departure from
AFTERSYM at each edge, carried by the flow error through the g-model, and relaxes
toward AFTERSYM over the flow error's memory (months) and the g-model's.

**Backtest results** (15-minute RMSE in gaps, µS/cm; each window has 17 gaps:
21 d × 1, 7 d × 3, 2 d × 5, 6 h × 8). "Default" is flow only, 80 d / 500 cfs, no G
error, from runs that used the earlier log-scale observation comparison; the
neighbouring column adds the G error (0.01) and uses the EC-scale comparison. The two
agree within 1% on average.

| Window (seed) | **Default** | + G error, EC scale | Flow only, 20 d / 800 | Flow only, 50 d / 800 | 80 d / 500 + G error | With EC departure, 3 d | 5 d | 10 d | AFTERSYM | Linear |
|---|---|---|---|---|---|---|---|---|---|---|
| 2016 May–Dec (1) | 1805 | 1817 | 1867 | 1846 | 1834 | 1811 | — | 1864 | 2093 | 4986 |
| 2021 Jun–Dec (0) | 1577 | 1558 | 1554 | 1558 | 1554 | 1799 | — | 1561 | 1679 | 4912 |
| 2022 May–Dec (2) | 1671 | 1661 | — | 1664 | 1663 | 1712 | 1670 | — | 1907 | 4797 |
| mean | **1684** | 1679 | — | 1689 | 1684 | 1774 | — | — | 1893 | 4898 |

By gap length, 2022, with the G error (EC scale; smoother / AFTERSYM):

| Gap | Total | Subtidal | Tidal |
|---|---|---|---|
| 6 h | **1402** / 2030 | — | — |
| 2 d | **1511** / 1659 | 685 / 947 | 1319 / 1322 |
| 7 d | 1730 / **1700** | 898 / 835 | 1449 / 1448 |
| 21 d | **1685** / 2181 | 635 / 1543 | 1538 / 1535 |
| all | **1661** / 1907 | 760 / 1189 | 1461 / 1460 |

- **Total.** Filling improves on AFTERSYM alone by about 7–12% at 15 minutes on
  average, most for short gaps and for long gaps where AFTERSYM is biased (2022
  21 d: bias −1,417 → −54).
- **Flow error is the robust carrier.** Flow-only settings are within about 2% of
  each other and never the weak option. The EC departure state swings with its
  memory and the window (a 3-day memory costs about 240 in 2021); it helped mainly
  6-hour gaps in 2022 (about 1,180 against 1,400).
- **Where the improvement is.** All of it is subtidal. The tidal part of the error
  (about 1,300–1,550 µS/cm) is the same with and without filling: no state carries
  tidal phase or amplitude error across a gap, so inside a gap the tide is
  AFTERSYM's, including its known tidal-range shortfall. That tidal error is the
  floor on 15-minute accuracy of the filled record.
- **Week-long gaps** are about as good as AFTERSYM alone, sometimes slightly worse
  in the subtidal part (2021, 2022), under every setting tried; they fall in the
  7–31-day band where stage-related residuals remain.
- **Linear interpolation** is poor at every length because it cannot reproduce the
  tide.

**Setting the observation error.** In a first check (Jun–Dec 2021, a different gap
draw), $\sigma_{\text{rel}}$ = 0.05 with a 1-day EC departure gave a 15-minute RMSE of
2180 against 1716 for AFTERSYM alone: the departure followed each tidal-phase
residual and carried it into gaps. $\sigma_{\text{rel}}$ = 0.2 gave 1642.

### Workflow 2: NDOI error

The first command is the full AFTERSYM run (2004-07 to 2025-09 at 15 minutes); the
second runs about 4x faster at hourly steps:

```powershell
cd example
python .\ndo_correction_example.py
python .\ndo_correction_example.py --freq 1h --tag 1h
```

Outputs in `ndo_correction/`:

- `ndoi_correction_<run>.csv`, daily: `ndo`, `dq` (error, cfs), `dq_sd`,
  `ndo_corrected` = `ndo + dq` with a 95% band, and
  `info` = 1 − posterior/prior variance of `dq`. `info` is 0 where the value is
  prior only and 1 where EC fully determines it.
- a three-panel plot: NDO and corrected NDO, `dq` with its band and `info`, and
  daily observed, deterministic and corrected EC;
- printed: the flow error / G error partition, a water-year summary of `dq` and
  `info`, the part of `dq` at periods under 30 days, and EC RMSE with and without the
  correction.

In the current directory it also writes `ukf_ndoi_smcd_with_<model tag>[_<tag>]_years.csv`
and `_daily.csv` (or `--compare-out <prefix>`), in the format of the seasonal-inverse
runs, so the UKF can be plotted against them by `compare_summer_ndoi.py`. The per-year
window is `--window` (default May 1–Oct 31, as the spline runs); `ec_before` is
AFTERSYM and `ec_after` the smoothed EC. Observed EC is used as stored, as in gap
filling.

Options: `--tau-days`, `--sigma-cfs` (prior of `dq`), `--g-error-per-day` (G error,
off by default), `--tau-dep-days`, `--sigma-dep` (EC departure, off by default),
`--error-abs`, `--error-rel`, `--start`, `--end`.
`--model model_ndoi_smcd_pinned.yaml` runs the older revised_pinned flow mode for
comparison (its earlier tuning used `--g-error-per-day 0.01`).

**How to read `dq`.**

- **Only where `info` is substantial.** Martinez EC responds to outflow only at low
  to moderate flow. In wet seasons `dq` returns to zero because there is no
  information, not because the outflow is right.
- **Relative to the calibration average.** AFTERSYM was calibrated on 2015–2025, so
  an outflow bias common to those years is already absorbed in its parameters. The
  post-2013 shift toward saltier Martinez EC at the same outflow will appear as
  positive `dq` (more outflow needed) in earlier years; Martinez alone cannot
  separate that from an NDOI accounting change.
- **Shrunk toward zero.** The prior mean is zero, so a persistent offset is only
  partly recovered, least in years with little information.
- **Two-sided.** The smoother uses later EC to estimate `dq(t)`, which suits
  hindcasts. The forward-only estimate is the real-time counterpart.
- **Compare with the seasonal inverse.** The [seasonal NDOI inference](#inverse)
  answers a similar question with an explicit, low-dimensional correction.
  Agreement between the two in July–October is a useful check; this filter's
  shape is set by the OU prior instead of by monthly knots.

### Running the NDOI experiments together

[`example/run_ndoi_experiments.py`](example/run_ndoi_experiments.py) runs the
NDOI-error methods on DSM2+SMCD outflow with AFTERSYM and compares them:

1. `shared`: one seasonal shape (zero at Apr 1 and Dec 1) times a multiplier per
   year, May–Oct fitted (`infer_summer_ndoi.py`), `--years` only;
2. `periodic`: a periodic seasonal shape times a smoothly varying yearly multiplier,
   every covered day fitted (`infer_summer_ndoi.py --periodic`), over `--record-years`
   (default 2005–2024);
   `groups_w` / `groups_wan`: the same with one shape for Sacramento W (or W+AN) years
   and one for all other years, crossed with era (`--split-year`, default 2013; 0 for no
   split). With the split, the wet groups are thin: W has 2006 and 2011 early and 2017,
   2019 and 2023 late; W+AN adds 2005 and 2024. Over 2005–2024 the 2013 split matters: a
   single shape across the record is
   mostly the 2005–2012 correction (about +700 to +1,300 cfs May–Oct, one shape fitting
   all eight years), while 2013–2024 need essentially none on average;
3. `spline`: an independent monthly-knot spline per year (`infer_ndoi_spline.py`),
   `--years` only;
4. `ukf`: the flow error from the UKF/RTS smoother over the full record
   (`ndo_correction_example.py`);
5. `spline_all`: one monthly-knot spline over `--record-years`, every covered day
   fitted, started from the `ukf` correction (`infer_ndoi_spline.py --mode continuous`);
6. `compare`: `compare_summer_ndoi.py` on all finished methods, for `--years` (default
   2012, 2014–2016, 2018, 2020–2022).

```powershell
cd example
python .\run_ndoi_experiments.py
python .\run_ndoi_experiments.py --steps periodic spline_all compare
python .\run_ndoi_experiments.py --freq 1h --out ndoi_exp_1h
```

Outputs are `<out>_<method>_years.csv` and `_daily.csv` (plus each script's own
plots), then `<out>_compare.csv`, `.png` (corrections and corrected NDOI per year) and
`_ec.png` (daily EC). A step whose `_years.csv` exists is skipped unless `--force`, so
the comparison can be redone without repeating the long runs (`--steps compare`).

The full run (2004-07 to 2025-09, 15 minutes, about 3 minutes for the smoother) gives a
`dq` std of 2,035 cfs, of which 132 cfs at periods under 30 days, `info` of 0.72–0.83 in
every water year except 2008 (0.36, an EC gap), and an EC RMSE of 2,373 µS/cm
deterministic against 1,951 with `dq`. Per-year results and the comparison with the
other methods are in [NDOI error over 2005–2024](#ndoi-error-over-20052024-global-methods-against-seasonal-shapes).

May–Oct mean `dq` (cfs) for two dry years from the comparison:

| Year | Shared | Periodic | W vs rest | W+AN vs rest | Per-year spline | UKF | Long spline |
|---|---|---|---|---|---|---|---|
| 2021 | −1 | −30 | −39 | −66 | −379 | −330 | −354 |
| 2022 | −22 | 36 | −95 | −64 | −235 | −211 | −201 |

The three methods without a shared seasonal shape agree within about 50 cfs. The
shape-based methods stay near zero because their correction is mostly the shared curve,
learned from the other years.

### Open

- More backtest windows and seeds; each window has only one 21-day gap.
- The tidal part of the 15-minute error inside gaps is AFTERSYM's (about
  1,300–1,550 µS/cm in the backtests). A tidal error state (excursion gain, phase,
  or a stochastic tidal cycle) would be the way to carry it across gaps, if that
  becomes a goal.
- Real-time operation (forward pass on a moving window, short forecasts) is not yet
  scripted.

---

## Data Assimilation Layer (UKF / URTS Smoother, revised_pinned)

`mrzecest.ec_filter` adds an online **Unscented Kalman Filter (UKF)** forward
pass plus an **unscented Rauch–Tung–Striebel (URTS) smoother** on top of the
deterministic estimator, so that when observed EC *is* available it can be
assimilated — for gap-filling, and for absorbing slow structural error between
the deterministic model and reality ("smart persistence"). The deterministic
kernel and g-model *parameters* stay fixed at their fitted values (read from
`model.yaml`); only a small latent **state** is estimated online.

No `numba` / `filterpy` dependency — plain NumPy, Van der Merwe scaled sigma
points, additive process/observation noise.

### State and observation model

$$
x = [\log g,\; b]
$$

where $g$ is the Denton g-model transport (shared with the deterministic
estimator) and $b$ is a single scalar **bias state**, modeled as a
mean-reverting Ornstein–Uhlenbeck / AR(1) process. What $b$ *means* — and how
it re-enters the model — is controlled by `bias_mode`; that choice is the main
design knob in this layer.

The observation is the same log-EC-ratio the deterministic kernel predicts:

$$
y = \ln\!\left(\frac{EC - S_b}{S_o - S_b}\right) = \beta_0 + \beta_1\,g^{n_{\text{mean}}} + W(g)\,z_{\text{sum}} \;(+\, b_y)
$$

i.e. exactly `ec_boundary.ec_kernel`'s exponent, optionally plus the bias state
(mode-dependent — see below).

### Four noise/bias-characterization mechanisms

The single latent state `b` can be routed into the model four different ways.
All four are OU processes, so the mean-reversion timescale `tau_b_days` (how
"stiff" the imputation bridge is across a gap) is a knob **separate from**
which mechanism is chosen — don't confound the two when comparing modes.

| `bias_mode` | acts on | reshapes `g` trajectory? | moves tidal gate `W(g)`? | units | reads as |
|---|---|---|---|---|---|
| `"obs"` | kernel **output** (`y = h(g) + b_y`) | no | no | log-ratio | EC % offset |
| `"flow"` | NDO **input** `q` driving the g-model (`b_q`, ×`g` via `β/q` lag) | yes, via the integrator | yes | cfs | inferred Dayflow bias |
| `"gstate"` | transport **scale**: `g_eff = g_det · exp(b_g)` | **no** — inherits `g_det`'s shape | yes | log-g | transport-level deviation |
| `"eps"` | transport **derivative**: `dg/dt = g(q−g)/β + ε` (integrated each step) | **yes** — re-integrated, not attenuated by `g` | yes | cfs/day | transport-rate forcing |

Practical guidance that fell out of the fall-2024 experiments:

- **Shape vs. level error.** If the deterministic model has the wrong *level*
  (e.g. a scale/offset error), `obs` or `gstate` is sufficient and simplest.
  If it has the wrong *shape* (wrong trajectory curvature — e.g. missed a flow
  event), only `flow` or `eps` can fix it, because only they pass a correction
  through the g-model integrator.
- **`gstate` looks like it reshapes but doesn't.** It's a multiplicative
  envelope on the deterministic `g_det`; it can move the tidal gate and rescale
  the trajectory, but it **cannot un-do a wrong shape** in `g_det` — it can
  only stretch/shrink it.
- **`flow` vs. `eps`.** Both re-integrate and can reshape. `flow` acts through
  `q`, so its effect on `g` is attenuated at low `g` (multiplied through);
  `eps` is an *additive* forcing on `dg/dt`, so it stays effective even when
  `g` itself is small.
- **`tau_b_days` is the "bridge stiffness" dial**, independent of mechanism:
  a gap much longer than `tau_b_days` sags toward the deterministic estimate
  mid-gap; a gap much shorter holds a stiff bridge across it. Long `tau` is
  good for gap-filling; short `tau` is more responsive when observations are
  present but risks overfitting noise.
- When comparing mechanisms, **match `tau_b_days` across modes** (a
  `TAU_SHARED` knob in the prototype notebook) — otherwise apparent mechanism
  differences may just be differences in native stiffness.

### API surface

```python
from mrzecest.ec_filter import FilterConfig, run_smoother, make_gap_mask, gap_metrics

cfg = FilterConfig(
    bias_mode="eps",        # "obs" | "flow" | "gstate" | "eps"
    q_logg_per_day=0.0,     # g-model process noise (per-day std of log g)
    tau_b_days=15.0,        # OU mean-reversion timescale (bridge stiffness)
    sigma_b=800.0,          # OU stationary std (units follow bias_mode)
    r_std=0.05,             # observation noise std, log-ratio space
)
res = run_smoother(ndo, elev, "model.yaml", ec_obs, cfg=cfg)
# res: DataFrame with ec_smooth, ec_det, ec_lo/ec_hi (95% band), g_smooth, b_smooth, b_sd_smooth, ...
```

`make_gap_mask` punches synthetic held-out spans into an EC series for
back-testing; `gap_metrics` scores the smoother vs. the deterministic estimate
over those spans (`rmse`, `rmse_log`, plus subtidal/tidal-band splits computed
alongside it in the notebook via a 40 h `cosine_lanczos` low-pass).

### Testing

`tests/test_ec_filter.py` (12 tests) covers, across the `obs`/`flow`/`gstate`/
`eps` bias modes:
- **Equivalence with the deterministic operator** when bias variance → 0 (the
  filter must collapse back to `ec_boundary.ec_kernel`'s output) — checked for
  the no-observation case and for each of the `flow`/`gstate`/`eps` modes.
- **Injected-bias recovery** — `flow`/`gstate`/`eps` modes correctly impute an
  injected structural bias (NDO bias, additive EC bias) from held-out data.
- **Gap stability** — gaps do not blow up the state/covariance under a
  (near-)perfect model.
- **Smart persistence** — the smoother must beat the deterministic estimate
  over a held-out gap when a slow structural bias is injected.
- **Held-out log-likelihood diagnostics** — the gap-bridging scoring utility
  prefers the timescale matching the injected bias's true decorrelation time,
  and its per-component diagnostic breakdown is returned correctly.
- **Gap-mask construction** — synthetic held-out gap masks respect a minimum
  spacing constraint.

Run with:

```bash
conda activate schism
$env:PYTHONPATH = "$PWD/src"   # PowerShell; use export on bash
python -m pytest tests/ -o addopts=""
```

### Prototype notebook

[`notebooks/ec_smoother_prototype.ipynb`](notebooks/ec_smoother_prototype.ipynb)
is the primary workbench: it loads Dayflow NDO + Martinez elevation/EC for the
fall-2024 salt season, runs the baseline smoother, then punches synthetic gaps
(6 h / 2 d / 5 d / 21 d) and a deliberate fixed gap (with the `TAU_SHARED` knob)
to compare all four `bias_mode`s side by side on subtidal and tidal-band skill.
See the notebook's own markdown cells for narrative detail on each step.

### Key findings so far (fall 2024, primary out-of-sample season)

- All four modes beat the deterministic estimate on held-out gaps of every
  length tested (6 h–21 d).
- On a deliberate shape-error gap (Nov 10–16, 2024) with `tau` matched at 15 d
  across modes: `flow` had the lowest subtidal RMSE, `eps` was competitive,
  and `gstate` lagged — consistent with the shape-vs-level framework: this gap
  needed *reshaping*, not just rescaling.
- Native `tau` differs a lot by mode (`obs` ≈ 3 d, `flow` ≈ 20 d, `gstate`/`eps`
  ≈ 15 d); comparing modes at their native `tau` conflates mechanism with
  stiffness, which is why `TAU_SHARED` exists.
- **`flow`-mode `(tau_b_days, sigma_b)` identifiability** (two long periods,
  2015–2018 and 2022–2025): the in-sample and even held-out gap-bridging
  **log-likelihood** both spuriously favor a degenerate corner
  (`tau_b_days=10, sigma_b=5000`) — an artifact of the summed Gaussian
  log-likelihood being dominated by the worst few mismatches, not a genuinely
  good gap-filler (it's *worse* than the deterministic baseline on held-out
  RMSE in one period). Held-out **RMSE** is the trustworthy criterion instead;
  its surface is fairly flat, but consistently prefers `sigma_b < 1000`, with
  `tau_b_days≈50 d` a reasonable compromise across the two periods. `cfg_flow`
  in the notebook has been updated to `tau_b_days=50.0, sigma_b=800.0`
  accordingly (see notebook section 7 for the full scan). An informal
  held-out tuning at `tau_b_days=80, sigma_b=500` beat the corner on RMSE in
  both periods (2064 vs 2859 uS/cm in 2015–2018; deterministic 2618).

### Multi-year outflow bias (flow mode as an NDO correction)

The `flow`-mode state can also be read at face value: a slow bias `b` (cfs)
on the outflow driving the g-model. Besides real-time assimilation, the
smoothed `b` over many years is a (non-definitive) estimate of systematic
error in the outflow source.

**Model.** State `x = [log g, b]`, with `b` added to the modified NDO `q`
(which already includes the area-weighted subtidal `d eta/dt` term):

$$
\beta \frac{dg}{dt} = g\,(q + b - g), \qquad
b_{k+1} = \phi\, b_k + w_k,\quad \phi = e^{-\Delta t/\tau},\quad
w_k \sim N\!\left(0,\ \sigma^2(1-\phi^2)\right)
$$

There is no output offset; `b` reaches EC only through the g-model lag
(about $\beta/g$). `sigma_b` is the stationary std of `b` and `tau_b_days` its
memory: without information `b` relaxes to 0 with that e-folding time. The
prior spectrum $S(f) \propto 1/(1 + (2\pi f\tau)^2)$ is flat below a corner
period $2\pi\tau$ and falls as $f^{-2}$ above it. At `tau=80 d` the prior
amplitude at the 14.8 d spring-neap period is about 20x below that at one
year. This is a soft preference, not a hard filter; fortnightly
filling/draining is carried deterministically by the `d eta/dt` term.

**Driver.** [example/ndo_correction_example.py](example/ndo_correction_example.py)
now defaults to AFTERSYM (see
[Data Assimilation with AFTERSYM](#data-assimilation-with-aftersym)). With
`--model model_ndoi_smcd_pinned.yaml` it runs `run_smoother(bias_mode="flow")`
as described here, with the DSM2 + Suisun Marsh channel depletion outflow
(`ndoi_smcd`), 2004-07 to 2025-09. The earlier tuning was
`tau_b_days=80, sigma_b=500, q_logg_per_day=0.01, r_std=0.05` (the script's
`--g-error-per-day` sets `q_logg_per_day`; pass 0.01 to reproduce it); `--freq 1h`
runs about 4x faster. It writes `ndo_correction/ndoi_correction_<run>.csv`
(daily `ndo`, `dq`, `dq_sd`, `ndo_corrected` with 95% band, `info`), a
three-panel plot, a water-year summary, and the share of `dq` variance at
periods under 30 d. `run_smoother` returns `b_sd_smooth` (posterior std of
`b_smooth`) for the band. `info = 1 - posterior/prior variance` is 0 where the
estimate is prior only and 1 where it is fully determined by EC.

**Interpretation caveats.**

- **Identifiability is seasonal.** Martinez EC is sensitive to `g` only at
  low to moderate outflow. At high outflow `b` reverts to the prior; check
  `info` before reading a value.
- **Shrinkage to zero.** The prior mean says the outflow source is right, so a
  persistent offset is only partly recovered, least in information-poor
  years. Estimating a long-run mean would need an added constant (or very
  slow) bias state.
- **Competing channel.** `q_logg_per_day=0.01` lets `log g` wander (about 9%
  over 80 d) and can absorb slow error that would otherwise be attributed to
  outflow. `--g-error-per-day 0` forces all transport discrepancy into `b`.
- **Relative leverage.** A fixed bias in cfs matters much more at 4,000 cfs
  than at 40,000 cfs, so the effective constraint changes with season.
- **Two-sided.** Because `g` lags, the URTS pass uses later EC to inform
  `b(t)`; this suits hindcasts, not a real-time estimate.

Results of the multi-year run are pending.

### Next steps

- **Fall 2025 validation** — rerun the same experiment shifting `START`/`END`
  to a second out-of-sample season (through 2025-09-30 Dayflow availability).
- **Negative control** — a fresh spring stretch where `g` is not
  salinity-observable; confirm no mode fabricates spurious salt.
- **Benicia** — a second EC kernel sharing the same `g`, with a
  fouling/outlier-robust observation mode.
- **Joint states** (`[b_q, b_g]` together) — only worth pursuing if the
  comparison table shows the single-state modes are leaving separable,
  identifiable error on the table (e.g. via the tidal-log-amplitude channel).

---

## Inverse

It has been proposed (Nicky's chapter, Hutton et al) that salinity or X2 can be used
to infer biases in NDO. The idea assumes that salinity is indeed solely determined
by a simple function of flow history. It is still an ill-posed optimal control problem,
which means that multiple trajectories will produce nearly the same results and the 
choice may come down to the regularization assumptions. This is often assumed to be
a "fix" but it is one that has to be interrogated skeptically. 
Otherwise, the estimate is being dictated by assumptions not by data.

**Applications: NDO Bias Estimation under the "Right Model, Wrong Flow Assumption"**

### Seasonal NDOI inference with a fixed model

The question: how much would summer–fall NDOI have to change for the model to match
observed Martinez EC, and is that plausibly consumptive-use uncertainty? Rather than a
Kalman-filter prior deciding the shape of the correction, the correction is written as an
explicit, low-dimensional curve and fitted directly through the unchanged model, so the
regularization is visible.

Code: [`src/mrzecest/seasonal_inverse.py`](src/mrzecest/seasonal_inverse.py), with drivers
[`example/infer_summer_ndoi.py`](example/infer_summer_ndoi.py),
[`example/infer_ndoi_spline.py`](example/infer_ndoi_spline.py) and
[`example/compare_summer_ndoi.py`](example/compare_summer_ndoi.py). Either AFTERSYM or
revised_pinned can be held fixed; any NDOI variant can drive it.

**Set-up**

- **Correction forms.**
  - *Shared seasonal shape:* one seasonal curve common to all years, times a
    multiplier for each year.
  - *Periodic shared shape* (`--periodic`): the seasonal curve is a periodic spline
    over the year (knots on the first of each month, leap years scaled onto 365 days),
    with no forced zeros. The yearly multiplier is interpolated linearly between Jul 1
    anchors so the correction does not jump at New Year; the years must be
    consecutive. Every covered day is fitted by default.
  - *Grouped periodic shapes* (`--periodic --type-groups C+D+BN AN+W --split-year 2013`):
    one periodic shape per group of years, from the Sacramento water-year type
    (`example/data/wy_types.csv`; calendar year $y$ takes WY $y$) and optionally the era:
    $dq(t) = \sum_y w_y(t)\,A_y\,S_{g(y)}(\text{doy})$, with $w_y$ the Jul 1 anchor weights,
    so neighbouring years of different groups blend smoothly. The shape plot shows each
    group's shape with a ±2 sd band; a contrast counts only where the bands separate.
    Groups need several years each: with one year per group the shapes follow that
    year's residuals and swing by thousands of cfs. Use `+` (not `,`) between types in
    PowerShell, which splits commas.
  - *General spline:* an independent cubic spline in time for each year, with knots on
    the first of each month. A continuous mode fits one spline across all months; over
    a long record (e.g. 2005–2024, about 240 coefficients) it is started from the UKF
    correction (`--init-from`), and the Jacobian is banded (`--memory-days`, default
    240): each coefficient is assumed to affect EC only from the start of its support
    to 240 days after its end, which reduces the forward runs per iteration from one per
    coefficient to about one per year of spacing. The years are weakly coupled, so
    changes in one part of the record no longer move estimates near artificial
    start/end boundaries.
- **Windows.** The seasonal forms fit May 1–Oct 31. The correction may act from Apr 1
  to Dec 1 and goes smoothly to zero (value and slope) at both ends. Staggering the
  correction one month beyond the fit window keeps the edges from distorting the fitted
  months, but the margins still constrain the fit; the periodic and continuous forms
  have no margins and fit every covered day. No season is singled out as uninformative:
  wet periods carry little weight because EC barely responds there, not because they
  are excluded.
- **Objective.** Daily-mean EC in µS/cm, equal weights. This deliberately keeps fresh,
  high-flow periods, where EC says little about flow, from dominating.
- **Priors.** Each coefficient has a prior sd of 3,000 cfs around zero, a weak L2 pull
  toward no correction. A smoothness prior
  is optional. Uncertainties are Gauss–Newton estimates inflated for autocorrelated daily
  residuals.

**What we found (AFTERSYM, 2014–2016 and 2020–2022, shared-shape form, Jul–Oct)**

- **DSM2+SMCD needs very little.** Mean corrections are −14 to −82 cfs, under 2% of
  NDOI, and the Jul–Oct daily EC error before correction is only 600–1,350 µS/cm. Part of
  this is by construction: AFTERSYM was calibrated on these years, so any average summer
  bias is already absorbed in its parameters. The result bounds how much these years
  differ from the calibration average.
- **The NDOI variants largely tally.** After correction, the three variants agree on the
  Jul–Oct mean to within about 30–600 cfs, even where the raw variants differ by up to
  about 1,000 cfs (2014: 4,231 / 4,223 / 4,251 cfs). Dayflow needs about +130 to +480 cfs
  in most years, roughly the raw Dayflow–DSM2 gap.
- **Dayflow is not fully fixed by a shared shape.** In 2015 and 2020 its within-season
  pattern differs from the other years, which is why the general per-year spline was
  added. Results from that form are pending.
- **Earlier years point the other way.** For 2007–2009, the correction is +570 to
  +1,190 cfs (16–26% of NDOI). This mostly reflects the post-2013 shift toward saltier EC
  at the same flow; Martinez alone cannot separate a change in the estuary from a change
  in NDOI accounting between the two eras.

**Lessons**

- Read corrections only inside the fit window. Outside it, they are set by the curve's
  continuity and the prior, and the corrected variants drift back toward their raw
  differences.
- Low EC should not steer the fit. At high flow the station is a pass-through of river
  water and EC barely responds to outflow.
- Agreement among NDOI variants after correction is the most useful consistency check.
  Agreement means EC is pinning down one outflow; disagreement means the correction is
  absorbing something else.
- Tidal range is only a weak flow check at high salinity. There, range changes little
  with outflow, so "EC and tidal range improve together" is informative mainly in the
  10,000–20,000 µS/cm range.
- The summer tidal-range deficit, concentrated at neap tides, and the roughly 14-day EC
  events are not flow problems; the corrections do not reduce them. Monthly knots cannot
  represent them by design. Tidal energy and wind, which peaks in exactly this season, are
  the candidates to test next.
- Not yet tried: an amplitude for the shared-shape correction that varies with drought
  severity rather than freely by year.

### NDOI error over 2005–2024: global methods against seasonal shapes

All runs: AFTERSYM held fixed, DSM2+SMCD NDOI, every covered day fitted
(`run_ndoi_experiments.py`). Corrections are the cfs added to NDOI so the model
matches observed Martinez EC; positive means more outflow was needed. "Global"
methods are the UKF/RTS flow error and the single spline over the whole record; neither
uses a seasonal shape or year grouping.

**Seasonal shapes borrow across years; global methods do not.** A shared seasonal
shape makes every year's correction the same curve times a multiplier, so years with
little information (wet springs) still pull on the curve that informative years inherit,
and the reverse. Over the full record, the single periodic shape was mostly the
2005–2012 correction, and late wet years received scaled, sometimes sign-flipped copies
of it. Fitting the eras separately removed the flips: one shape with multipliers near 1
(sd 0.2–0.4) fits all of 2005–2012, while 2013–2024 need essentially no mean correction.
Grouping by Sacramento year type (W, or W+AN, against the rest, crossed with the 2013
split) limits the borrowing but does not remove it. The global methods have nothing to
borrow: a year's correction reaches its neighbours only through the g-model memory and
the prior's time scale, and uninformed periods fall back to zero rather than to a shape
learned elsewhere. Stratification is therefore unnecessary for them.

**The two global methods agree where EC is informative.** Their machinery differs (a
Markov filter with an Ornstein–Uhlenbeck prior in time; a B-spline least-squares fit with
a ridge prior), yet their per-year corrections usually agree within 100–300 cfs. They
diverge only in Jun–Jul of wet years, where the information is weakest, and even there
agree on the sign. They share the model, the observations and the NDOI, so the agreement
shows the answer is not an artefact of how the correction is regularized; it does not
show that AFTERSYM is right.

Mean correction by group (cfs; C/D/BN = critical, dry and below-normal Sacramento years,
W/AN = wet and above-normal):

| Months | Era | Group | W vs rest | W+AN vs rest | UKF | Long spline |
|---|---|---|---|---|---|---|
| Jun–Jul | 2005–2012 | C/D/BN | 598 | 518 | 878 | 589 |
| Jun–Jul | 2005–2012 | W/AN | 1506 | 2123 | 3186 | 2565 |
| Jun–Jul | 2013–2024 | C/D/BN | −198 | −274 | −206 | −282 |
| Jun–Jul | 2013–2024 | W/AN | 1436 | 1191 | 1660 | 1228 |
| Aug–Oct | 2005–2012 | C/D/BN | 1054 | 1104 | 1026 | 1139 |
| Aug–Oct | 2005–2012 | W/AN | 1243 | 1068 | 1159 | 1115 |
| Aug–Oct | 2013–2024 | C/D/BN | 49 | 43 | −28 | 15 |
| Aug–Oct | 2013–2024 | W/AN | −156 | 108 | 48 | −102 |

(The first two columns are the grouped periodic-shape fits with the 2013 split. The UKF
column uses observation error 500 µS/cm and 0.5.)

- **Wet years in Jun–Jul: positive, poorly determined.** W/AN years need roughly
  +1,200 to +3,200 cfs in both eras and in every method, including the global ones, so
  the sign is not a grouping artefact. The magnitude is weak: the global methods differ by
  up to about a thousand cfs in some years (2011: UKF +5,300, spline +4,300; 2023: +2,700
  and +1,900). A positive correction here says AFTERSYM turns salty too early in the
  recession after high spring flows: either NDOI is low then, or the model's antecedent
  memory is too short in recessions. AFTERSYM is already known to be too salty at high
  flow, so a structural cause is at least as likely as an NDOI one.
- **Other year types: the 2013 epoch outweighs water-year type.** Within each era, C, D
  and BN years behave alike. The era difference, about 800–1,100 cfs in Jun–Jul and
  1,000–1,100 cfs in Aug–Oct, is larger than any year-type difference. Its split into positive
  early and near-zero late values is partly by construction, since AFTERSYM was
  calibrated on 2015–2025; the difference is the robust quantity.
- **Aug–Oct: no wet/dry contrast.** In 2005–2012 every group and method needs about
  +1,030 to +1,240 cfs, the same in cfs across very different flows. A constant-cfs
  offset fits an NDOI accounting difference better than an estuary change, which would
  need a constant percentage of outflow; this is a hint, not a test. In 2013–2024 group
  means are near zero. Individual years stand out (2016, 2017 and 2019 at about −500 to
  −700 cfs in the global methods), but 2023 (W) does not, so this is not a wet-year
  property.
- **Practical reading.** Use the global methods for per-year NDOI error, read only where
  EC carries information (the UKF `info` column), and treat wet-year spring and early
  summer as sign-only.

**Current best estimate.** The 15-minute UKF run with AFTERSYM on DSM2+SMCD,
2004-07-01 to 2025-09-20 (`run_ndoi_experiments.py`, `--out ndoi_exp`):

- `example/ndo_correction/ndoi_correction_ndoi_smcd_ndoi_exp.csv`: daily `dq`, `dq_sd`,
  corrected NDOI with its 95% band, and `info`; plotted in the `.png` of the same name.
- Cross-check: the long spline, `example/ndoi_exp_spline_all_daily.csv` and `_years.csv`.
- Per-year comparison of the two global methods, without the shared shape (which otherwise
  sets the y-limits): `example/ndoi_exp_compare_ukf_spline.png`, `_ec.png` and `.csv`:

```powershell
python .\compare_summer_ndoi.py ndoi_exp_ukf ndoi_exp_spline_all --out ndoi_exp_compare_ukf_spline
```

  `ndoi_exp_compare.png` includes the periodic shared shape as well. The spline's August
  2008 swing (about −1,200 cfs) falls in a gap in the EC record and is not informed.

### Robustness assessment of the NDOI error

Question: are the findings above properties of the data, or of one NDO input, one EC
model and one calibration window? Two criteria:

- **(a) Coherence.** Corrections, and especially corrected NDOI, should be similar
  across perturbations, and the same years should stand out.
- **(b) The 2013 break.** The late-minus-early difference should keep its sign and
  roughly its size in every run, even where its level moves.

**Instrument.** The two global methods: the UKF flow error and the long spline over
2005–2024. The UKF runs with AFTERSYM models; revised_pinned and DSG, which the UKF
does not cover here, use the long spline only.

| # | Perturbation | NDO | EC model | Calibration | New fits |
|---|---|---|---|---|---|
| 0 | Base | DSM2+SMCD | AFTERSYM | 2015–2025 | — |
| 1a | NDO swapped, model fixed | DSM2, Dayflow | AFTERSYM fitted to DSM2+SMCD | 2015–2025 | — |
| 1b | NDO with refit | DSM2, Dayflow | AFTERSYM refitted to each | 2015–2025 | 2 |
| 2a | EC model | DSM2+SMCD | revised_pinned | 2015–2025 | — |
| 2b | EC model | DSM2+SMCD | DSG | 2015–2025 | — |
| 2c | EC model | DSM2+SMCD | AFTERSYM without the spring–neap terms | 2015–2025 | — |
| 3 | Calibration flipped | DSM2+SMCD | AFTERSYM refitted to 2004-08-09..2015-05-04 | early window | 1 |

- **1a against 1b** tests whether a refit absorbs the neglected Suisun Marsh channel
  depletions (or other NDO differences) into the model parameters. With the model fixed,
  corrected NDOIs should converge across sources; with refits, part of the difference
  moves into the parameters. Earlier seasonal runs with zero correction hard-wired at the
  margins could not reach the fairly consistent late-season corrected flow, which is why
  this matters.
- **3**: the late window was chosen for its higher maxima. Training on the early period
  should improve that period and instead call for less outflow in the later one; under
  (b) the break should survive the change of level.

**Measures** (one summary script over all runs), per run and year, for Jun–Jul and
Aug–Oct:

- the correction `dq` and the corrected NDOI;
- the 2013 break: late-era mean minus early-era mean, separately for C/D/BN and W/AN;
- coherence: the correlation of each run's per-year corrections with the base run, after
  removing each run's own mean.

Outputs: one table, and plots of the break per run with its spread and of per-year
corrected NDOI overlaid across runs.

**Code.** Everything is in `example/robustness/`; the scripts it calls stay in `example/`.

- `run_perturbations.py` runs the matrix (fit, UKF, spline per run), skipping finished
  outputs; the base run is reused from `ndoi_exp_ukf_*` and `ndoi_exp_spline_all_*`.
  Refits use `fit_ssgam.py --energy both` seeded from AFTERSYM (so $E_{\text{ref}}$ stays
  2.51 ft²), with the new `--fit-start`, `--fit-end` and `--out`.
- `summarize_perturbations.py` computes the measures above.
- Library and script changes: a DSG branch in `seasonal_inverse._ForwardModel`, and
  `--ndo-source` on `ndo_correction_example.py`.

```powershell
cd example
python robustness\run_perturbations.py --list
python robustness\run_perturbations.py --only 2c_k7 2b_dsg
python robustness\run_perturbations.py                      # everything left
python robustness\summarize_perturbations.py
```

**Decisions.**

- The base is AFTERSYM with the spring–neap terms (`_energy`), so 2c was added.
- 2b (DSG) is kept, spline only.
- For 3, the windows are swapped: fit 2004-08-09 to 2015-05-04, withhold 2015-05-05 to
  2025-09-01.

All these models share simplified physics that leaves out other seasonal factors such
as wind; the assessment tests consistency among them, not their common assumptions.

**Results** (`example/robustness/summary_*.csv`, `summary_break.png`,
`summary_ndoi_corrected.png`; 2005–2024, 20 years per season).

2013 break in `dq`, late-era minus early-era mean (cfs), range over all runs and both
methods:

| Season | C/D/BN | W/AN |
|---|---|---|
| Aug–Oct | −860 to −1,190 (base −1,050 / −1,120) | −750 to −1,290 (base −1,110 / −1,220) |
| Jun–Jul | −720 to −1,080 (base −1,080 / −870) | −510 to −2,380, DSG +1,150 (base −1,530 / −1,340) |

Base values are UKF / spline.

- **(b) The break holds.** It is negative, and between about 700 and 1,300 cfs, in
  every run in Aug–Oct and in C/D/BN Jun–Jul. The only sign change is DSG in W/AN
  Jun–Jul, where every method is poorly determined.
- **Flipped calibration moves the level, not the break.** Era means of `dq` (UKF, Aug–Oct):
  base early +1,080 / late 0; early-calibrated +150 / −910. The model calibrated on the
  early era needs no correction there and about −910 cfs in the late era, as expected; the
  difference is unchanged (−1,080 against −1,050). Which era is "right" cannot be told
  from Martinez alone.
- **(a) Coherence of per-year `dq`** (correlation with the base run of the same method,
  Aug–Oct / Jun–Jul): 0.99–1.00 for DSM2 (1a, 1b) and AFTERSYM without spring–neap terms;
  0.84–0.86 / 0.94–0.96 for Dayflow; 0.96 / 0.97 for revised_pinned; 0.91–0.94 /
  0.77–0.85 for the early calibration; 0.98 / −0.35 for DSG. The same years stand out
  except under DSG in Jun–Jul. (Correlations of corrected NDOI are all near 1 because
  they are dominated by the hydrology itself; the rms differences below are the useful
  measure.)
- **NDO swapped with the model fixed (1a): corrected NDOI converges.** RMS difference from
  the base corrected NDOI, Aug–Oct: 16–25 cfs for DSM2, 107–109 cfs for Dayflow. Martinez EC
  pins down one outflow whichever NDOI is supplied.
- **With a refit (1b) part of the difference moves into the parameters.** RMS difference
  rises to about 175–185 cfs (DSM2) and 210–240 cfs (Dayflow) in Aug–Oct, and 180 / 590–600
  cfs in Jun–Jul. For DSM2 without SMCD, about 175 cfs of the missing Suisun Marsh depletion
  is absorbed by the refitted model rather than shown as an NDOI error, and the early-era
  Aug–Oct correction drops from about +1,100 to +840–880 cfs.
- **Other EC models.** revised_pinned agrees in Aug–Oct (196 cfs) but needs more outflow
  in Jun–Jul (1,200 cfs rms; early era +2,330 against +1,330). DSG agrees in Aug–Oct
  (235 cfs) but not in Jun–Jul: it wants about −1,000 cfs in both eras (2,710 cfs rms).
  AFTERSYM without spring–neap terms is nearly identical to the base (63–90 cfs).

**Reading.** The Aug–Oct corrections and the 2013 break are robust to the NDOI
source, the EC model, the spring–neap terms and the calibration window. The absolute
level is not: it is set by the calibration era. Jun–Jul is model-dependent beyond the
C/D/BN break, and wet-year Jun–Jul remains sign-only at best.


## Early-Late
In separate analysis, it has been determined that the later period available at the time
of the project (2018-2025, say) is richer in variation than the early. This has been
a question of some concern. It seems that a model trained 2018-2025 does better on the early 
period than a model trained 2004-2016 does on the later period. In either case some dry summers
seem to be an exception.

The NDO-source comparison (see [Lessons Learned](#ndo-source-comparison-dayflow-vs-dsm2-vs-dsm2smcd))
adds that the preferred NDO source also depends on period: DSM2-family inputs are better in
2015–2025 and Dayflow is better in 2004–2015, concentrated in WY2009–2010.

**Withheld skill with a constant NDOI shift.** The NDOI-error analysis puts a break of about
1,000–1,100 cfs at 2013. Adding a flat +1,000 cfs to NDOI before 2013 and scoring the withheld
window (2004-08-09 to 2015-05-04), RMSE / bias in µS/cm:

| Model | Shift | 15-min, withheld | 15-min, 2004–2012 | 15-min, 2013–2015 | daily, withheld |
|---|---|---|---|---|---|
| AFTERSYM | none | 2610 / +1311 | 2721 / +1553 | 2209 / +520 | 2138 / +1307 |
| | +1,000 to 2012 | **2239 / +476** | 2248 / +462 | 2209 / +519 | **1668 / +469** |
| | +1,000 to 2015-05 | 2280 / +139 | 2248 / +462 | 2382 / −918 | 1722 / +133 |
| revised_pinned | none | 2686 / +1476 | 2804 / +1737 | 2259 / +622 | 2233 / +1471 |
| | +1,000 to 2012 | 2343 / +655 | 2368 / +665 | 2259 / +621 | 1813 / +647 |
| DSG (`model_ndoi_smcd_dsg.yaml`) | none | 2574 / +478 | 2605 / +642 | 2470 / −56 | 1916 / +473 |
| | +1,000 to 2012 | 2408 / −307 | 2388 / −384 | 2471 / −56 | 1720 / −315 |

- Most of the withheld penalty is the 2013 shift: AFTERSYM's calibration-to-withheld gap
  falls from about 515 to about 145 µS/cm at 15 minutes (daily 2,138 to 1,668 against 1,406).
- With the shift, the ranking matches calibration: AFTERSYM, revised_pinned, DSG. DSG's
  unshifted withheld lead comes from its −750 calibration bias offsetting the era shift.
- Shifting 2013–2015 as well makes that period worse (−918), consistent with the break at 2013.
- +1,000 cfs is not quite enough: about +460 to +660 µS/cm bias remains in 2004–2012, in line
  with the larger Jun–Jul and wet-year corrections.


## Multivariate Extension

AFTERSYM is fitted and validated at one station, Martinez. Its spatial claims (one
self-similar profile and one power law $L(G)$) are untested. This section describes a
second station, `carqb@upper` (Carquinez Strait at Carquinez Bridge, USGS 11455820),
about 9.5 km seaward. Its repository record runs from 1998-10 with gaps (84% of days
valid), so it covers the withheld window. Carquinez sits on the
steep part of the profile at flows where Martinez is near the fresh end, so it is less
exposed to the "take low values too seriously" problem under inversion.

**Status:** forward bivariate fit, two-station UKF, gap-fill backtest and $dq$ comparison
built and run; see [Assessment](#assessment-what-carquinez-added). Production work stays
with the Martinez-only model.

Code: `fit_ssgam_multi` in [`src/mrzecest/ssgam_fit.py`](src/mrzecest/ssgam_fit.py);
multi-station model layer and saline ceiling in [`src/mrzecest/ssgam.py`](src/mrzecest/ssgam.py)
(`station_models`, `profile_ec`, `rescale_station`); multi-station UKF in
[`src/mrzecest/ssgam_filter.py`](src/mrzecest/ssgam_filter.py) (dict of observations,
`dep_common_fraction`); drivers [`example/fit_ssgam_multi.py`](example/fit_ssgam_multi.py),
[`example/fill_ec_multi.py`](example/fill_ec_multi.py) and
[`example/neap_band_diagnostic.py`](example/neap_band_diagnostic.py).

```powershell
cd example
python .\fit_ssgam_multi.py                         # x_c fitted, prior 45 +/- 2 km
python .\fit_ssgam_multi.py --fix-x                 # x_c held at 45 km
python .\fill_ec_multi.py --start 2016-01-01 --end 2024-12-31 --targets mrz   # gap-fill backtest
python .\fill_ec_multi.py --start 2005-01-01 --end 2024-12-31 --freq 1h --dq --error-abs 500 --error-rel 0.5 --sigma-dep 0.1 --tau-dep-days 30 --dep-common-fraction 0
```

The output YAML holds the reference (Martinez) model at top level and the other stations
under `stations:`; `ec_est_yaml` and `dsg_evaluate.py` read it as a Martinez model.

### Positions

- Martinez: $x_{mrz} = 54$ km from the Golden Gate (earlier models used 56).
- Carquinez: $x_c$ fitted with a soft prior of 45 km, $\sigma = 2$ km (54 − 9.5 ≈ 44.5).
- Only $x_s/L$ enters the kernel, so $c$ absorbs the overall scale and $x_{mrz}$ can be held
  fixed without loss of generality. Two stations make the ratio $x_c/x_{mrz}$ identifiable;
  this is the new spatial information.
- Moving existing Martinez models from 56 to 54 is exact: scale $c$ and the taps by 54/56 so
  that $r$, and therefore every prediction, is unchanged.

### Model

$$
EC_s(t) = S_b + \exp f(r_s(t)), \qquad
r_s = \frac{x_s - \xi_s(t)}{L(t)}, \qquad s \in \{mrz,\ carqb\}
$$

| Common to both stations | Local to each station |
|---|---|
| Area-adjusted NDO, g-model ($\beta$, $g_0$, `area_coef`), hence $G$ and its flow error | Position $x_s$ ($x_{mrz}$ fixed, $x_c$ prior 45 km) |
| $L = c\,(G_e/G_{ref})^b$ with $b$ fixed; $L$ is X2 by the 2640 anchor | Displacement taps $\xi_s$ (13 taps each) |
| Monotone spline $f$, anchor $f(1)$ = 2640, $S_b$, ceiling $S_o$ | Residual scale (weighting) |
| Energy terms $\kappa$, $\gamma$, $E_{ref}$ | Optional EC departure $d_s$ (UKF only, off by default) |

- **Stage driver.** Both stations use the Martinez stage. The carqb taps absorb the tidal
  phase lead and the change in excursion amplitude. They start from the Martinez taps and
  are fitted freely (no shrinkage); the ratio $\lambda = a_c\cdot a_m / a_m\cdot a_m$ is
  reported as a diagnostic.
- **Knots and saline ceiling.** Carquinez samples $r$ well below Martinez's range
  ($r_c \approx 0.83\,r_m$), where AFTERSYM's linear log-tail exceeds seawater (about
  53,000 µS/cm at $r = 0.60$ and 78,000 at $r = 0.50$). Knots are placed on the pooled
  warm-start $r$ of both stations, and the profile saturates at $S_o$ (default 53,000):
  $EC = S_b + 1/(e^{-f} + 1/(S_o - S_b))$. This is close to $S_b + e^f$ on the fresh side,
  and the 2640 anchor is still met exactly.
- **Weighting.** Each station's residuals are divided by a scale. Plain EC variance is
  swayed by how often a station is fresh, so the default scale is a high quantile (0.999):
  38,300 µS/cm at Martinez and 42,700 at Carquinez, matching the 38–40 and 40–45 mS/cm
  "very high" ranges. The two records have similar standard deviations (9,600 and 9,300),
  so `--weighting std` gives nearly equal weights.
- **$b$ and $x_c$.** With a shared profile, Carquinez at flow $G$ reads like Martinez at
  $G\,(x_m/x_c)^{1/b}$ (about $0.38\,G$ for $b = -0.19$, $x_c = 45$). The data determine
  $\ln(x_m/x_c)/b$, not $b$ and $x_c$ separately. With $b$ held fixed, the fitted $x_c$
  therefore also checks $b$; the driver prints the combination. Against 15-minute data the
  2 km prior is weak, so compare the fitted $x_c$ with a run holding it at 45 (`--fix-x`).
  The 2 km uncertainty in $x_{mrz}$ (54 vs 56) moves $\ln(x_m/x_c)$ by only about 4%.
- **Estimating $b$.** The joint fit gives $\ln(x_m/x_c)/b = -1.00$ ($x_c$ = 48.4 km at
  $b = -0.11$). Holding the conventional positions (Martinez 54, Carquinez 45 km) makes this an
  estimate of $b$: $\ln(54/45)/1.00 \approx 0.18$, so $b \approx -0.18$ (−0.19 at 44.5 km), close
  to Hutton's Sacramento $\Phi_2 \approx -0.193$. The fitted grid
  ([Estimating $b$ with positions fixed](#estimating-b-with-positions-fixed)) puts the minimum
  at −0.19.
  `fit_ssgam_multi.py --fix-x --x2-exponent B` fits at a given $b$, seeding from AFTERSYM through
  `rescale_exponent` ($c$ rescaled so the centered coordinate becomes $r^{b'/b}$, taps scaled by
  $b'/b$, knots warped, anchor restored); a short grid over $b$ gives the fit profile. With one
  station $b$ is not identifiable (it trades against the tap gain).
- **Sensitivity to the origin.** Distances are measured from the Golden Gate. If the profile is
  self-similar about another origin $x_o$, the data pin
  $\ln\big((x_m - x_o)/(x_c - x_o)\big)/b$ instead, so $b$ and the origin trade off (compare
  Ralston and Geyer, 2019). With Carquinez at 44.5 km, equally good pairs are $b = -0.11$ with
  $x_o \approx -37$ km (offshore), $b = -0.14$ with $x_o \approx -19$ km, and $b = -0.19$ with
  $x_o \approx 0$. Seen from the Golden Gate, the local exponent is $b\,(x - x_o)/x$: for
  $b = -0.11$, $x_o = -37$ km it is −0.185 at 54 km, −0.17 at 70 km and −0.16 at 85 km, against
  a constant value with a Golden Gate origin. One station cannot identify the origin (it
  rescales $c$); two stations at known positions give one constraint on $(b, x_o)$; a third,
  such as Mallard (75 km), can separate them only if the origin form is right. An origin shift
  is one particular warp of distance. A power law that differs between Carquinez Strait and
  Suisun Bay (different geometry) is another, and three stations cannot tell the two apart:
  Martinez–Carquinez measures the strait, Martinez–Mallard measures Suisun Bay, and
  disagreement says only that one $b$ with distance from the Golden Gate does not serve both.
  Equivalently, with $b$ fixed, a freely fitted $x_s$ is the station's effective distance in
  the self-similar coordinate. `--station` is repeatable with a
  distance per station, e.g. `--fix-x --station carqb@upper=45 --station mal=75`.

### Estimation model (UKF)

- **State** $[\log G, b_q, d_1, \dots, d_S]$: $G$ and the flow error $b_q$ are shared because
  they enter upstream of the profile; each station has its own EC departure $d_s$ (OU,
  memory $\tau_d$, std $\sigma_d$; off by default). With one station this is the original
  $[\log G, b_q, d]$.
- **Departure prior** $\sigma_d^2[(I - J) + f J]$, $J$ the average over stations
  (`dep_common_fraction` $f$). $f = 1$: independent departures; $f = 0$: departures explain
  only differences between stations, so a shift seen at all stations must go to $b_q$.
  Independent departures leak common-mode signal out of $b_q$ (see below), so $f = 0$ is
  the setting for attributing a shared shift.
- **Observation** is the vector of available stations,
  $EC_s = S_b + 1/(e^{-(f(r_s) + d_s)} + 1/(S_o - S_b))$ with $r_s$ at the shared $L$
  (or $S_b + e^{f + d_s}$ without a ceiling).
- **Observation error** diagonal, $\sigma_s^2 = \text{abs}_s^2 + (\text{rel}_s (EC_s - S_b))^2$,
  optionally per station (`station_errors`). A station missing at a step is dropped from
  that step's update. Tidal-phase misfit is probably correlated between stations, so the
  diagonal error overstates the joint information.
- **Information channels.** The other station can inform a target only through shared
  states: $b_q$ (slow, 80-day memory) and, if enabled, the G error. With departures off,
  station-specific errors are absorbed by $b_q$.

### First joint fit

`fit_ssgam_multi.py` defaults (x_c free, prior 45 ± 2 km, ceiling 53,000, high-quantile
weights, $\kappa$ and $\gamma$ refitted); `model_ndoi_smcd_ssgam2_carqb.yaml`. RMSE and bias
in µS/cm.

| | Calibration 15-min / daily | Withheld 15-min / daily | Withheld bias |
|---|---|---|---|
| Martinez, AFTERSYM | 2102 / 1407 | 2617 / – | +1312 |
| Martinez, joint | 2192 / 1524 | 2637 / 2142 | +1234 |
| Carquinez, joint | 2503 / 1821 (NSE 0.936) | 3044 / 2600 | +1645 |

- Martinez withheld skill holds; calibration costs 4% (15-min) to 8% (daily).
- The withheld (2004–2015) bias is shared by both stations, which argues against a
  Martinez-only instrument cause for the 2013 shift.
- $x_c$ = 48.4 km, i.e. $\ln(x_m/x_c)/b = -1.00$; with $x_c$ = 45 this is $b \approx -0.18$.
- $\kappa$ fell from 0.139 to −0.018 and $\gamma$ from 0.204 to 0.134; the loss of $\kappa$
  likely explains most of the Martinez calibration cost.
- Carquinez taps are 0.84 of Martinez's in norm with cosine 0.68 (projection ratio 0.57):
  mostly a phase difference.

### Estimating $b$ with positions fixed

`fit_ssgam_multi.py --fix-x --station carqb@upper=45 --x2-exponent B` (Martinez 54 km,
Carquinez 45 km, Golden Gate origin). RMSE and bias in µS/cm, 15-minute.

| $b$ | Martinez cal RMSE / bias | Carquinez cal RMSE / bias | Martinez wh RMSE / bias | Carquinez wh RMSE / bias |
|---|---|---|---|---|
| −0.11 | 2705 / −1267 | 3576 / +1633 | 2448 / −92 | 4399 / +3033 |
| −0.14 | 2369 / −697 | 2760 / +918 | 2401 / +507 | 3613 / +2439 |
| −0.18 | **2188 / −70** | **2502 / +101** | 2609 / +1190 | 3067 / +1693 |
| −0.22 | 2211 / +425 | 2653 / −546 | 2912 / +1734 | 2874 / +1082 |

- **$b \approx -0.19$.** A parabola through the weighted calibration objective has its
  minimum at $b = -0.189$ (Martinez alone −0.196, Carquinez alone −0.185). Calibration bias
  crosses zero at about −0.186 for both stations. This is close to Hutton's $\Phi_2 \approx
  -0.193$. With Carquinez at 44.5 km instead of 45 the estimate steepens by about 6%.
- **$b = -0.11$ is rejected at these positions**: calibration RMSE is 24% (Martinez) and 43%
  (Carquinez) above the minimum, with opposite-signed biases of 1,300–1,600 µS/cm.
- **The reparametrization holds.** At $b = -0.18$, $x_c = 45$ the fit matches the free-$x_c$ fit
  at $b = -0.11$ ($x_c$ = 48.4): 2188 / 2502 against 2192 / 2503, $\ln(x_m/x_c)/b$ = −1.01
  against −1.00.
- **Withheld skill does not discriminate $b$.** The difference between the two stations' biases
  moves from calibration to withheld by about −300 µS/cm at every $b$; $b$ only decides how the
  shared post-2013 shift is split. The apparent withheld optimum (Martinez −0.14, Carquinez
  −0.22) is that split, not information about $b$.
- $\kappa$ stays near −0.02 at every $b$; $\gamma$ is 0.06–0.14.
- The position uncertainty (±2 km on $x_c$, about ±25% in $b$) is larger than the curvature of
  the RMSE curve suggests.

**Mallard.** Adding `mal@upper` at 75 km pulls $b$ steeper. Calibration 15-minute RMSE
(Martinez / Carquinez / Mallard), positions held:

| $b$ | Three stations | Martinez + Mallard |
|---|---|---|
| −0.14 | 3910 / 3612 / 1757 | 3966 / – / – |
| −0.18 | 2815 / 2704 / 1345 | 2775 / – / – |
| −0.22 | 2259 / 2673 / 1159 | 2204 / – / 1157 |

Neither grid is bracketed at −0.22 (Mallard bias −45 and −104 there). The Suisun Bay reach
wants a steeper $b$ than the strait. With the Martinez–Carquinez spacing held at 9–10 km, one
power law for both reaches would need an origin roughly 12–24 km inside the Golden Gate; three
stations cannot distinguish that from an exponent that steepens into Suisun Bay. Mallard's
weight (scale 21,200 against 38,700 at Martinez) and the wider pooled knot range (7 basis
functions over $r \approx$ 0.33–2.3) also affect these fits. Not pursued: the aim is a working
value of $b$, not a regional intrusion law.

**Model-free check.** [`example/profile_collapse_diagnostic.py`](example/profile_collapse_diagnostic.py)
bins daily EC on $v = \ln x - b\ln G_e$ ($G_e$ from AFTERSYM, no profile fit) and reports the
RMS difference between each station's bin means and Martinez's. Best $b$: Carquinez −0.19 in
both the calibration and the 2004–2025 windows (RMS 1,390 and 1,300 µS/cm); Mallard −0.22
(calibration, 890) and −0.25 (2004–2025, 790), about −0.23 to −0.24 interpolated. This agrees
with the fitted grids, so the steeper Suisun Bay exponent is in the data, not an artifact of
the shared spline, its knots or the station weights.

### Stipulating $b = -0.19$

Literature values of the intrusion exponent vary widely; the evidence here narrows it to about
−0.19 (Carquinez Strait, conventional positions) to −0.22 or steeper (Suisun Bay), a band
comparable to the distance and origin ambiguities. $b = -0.19$ is stipulated: it is the
estimate closest to Martinez and matches Hutton et al. (2016). For Martinez alone $b$ is not
identifiable, so the choice changes interpretation ($c$, $L$), not skill. Refit from AFTERSYM
(`fit_ssgam.py --seed model_ndoi_smcd_ssgam_b0.11_k7_energy.yaml --energy both
--x2-exponent -0.19`, seeded through `rescale_exponent`):

| Subset | Window | $b = -0.11$ RMSE / bias | $b = -0.19$ RMSE / bias |
|---|---|---|---|
| 15-min, all | calibration / withheld | 2102 / 9; 2617 / 1312 | 2095 / 10; 2610 / 1311 |
| daily, all | calibration / withheld | 1407 / 8; 2139 / 1308 | 1406 / 8; 2138 / 1307 |
| 15-min, EC > 10,000 | calibration / withheld | 2163 / −113; 2571 / 1228 | 2154 / −112; 2564 / 1229 |
| 15-min log10, NDO > 60,000 | calibration / withheld | 0.336 / 0.101; 0.334 / 0.153 | 0.336 / 0.100; 0.334 / 0.153 |

- The joint stage moved little (5 evaluations); $\log_{10}\beta$ = 10.13, $\kappa$ = 0.137 and
  $\gamma$ = 0.208 are unchanged, as the reparametrization predicts. $c$ = 75.9 km; the 2640 µS/cm
  anchor still reaches Martinez near 60 kcfs.
- $L$ now spans 54 km at 60 kcfs, 76 km at 10 kcfs and 95 km at 3 kcfs (54, 66 and 75 km at
  $b = -0.11$).
- Multi-station work should use $b = -0.19$ with positions held at 54 and 45 km.

### Station and profile exponents, and the anchor

With $y = \ln(-\ln p)$, $p = (S - s_b)/(s_o - s_b)$, the station exponent
$n = \partial y/\partial \ln G$ and the profile exponent $m = \partial y/\partial \ln X$ satisfy
$n/m = -b$ locally for any self-similar profile with $L \propto G^b$. Writing $q = S - s_b$,
$Q = s_o - s_b$:

$$
n = \frac{\varepsilon_G}{\ln(Q/q)},\qquad m = \frac{\varepsilon_X}{\ln(Q/q)},\qquad
\varepsilon_G = -\frac{\partial \ln q}{\partial \ln G},\quad \varepsilon_X = -\frac{\partial \ln q}{\partial \ln X}
$$

- The ratio, $-b$, does not depend on $s_o$ (or on any monotone transform of S); n and m
  separately do. Moving $s_o$ from 53,000 to 60,000 scales both by 0.96 at 2,640 µS/cm, 0.89
  at 20,000 and 0.82 at 30,000. $\varepsilon_G$ and $\varepsilon_X$ are the transform-free quantities.
- AFTERSYM ($b = -0.19$, $s_o$ = 53,000): local m is 3.0–3.7 over the range Martinez usually
  samples ($r \approx$ 0.55–0.85), rising to 4.3 at $r = 1$; local n is 0.56–0.82.
  revised_pinned's n ≈ 0.5 ($s_o$ = 60,000) and the DSG fits' n = 0.55–0.98 depend on their
  $s_o$ and weights. Hutton's m = 5.2 follows from forcing n = 1.
- Fitting n from station data by regressing $y$ on $\ln G$ within EC bands was tried and
  removed: banding on the response biases the slopes toward zero. The collapse test above is
  the transform-free check of $b$.
- **Anchor.** In AFTERSYM (and in Hutton's form with a fixed $s_o$) the reference
  concentration is a normalization. Re-anchoring at 5,280 µS/cm would scale $c$ by 0.93
  (Martinez reaching the anchor near 42 kcfs instead of 60) with no change in predictions or
  in $b$, which is the same for every isohaline. 2,640 is kept so that $L$ stays the X2 scale.
  revised_pinned has no anchor; its pinned $s_o$ is not neutral, since it sets n.

### Flow error from each station (2005–2024)

`fill_ec_multi.py --dq` at 1 h with the NDOI-error settings (500 / 0.5, $\tau_q$ 80 d,
$\sigma_q$ 500 cfs, departures off). Mean daily $dq$ (cfs):

| Season | Era | Martinez only | Carquinez only | Both |
|---|---|---|---|---|
| Aug–Oct | 2005–2012 | 992 | 1276 | 1170 |
| | 2013–2024 | −74 | 81 | −20 |
| | change | −1066 | −1195 | −1190 |
| Jun–Jul | change | −1362 | −1469 | −1562 |
| Nov–May | change | −1961 | −1829 | −2432 |

- The 2013 break appears independently at Carquinez (a USGS sensor), with the same size as
  at Martinez. A Martinez instrument or siting change cannot explain it. It is common to
  the salinity field: either an NDOI error or an estuary-wide change the shared model does
  not represent; salinity at two stations cannot separate those.
- Daily $dq$ from the two stations alone correlates at 0.66. Annual means differ by up to
  ±500–1400 cfs, several times the posterior std (about 280–360), so with departures off,
  station-specific error is being absorbed by $dq$ and the posterior std is overconfident.
- "Both" exceeds either single station in Nov–May before 2013. Possible causes (not yet
  checked): each single run relaxes to zero during its own gaps, and the diagonal
  observation error ignores correlated station errors.

With per-station departures on (`--sigma-dep 0.1 --tau-dep-days 30`) the break in $dq$
roughly halves (Aug–Oct change: Martinez only −463, Carquinez only −431, both −627; Jun–Jul
−637 / −457 / −821; Nov–May −826 / −471 / −1045) and the posterior std rises to about
400–460 cfs. In a single-station run the split between $dq$ and the departure is set by
their priors; only the joint run can attribute a shift to the shared state. Where the rest
went (one departure or both) is in the departure table that `--dq` now prints.

Joint run ("both"), change after 2013 by departure setting:

| | Aug–Oct $dq$ (cfs) | Jun–Jul $dq$ | Nov–May $dq$ | Aug–Oct $\Delta d_{mrz}$ / $\Delta d_{carqb}$ (log) | Nov–May $\Delta d_{mrz}$ / $\Delta d_{carqb}$ |
|---|---|---|---|---|---|
| departures off | −1190 | −1562 | −2432 | – | – |
| $\tau_d$ = 5 d | −1045 | −1266 | −1632 | 0.001 / 0.018 | 0.056 / 0.037 |
| $\tau_d$ = 30 d | −627 | −821 | −1045 | 0.040 / 0.054 | 0.100 / 0.081 |

($\sigma_d$ = 0.1.) Both departures shift in the same direction, never more at Martinez
than at Carquinez in summer: what the departures take from $dq$ is common-mode signal
leaking into them, not a Martinez-specific shift. With $\tau_d$ = 5 d the summer
departures are nearly flat and the Aug–Oct break stays within about 12% of the
departures-off value. Winter (low EC, flat profile, little flow information) still leaks.
Dense observations let even a short-memory departure hold a long offset, so a short
$\tau_d$ only makes the leak costlier, not impossible.

`dep_common_fraction` $f$ (`--dep-common-fraction`) closes the leak by giving the
departures the prior covariance $\sigma_d^2[(I - J) + f J]$, $J$ the average over stations:
$f = 1$ is independent departures, $f = 0$ lets them explain only differences between
stations. With $f = 0$ ($\tau_d$ = 30 d, $\sigma_d$ = 0.1) the joint run gives Aug–Oct
−1118, Jun–Jul −1429 and Nov–May −2104 cfs, close to the departures-off values, while the
differential departure ($d_{mrz} - d_{carqb}$) changes by only −0.016 (Aug–Oct), +0.012
(Jun–Jul) and −0.004 (Nov–May) log units across 2013. The relation between the two
stations did not change at the break: the 2013 shift is common to both, and a
Martinez-specific shift of more than about 1–2% in EC is ruled out under this model.
The differential departures also absorb some year-to-year disagreement between the
stations (pre-2013 Nov–May $dq$ 2113 against 2473 with departures off).

**Is the g-model form responsible?** `--dq` now also regresses daily $dq$ on flow-regime
terms and an era step (OLS, Newey–West errors with 60-day lags): the disequilibrium
$(q - g)/g$, its centered 31-day mean, $\ln g$, and a post-2013 indicator. The comparison is
fitted with and without the regime terms on the same days. Run: $f = 0$, $\tau_d$ = 30 d.
Jun–Nov, coefficient ± standard error:

| $dq$ from | era step, alone | era step, with regime | $(q-g)/g$ | 31-day $(q-g)/g$ | $\ln g$ | $R^2$ alone / with |
|---|---|---|---|---|---|---|
| both | −1198 ± 167 | −1106 ± 143 | 8 ± 9 | −653 ± 237 | 674 ± 107 | 0.41 / 0.60 |
| Martinez only | −1152 ± 188 | −1034 ± 140 | 3 ± 7 | −644 ± 205 | 975 ± 139 | 0.32 / 0.63 |
| Carquinez only | −1277 ± 121 | −1260 ± 123 | 5 ± 6 | −159 ± 188 | 102 ± 103 | 0.61 / 0.62 |

- The era step survives the regime terms everywhere; they account for at most about 10%
  of it. Daily disequilibrium has no effect anywhere.
- The regime dependence that does exist ($\ln g$, and sustained rises of $q$ over $g$) appears
  only in $dq$ inferred from Martinez. A g-model error would be shared, since both
  stations use the same $G$, so this is not a g-model form problem. It is also not a
  compromise forced by the shared profile: single-station AFTERSYM $dq$
  (`ndoi_exp_ukf_daily.csv`) shows the same dependence (Jun–Nov $\ln g$ 1049 ± 239, era step
  −1050 ± 173). Changing $b$ would not remove it either: with two stations $b$ and $x_c$
  are confounded almost exactly (only $\ln(x_m/x_c)/b$ matters, up to the tidal and energy
  terms), so a fit with $b$ free and $x_c$ = 45 is nearly a reparametrization of the current
  one. Open candidates: a Martinez-local, flow-dependent sampling effect (e.g. surface
  sensor and stratification), or a flow-proportional NDOI error that Carquinez is less able
  to see.
- No static (rating) misfit lies behind it. Calibration-era Jun–Nov daily EC binned into
  sextiles of $G$ (3,500–61,000 cfs) has AFTERSYM bias between −346 and +492 µS/cm and
  obs/model ratio 0.98–1.01 in every bin. (A log residual relative to $S_b$ suggested a
  level-dependent misfit; that was an artifact of amplifying low and transitional EC.) The
  $\ln g$ slope in $dq$ is more plausibly the conversion to flow units (the same EC error
  is more cfs at higher $G$) and year-level $dq$ in wet summers (2023 and 2024 about +600
  to +800 cfs).
- So the evidence does not support reworking $g(t)$ to explain the break.
- Area-adjusted daily $q$ is $\le 0$ on 802 of 7305 days (spring–neap filling), so the
  disequilibrium uses $(q - g)/g$ rather than $\ln(q/g)$.

**Spring–neap residual.** [`example/neap_band_diagnostic.py`](example/neap_band_diagnostic.py)
reports the 7–31-day band of the residual (Jun–Nov, calibration era) and its correlation
with the energy anomaly by lag. For the joint fit ($\kappa \approx 0$): band std 1049 µS/cm
at Martinez and 721 at Carquinez; Martinez is saltier than the model around springs
(r 0.51 at lag −2 d, −0.35 at +6 d), Carquinez weakly saltier 4–6 days before springs,
i.e. after neaps (r 0.18).

Tried and removed: an energy-modulated g-model time constant $\beta\,(E/E_{ref})^{\eta}$.
Joint fit gave $\eta = 0.38$ (faster at neaps) but calibration RMSE improved by only about
10 µS/cm at either station, Carquinez withheld worsened (3044 → 3064), and the spring–neap
band correlations were unchanged. The stations' spring–neap responses differ in phase and
size, which shared energy terms cannot represent.

**Possible next step: a per-station spring–neap term.** Give each station its own $\kappa_s$,
or equivalently an energy-dependent effective distance $x_{s,\text{eff}} = x_s
(E/E_{ref})^{\epsilon_s}$, one parameter per station in the `stations` block. Physically
this treats the spring–neap response as local (how stratification affects what a
near-surface sensor samples).

**Complication: the spring–neap response changes sign with regime.** At Martinez, at
modest salinity in medium–high flow, salinity responds faster and is higher at *neaps*
(stratified, front near or seaward of the station). As the intrusion develops at lower
flow, it is higher at *springs* (mixing-dominated). Both are significant. A single
energy exponent, shared or per station, can only represent one sign, so the fit
compromises:
- the Jun–Nov band diagnostic and the EC-scale objective are dominated by the developed
  intrusion, so the spring-salty side wins at Martinez;
- Carquinez's weak neap-lagged signal may be the same mechanism seen from a different
  position relative to the front.

Representing both would need an energy response that depends on position on the
profile, e.g. $\kappa(r)$ changing sign through a smooth step in $r$ (or in a
stratification proxy). That adds a regime boundary and width that are likely hard to
identify. Not attempted.

### Assessment: what Carquinez added

- **Forward model.** The joint fit did not fail: one profile and one $L(G)$ serve both
  stations (Carquinez NSE 0.936), which supports self-similarity, and a second distance
  pins $\ln(x_m/x_c)/b$. Neither gain needs Carquinez in the production model; Martinez
  calibration skill is slightly worse jointly (2192 vs 2102 at 15 min).
- **Martinez gap filling (5–21 day gaps).** Backtest 2016–2024, 38 gaps, 15 min,
  `fill_ec_multi.py --targets mrz --gaps "21D:6,14D:8,7D:12,5D:12" --min-spacing 10D`, total
  RMSE (µS/cm):

  | Gap | Joint model, deterministic | UKF, Martinez only | UKF, both missing | UKF, Carquinez present |
  |---|---|---|---|---|
  | 21 d | 2067 | 2154 | 2243 | 2262 |
  | 14 d | 2162 | 1845 | 1853 | 1954 |
  | 7 d | 2068 | 2045 | 2043 | 2033 |
  | 5 d | 2380 | 2028 | 2024 | 1994 |
  | all | 2147 | 2023 | 2056 | 2083 |

  Carquinez does not help, and slightly hurts at 14–21 days. The tidal part of the error
  (about 1,560 in every case) dominates and no subtidal state can reduce it. The only
  shared state is the slow flow error, which a one-station smoother already pins from
  both sides of a gap.
- **Flow error at high flow.** The posterior std of $dq$ is nearly the same with and
  without Carquinez in every flow class (median 349 vs 365 cfs above 80,000 cfs of $G$;
  about 260–300 below 40,000). That narrowness is set by the absolute prior
  ($\sigma_q$ = 500 cfs), which at high flow is a fraction of a percent of $G$, not by
  information. The formulation never let Carquinez's sensitivity at high flow count; a flow
  error proportional to $q$ would be the way to test it.
- **What it did deliver.** The 2013 break is common to both stations (and a
  Martinez-only shift above 1–2% is ruled out), which is evidence about the NDOI record
  rather than the model.
- **Recommendation.** Use the Martinez-only model for forward estimates, gap filling and
  $dq$, and report $dq$ only where it is informed (the `info` column of
  `ndo_correction_example.py`, 1 − posterior/prior variance), which discounts wet
  conditions. A flow error proportional to $q$ is the untested formulation under which
  Carquinez could still add information at high flow.
- **Not done.** The separate-profile-per-station fit from the decision gate.

### Plan

The forward bivariate fit comes first; the UKF is built only if it holds up.

1. **Martinez to 54 km** with the exact rescaling (done; existing AFTERSYM YAMLs moved).
2. **Station-keyed model layer** in `ssgam.py` (done). `ssgam_kernel` stays single-station
   and is called once per station. Single-station YAMLs keep loading.
3. **Joint two-station fit** `fit_ssgam_multi` (done): stacked weighted residuals, a prior
   residual on $x_c$, pooled knots and the saline ceiling. Warm start from AFTERSYM at
   Martinez with the carqb taps equal to the Martinez taps and $x_c = 45$. Two stages as
   before (profile, then joint).
4. **Decision gate**, using the same calibration and withheld windows (outcome: see
   [Assessment](#assessment-what-carquinez-added)):
   - Martinez skill should hold against the single-station fit (15-minute RMSE about
     2102 calibration and 2617 withheld for AFTERSYM); the driver prints both.
   - Fitted $x_c$ near 45 km, read as a joint check of $x_c$ and $b$ (see above).
   - Carqb skill with the shared profile, against a fit with a separate profile per
     station. The gap measures how far self-similarity is from true.
5. **Two-station UKF** (built): `compute_ssgam_drivers` adds `xi_<s>`/`ec_det_<s>` for a
   multi-station model; `run_ssgam_filter` takes a dict of observations, with state
   $[\log G, b_q, d_1, \dots, d_S]$, a masked vector update, optional per-station errors
   (`station_errors`) and the ceiling. [`example/fill_ec_multi.py`](example/fill_ec_multi.py)
   backtests gap filling in three cases (target station only; both stations missing; other
   station present) and, with `--dq`, compares $dq$ from each station alone and both.
   Within a gap the other station can only inform the target through shared states. With
   the defaults the only one is $b_q$ (80-day memory), so expect little gain on short
   gaps; the shared G error (`--g-error-per-day`) is the faster channel. `--dq` also prints
   seasonal before/after-break tables, the departure shifts and the flow-regime regression.

Tests: ceiling limits and anchor; multi-station YAML round trip, `station_models` and
validation errors; synthetic two-station recovery of $x_c$ and both records; two-station
UKF reduces to one station when the other is all missing; the other station bridges a
synthetic gap and recovers an injected $dq$; with $f = 0$ the departures sum to zero and a
common flow error stays in $dq$.


---

## Project Status

| Component | Status |
|---|---|
| Deterministic estimator (`ec_boundary`, `ec_boundary_fit`) | Stable; fitted models in `example/model.yaml`; per-NDO-source revised_pinned models with `so`=60k, `area_coef`=−4e9 in `example/model_<src>_pinned.yaml` |
| AFTERSYM (`ssgam`, `ssgam_fit`) | Recommended deterministic model, `example/model_ndoi_smcd_ssgam_b0.19_k7_energy.yaml` (spring–neap $\kappa$ on the intrusion length, $\gamma$ on the excursion); high-flow (100–170 kcfs) mean still too salty; stage-related 7–31-day residual remains |
| Seasonal NDOI inference (`seasonal_inverse`) | Shared-shape (margin-zeroed, periodic, grouped by year type) and monthly-spline corrections with a fixed model, including one spline over 2005–2024 started from the UKF; 2005–2024 comparison done (global methods agree where informed; 2013 epoch dominates year type; wet Jun–Jul positive but poorly determined); spline results across NDOI variants pending |
| UKF/URTS smoother (`ec_filter`) | Implemented, 4 bias modes (`obs`/`flow`/`gstate`/`eps`), 16/16 tests passing |
| AFTERSYM UKF/RTS smoother (`ssgam_filter`) | Implemented: state $[\log G, b_q, d]$, flow error alone carries the model error (G error and EC departure optional, off by default), observation compared on the EC scale; one configuration for gap filling (`example/fill_mrz_ec.py`, with 15-minute backtest) and NDOI error (`example/ndo_correction_example.py`); flow error / G error partition reported; 7 tests; multi-year run pending |
| Prototype notebook | Working; fall-2024 out-of-sample gap experiments |
| `flow`-mode `(tau_b_days, sigma_b)` identifiability scan | Done; held-out RMSE preferred over log-likelihood argmax (corner artifact); `cfg_flow` updated to `tau_b_days=50, sigma_b=800` |
| Fall 2025 / negative-control validation | Not yet run |
| NDOI-error robustness assessment | Done (`example/robustness/`, see [Robustness assessment of the NDOI error](#robustness-assessment-of-the-ndoi-error)): the 2013 break and the per-year pattern survive every perturbation except DSG in wet Jun–Jul |
| Multivariate extension (Martinez + `carqb@upper`) | Built and assessed: self-similarity supported, 2013 break common to both stations; no gain for Martinez gap filling or high-flow $dq$ with the current formulation; production stays Martinez-only. See [Multivariate Extension](#multivariate-extension) |
| Benicia (second kernel, shared `g`) | Not started |


