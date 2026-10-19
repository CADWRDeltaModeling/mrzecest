# A tidal salinity extension of Monismith (2017)

## Purpose

Consider replacing the antecedent-flow dynamics in AFTERSIM with Monismith's (2017) intrusion-length dynamics, while retaining a compact fitted spatial profile and stage-derived tidal displacement. The aim is to test an alternative slow-response model for Martinez EC, particularly during flow pulses and subsequent recovery. This is a proposed extension; no implementation or comparative fitting has been performed.

## What Monismith supplies

Monismith assumes a self-similar, tidally and cross-sectionally averaged salinity field (Eq. 3):

$$
\overline S(X,t)=S_o f\left(\frac{X}{L(t)}\right)
$$

The paper leaves the normalized profile f unspecified. It also assumes a dispersion structure (Eq. 5), written here as

$$
K(X,t)=K_0 g\left(\frac{X}{L}\right)
\left(\frac{L}{L_0}\right)^{-a}
$$

Here a denotes the paper's exponent n, renamed to distinguish it from AFTER-D's station-flow exponent. It is not the same parameter.

Integration of the salt balance produces a first-order equation for L. For a prismatic estuary, the profile enters through its mouth gradient and an integral of its shape, which can be absorbed into the dynamical coefficients. Consequently, the model evolves an intrusion length without specifying a complete concentration curve. It provides a natural place for a fitted profile, but does not supply that profile itself.

## Alternative slow dynamics

An equivalent dimensional parameterization of the prismatic model is

$$
\frac{dL}{dt}=U_L\left[
\left(\frac{L}{L_0}\right)^{-(a+1)}
-\frac{Q_c(t)}{Q_0}
\right],\qquad U_L>0
$$

U_L has length-per-time units; L_0 and Q_0 define a reference equilibrium. Q_c is the driving outflow, potentially including the same subtidal storage adjustment used in AFTERSIM. This equation summarizes Eqs. (13) and (35) in a convenient notation.

The steady relation is

$$
L_{\rm eq}=L_0\left(\frac{Q_c}{Q_0}\right)^p,
\qquad p=-\frac{1}{a+1}
$$

The working intrusion exponent p=−0.19 corresponds to a≈4.26. Monismith's illustrated Bay application uses a=5, giving p=−1/6. The equilibrium slope and the response coefficient should be distinguished: matching a power law does not establish matching transient behavior.

L itself carries the memory. This would replace the current sequence of routing Q_c into antecedent flow G and then calculating L(G). Adding Monismith dynamics after the existing G routing would introduce a second memory mechanism rather than simply substitute one for the other.

The proposed benefit is a different state-dependent response to flow increases and decreases. Its value must be assessed against the existing nonlinear G-model, which also has asymmetric adjustment; asymmetry alone does not establish an improvement.

## Retaining the tidal construction

Infer an effective displacement from tidal stage:

$$
\xi(t)=\sum_k b_k z_T(t-\ell_k)
$$

Then predict instantaneous station EC using

$$
\widehat S(X_0,t)=F_c\left(\frac{X_0-\xi(t)}{L(t)}\right)
$$

Positive ξ gives saltier sampling. F_c can be a small monotone spline, as in AFTERSIM, or a prescribed profile. No observed or modeled velocity input is required. The tap output is an empirical displacement analogue, not a measured trajectory.

Monismith also permits spring–neap modulation through time-varying K_0. An energy dependence could therefore act in the intrusion dynamics. Its separation from any energy-dependent excursion scaling would need testing rather than assigning the same response to both mechanisms automatically.

## Main consistency question

Monismith's f describes the averaged salinity field. The tidal extension's F_c describes a centered profile sampled by displacement. These generally differ:

$$
\left\langle F_c\left(\frac{X-\xi}{L}\right)\right\rangle
\ne F_c\left(\frac{X}{L}\right)
$$

For zero-mean displacement and a nearly fixed L,

$$
\langle S\rangle\approx F_c(X/L)
+\frac{\langle\xi^2\rangle}{2L^2}F_c''(X/L)
$$

Changing tidal excursion can therefore alter the averaged profile even at fixed L. Cross-sectional averaging introduces an additional distinction from station surface EC.

A practical first model could fit F_c and the intrusion dynamics jointly to instantaneous EC, treating the resulting L as an effective coordinate. A stronger salt-balance interpretation would require consistency between the tidally averaged prediction, cross-sectional salinity, and integrated salt storage used in deriving the length equation. A freely fitted station curve plus calibrated length dynamics does not automatically satisfy that closure.

## Questions for a focused comparison

1. Does direct L dynamics improve flow-pulse retreat and recovery under matched forcing, profile flexibility, and fitting weights?
2. Can equilibrium scaling be fixed near p=−0.19 while estimating response speed separately?
3. How strongly do filter gain, fitted profile shape, initial L, and response speed compensate at one station? Does Carquinez improve their separation?
4. Do energy terms improve the dynamics, the tidal excursion, or both?
5. Is an effective-coordinate prediction sufficient, or is consistency with the averaged salt balance a central requirement?

Evaluation should include withheld flow events, daily EC, tidal range and asymmetry, and equivalent-flow inversion. Improvements in fitted concentration alone would not validate the inferred geographical intrusion length or transport mechanism.

## Source

Monismith, S. (2017). *An integral model of unsteady salinity intrusion in estuaries*. Journal of Hydraulic Research. DOI: 10.1080/00221686.2016.1274682. Relevant material: Section 2, Eqs. (3)–(14); dimensional dynamics and Bay application, Eqs. (35)–(36); spring–neap modulation in Section 3.4. The coupling to stage-filter tidal sampling and a fitted centered profile is the proposal described here, not a formulation demonstrated in that paper.
