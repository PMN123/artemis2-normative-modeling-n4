# Artemis II Methodology Demo — v2 (Inspiration4 spaceflight centerpiece)

**Method:** Transfer-Calibrated Normative Trajectory Modeling for small-*n*,
high-dimensional, multimodal human data.

This v2 demonstration applies a stack of **proven** small-sample / high-dimensional
statistical methods to a **real n=4 human-spaceflight dataset** — the Inspiration4
serum biomarker panels (NASA OSDR **OSD-575**) — and calibrates the individual-level
reference model on a large terrestrial cohort (**NHANES 2011–2014**).

It mirrors the exact analytical shape of Artemis II: **four people, ~302 analytes,
repeated before/after deep-space-analog exposure.**

> Difference from v1: v1 used NHANES as the primary demonstration with Inspiration4
> as a small isolated sidecar. v2 promotes the **real spaceflight data to the
> centerpiece** and adds genuinely small-*n*-appropriate inference (empirical-Bayes
> moderated *t*, exact sign-flip permutation, Ledoit–Wolf-regularized multivariate
> departure, and Gaussian-process recovery trajectories).

## One-command run

```bash
pip install -r requirements.txt
python3 run_demo.py
```

Runtime is a few seconds on a laptop. A deterministic seed (426) is used for the
NHANES calibration split. No internet access and no Artemis II mission data are
required — all inputs are public derivatives shipped under `data/`.

## What the method does

The challenge is *n = 4*, *p ≫ n*, multimodal, longitudinal, with missingness.
The method treats the crew not as a failed population sample but as a **deeply
measured longitudinal case series**, and answers four questions with calibrated
uncertainty:

1. **Which analytes depart after flight?** Per-analyte within-subject post-vs-pre
   log2 fold-changes, tested with **empirical-Bayes moderated *t*** (Smyth 2004 /
   limma: variance is shared across analytes so an *n = 4* contrast is stable) and
   an **exact sign-flip permutation test**. Multiple testing is controlled by
   **Benjamini–Hochberg FDR**.
2. **How does the whole system move?** A **Ledoit–Wolf-shrinkage Mahalanobis
   departure** of each sample from the crew's pooled pre-flight state — shrinkage
   is what makes the *p ≫ n* covariance invertible.
3. **When does it peak and recover?** A biologically-anchored acute signature
   (the largest-effect R+1 analytes) is tracked over the mission; per-crew peak,
   return-to-baseline day, and recovered fraction come from the **observed** values
   (the <4-day acute rise is sampled once and is not temporally resolvable), while a
   **cohort Gaussian process** estimates the population recovery envelope with honest
   predictive uncertainty.
4. **Is the individual reference model trustworthy?** A **heteroscedastic
   normative model** is learned on the NHANES reference cohort (predictive SD is a
   function of covariates), and four held-out participants are scored as crew
   analogs. Held-out coverage is reported as a calibration check.

### Honest small-*n* posture

With four subjects the **two-sided exact sign-flip permutation p-value cannot
fall below 2/2⁴ = 0.125** (the observed sign pattern and its full negation always
tie the maximum absolute mean), and after BH-FDR across hundreds of analytes,
**no single analyte survives q < 0.10**. The demo reports this honestly rather
than hiding it: single-analyte certainty is bounded at *n = 4*, which is precisely why
the method (a) borrows variance across analytes, (b) aggregates evidence
multivariately, and (c) frames findings as uncertainty-aware deviations and
recovery trajectories rather than significance claims.

## Expected outputs (regenerated on every run, under `outputs/`)

Figures (`outputs/figures/`):

- `i4_signature_recovery.png` — per-crew acute inflammatory signature + cohort GP recovery envelope.
- `i4_differential_volcano_Rplus1.png` — R+1 EB-moderated differential abundance across 302 analytes.
- `i4_departure_by_panel.png` — multimodal Mahalanobis departure by panel; the monotone-drift QC check flags none on these data (all panels peak acutely and stabilize).
- `i4_latent_axis.png` — latent immune axis (PC1) over the mission.
- `nhanes_normative_z_heatmap.png` — normative deviations for the 4 crew analogs.
- `nhanes_calibration.png` — held-out calibration of the normative model.

Tables (`outputs/tables/`): unified Inspiration4 long table; acute (R+1) and late
(R+194) differential-abundance tables; latent-axis scores and loadings;
per-sample multivariate departure; departure QC flags; GP trajectory; recovery
summary; leave-one-subject-out sensitivity; NHANES normative deviations and
calibration.

Also: `outputs/report_metrics.json` and `outputs/VALIDATION_REPORT.md`.

## Layout

```
artemis_method_demo_v2/
  run_demo.py                      one-command entry point
  requirements.txt
  data_manifest.yml
  src/artemis_demo/
    stats_core.py                  proven methods, implemented from first principles
    inspiration4.py                OSD-575 spaceflight analysis (centerpiece)
    nhanes_layer.py                terrestrial normative reference layer
    figures.py
  data/i4/                         Inspiration4 serum panels (public, OSD-575)
  data/processed/                  compact NHANES reference tables (public)
  outputs/                         generated on run
```

## Data provenance

- **Inspiration4 serum panels** — NASA Open Science Data Repository, study
  **OSD-575 / LSDS-8** (public). Four civilian crew, seven serum timepoints,
  four assay panels (CMP, immune Eve, cardiovascular Eve, NULISA/Alamar).
- **NHANES 2011–2014** — US CDC/NCHS (public), pre-filtered to an astronaut-like
  cohort and reduced to compact processed tables.

See `data_manifest.yml` for files, URLs, variables, and counts.

## References

- Marquand AF, et al. Understanding heterogeneity with normative modeling. *Biol Psychiatry.* 2016/2019.
- Smyth GK. Linear models and empirical Bayes methods. *Stat Appl Genet Mol Biol.* 2004;3:Article3.
- Ledoit O, Wolf M. A well-conditioned estimator for large-dimensional covariance matrices. *J Multivar Anal.* 2004;88(2):365–411.
- Benjamini Y, Hochberg Y. Controlling the false discovery rate. *JRSS-B.* 1995;57(1):289–300.
- Rasmussen CE, Williams CKI. *Gaussian Processes for Machine Learning.* MIT Press; 2006.
- Harvey AC. Estimating regression models with multiplicative heteroscedasticity. *Econometrica.* 1976;44(3):461–465.
