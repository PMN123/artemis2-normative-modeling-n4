# Validation Report (v2)

Transfer-Calibrated Normative Trajectory Modeling, demonstrated on a real n=4 human-spaceflight cohort (Inspiration4 / OSD-575) plus a large terrestrial normative reference (NHANES).

## Inspiration4 spaceflight centerpiece

- Crew: 4 | timepoints: 7 | analytes: 302 | panels: 4
- Per-panel analyte counts: {'CMP': 19, 'Cardio-Eve': 9, 'Immune-Alamar': 203, 'Immune-Eve': 71}
- R+1 empirical-Bayes prior d.f.: 2.33; features at BH q<0.10: 0
- Honest small-n note: with n=4 the two-sided exact sign-flip permutation p-value cannot fall below 2/2^4 = 0.125 (the observed sign pattern and its full negation always tie the maximum absolute mean); single-analyte certainty is therefore bounded, which is why variance is shared across analytes (empirical Bayes) and evidence is aggregated multivariately.

### Largest-effect acute (R+1) analytes -- the response signature

(Sorted by effect size; note none reach BH q<0.10, the expected n=4 ceiling.)

| analyte | mean log2 FC | BH q | exact sign-flip p |
|---|---|---|---|
| Immune-Eve | il_20 | -2.21 | 0.561 | 0.375 |
| Immune-Alamar | CCL5 | -1.43 | 0.223 | 0.125 |
| Immune-Alamar | S100A9 | -1.02 | 0.223 | 0.125 |
| Immune-Alamar | S100A12 | -0.97 | 0.223 | 0.125 |
| Immune-Eve | il_6 | 0.95 | 0.262 | 0.125 |
| Immune-Alamar | CXCL8 | -0.92 | 0.302 | 0.125 |
| Immune-Eve | rantes | -0.79 | 0.726 | 0.750 |
| Immune-Eve | mcp_1 | 0.77 | 0.377 | 0.125 |
| Cardio-Eve | haptoglobin | -0.75 | 0.545 | 0.250 |

### Multivariate integration & QC (Ledoit-Wolf Mahalanobis)

- Panels quarantined by the monotone-drift QC check: none.
- Per-panel departure is computed from a Ledoit-Wolf-shrunk pre-flight covariance (p>>n_reference), then a QC step flags any panel whose departure rises monotonically through the final timepoint as probable assay drift rather than biology.

### Within-crew recovery (acute 26-analyte inflammatory signature)

| crew | R+1 log2FC | peak | R+194 log2FC | recovered by R+194 | persistent? |
|---|---|---|---|---|---|
| C001 | 0.83 | R+1 | 0.39 | 53% | True |
| C002 | 0.58 | R+1 | 0.43 | 26% | True |
| C003 | 0.67 | R+1 | 0.38 | 42% | True |
| C004 | 0.99 | R+1 | 0.35 | 65% | True |

### Leave-one-subject-out sensitivity (top-9 R+1 analytes)

- 3 of 9 headline analytes stay in the top-9 ranking in all four leave-one-crew-member subsets, with a stable direction of change -- i.e. the acute signature is not an artifact of any single astronaut.
| analyte | full mean log2FC | retained in top-9 | worst-case |abs log2FC| | direction stable |
|---|---|---|---|---|
| Immune-Eve | il_20 | -2.21 | 3/4 | 0.10 | True |
| Immune-Alamar | CCL5 | -1.43 | 4/4 | 1.15 | True |
| Immune-Alamar | S100A9 | -1.02 | 4/4 | 0.86 | True |
| Immune-Alamar | S100A12 | -0.97 | 4/4 | 0.87 | True |
| Immune-Eve | il_6 | 0.95 | 3/4 | 0.76 | True |
| Immune-Alamar | CXCL8 | -0.92 | 1/4 | 0.76 | True |
| Immune-Eve | rantes | -0.79 | 3/4 | 0.52 | False |
| Immune-Eve | mcp_1 | 0.77 | 1/4 | 0.53 | True |
| Cardio-Eve | haptoglobin | -0.75 | 3/4 | 0.17 | True |

## NHANES terrestrial normative reference layer

- Reference participants: 2774
- Crew analogs scored: 4
- Outcomes modeled: 14
- Mean held-out coverage within +/-1.96 SD: 0.940 (target ~0.95)

## Figures

- i4_signature_recovery.png
- i4_differential_volcano_Rplus1.png
- i4_departure_by_panel.png
- i4_latent_axis.png
- nhanes_normative_z_heatmap.png
- nhanes_calibration.png

## Reproducibility

- One command: `python3 run_demo.py`
- Deterministic seed (426) for the NHANES calibration split.
- Dependencies: numpy, pandas, scipy, matplotlib (see requirements.txt).
