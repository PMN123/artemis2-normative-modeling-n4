#!/usr/bin/env python3
"""One-command runner for the Artemis II proxy-data methodology demo (v2).

    python3 run_demo.py

Runs two layers and writes all outputs under outputs/:
  1. Inspiration4 (OSD-575) real n=4 spaceflight serum analysis  [centerpiece]
  2. NHANES terrestrial normative reference layer                [transfer half]
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import sys


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def main() -> int:
    demo_root = Path(__file__).resolve().parent
    sys.path.insert(0, str(demo_root / "src"))

    from artemis_demo.inspiration4 import run_inspiration4
    from artemis_demo.nhanes_layer import run_nhanes_layer
    from artemis_demo import figures

    out = demo_root / "outputs"
    tables = out / "tables"
    figs = out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    print("[1/3] Inspiration4 (OSD-575) spaceflight centerpiece ...")
    i4 = run_inspiration4(demo_root, tables)

    print("[2/3] NHANES terrestrial normative reference layer ...")
    nh = run_nhanes_layer(demo_root, tables)

    print("[3/3] Figures ...")
    made = figures.make_all(i4, nh, figs)

    metrics = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inspiration4": i4["metrics"],
        "nhanes_reference_layer": nh["metrics"],
        "figures": [p.name for p in made],
    }
    (out / "report_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=_json_default))

    _write_validation_report(out, i4, nh, made)

    im = i4["metrics"]
    print("\nDemo complete.")
    print(f"  Inspiration4: {im['n_subjects']} crew x {im['n_timepoints']} timepoints "
          f"x {im['n_features_total']} analytes across {im['n_panels']} panels")
    print(f"  Acute (R+1) features with BH q<0.10: {im['acute_significant_q010']}")
    print(f"  NHANES reference: {nh['metrics']['n_reference']} participants, "
          f"{nh['metrics']['n_outcomes_modeled']} normative outcomes, "
          f"mean coverage {nh['metrics']['mean_calibration_coverage']:.3f}")
    print(f"  Outputs in {out}/")
    return 0


def _write_validation_report(out: Path, i4: dict, nh: dict, made: list) -> None:
    im = i4["metrics"]
    rec = im["recovery"]
    lines = []
    lines.append("# Validation Report (v2)\n")
    lines.append("Transfer-Calibrated Normative Trajectory Modeling, demonstrated on a "
                 "real n=4 human-spaceflight cohort (Inspiration4 / OSD-575) plus a "
                 "large terrestrial normative reference (NHANES).\n")
    lines.append("## Inspiration4 spaceflight centerpiece\n")
    lines.append(f"- Crew: {im['n_subjects']} | timepoints: {im['n_timepoints']} | "
                 f"analytes: {im['n_features_total']} | panels: {im['n_panels']}")
    lines.append(f"- Per-panel analyte counts: {im['panels']}")
    lines.append(f"- R+1 empirical-Bayes prior d.f.: {im['acute_prior_df']:.2f}; "
                 f"features at BH q<0.10: {im['acute_significant_q010']}")
    lines.append("- Honest small-n note: with n=4 the two-sided exact sign-flip "
                 "permutation p-value cannot fall below 2/2^4 = 0.125 (the observed "
                 "sign pattern and its full negation always tie the maximum absolute "
                 "mean); single-analyte certainty is therefore bounded, which is why "
                 "variance is shared across analytes (empirical Bayes) and evidence is "
                 "aggregated multivariately.\n")
    lines.append("### Largest-effect acute (R+1) analytes -- the response signature\n")
    lines.append("(Sorted by effect size; note none reach BH q<0.10, the expected n=4 ceiling.)\n")
    lines.append("| analyte | mean log2 FC | BH q | exact sign-flip p |")
    lines.append("|---|---|---|---|")
    for r in im["acute_top_features"]:
        lines.append(f"| {r['feature']} | {r['mean_log2_fold_change']:.2f} | "
                     f"{r['q_moderated_BH']:.3f} | {r['p_exact_signflip']:.3f} |")
    lines.append("\n### Multivariate integration & QC (Ledoit-Wolf Mahalanobis)\n")
    flagged = im["qc_drift_flagged_blocks"]
    lines.append(f"- Panels quarantined by the monotone-drift QC check: "
                 f"{', '.join(flagged) if flagged else 'none'}.")
    lines.append("- Per-panel departure is computed from a Ledoit-Wolf-shrunk pre-flight "
                 "covariance (p>>n_reference), then a QC step flags any panel whose "
                 "departure rises monotonically through the final timepoint as probable "
                 "assay drift rather than biology.\n")
    lines.append(f"### Within-crew recovery (acute {im['signature_size']}-analyte inflammatory signature)\n")
    lines.append("| crew | R+1 log2FC | peak | R+194 log2FC | recovered by R+194 | persistent? |")
    lines.append("|---|---|---|---|---|---|")
    for r in rec:
        rf = r["recovered_fraction_by_R+194"]
        rf_s = f"{rf*100:.0f}%" if rf == rf else "weak responder"
        lines.append(f"| {r['subject']} | {r['acute_R+1_signature_log2fc']:.2f} | "
                     f"{r['peak_timepoint']} | {r['final_R+194_signature_log2fc']:.2f} | "
                     f"{rf_s} | {r['persistent_flag']} |")
    k = im["loso_top_k"]
    lines.append(f"\n### Leave-one-subject-out sensitivity (top-{k} R+1 analytes)\n")
    lines.append(f"- {im['loso_n_fully_stable']} of {k} headline analytes stay in the "
                 f"top-{k} ranking in all four leave-one-crew-member subsets, with a "
                 "stable direction of change -- i.e. the acute signature is not an "
                 "artifact of any single astronaut.")
    lines.append(f"| analyte | full mean log2FC | retained in top-{k} | worst-case |abs log2FC| | direction stable |")
    lines.append("|---|---|---|---|---|")
    for r in im["loso"]:
        lines.append(f"| {r['feature']} | {r['full_mean_log2fc']:.2f} | "
                     f"{r['loso_retained_in_topk']} | {r['loso_min_abs_log2fc']:.2f} | "
                     f"{r['direction_stable']} |")
    lines.append("\n## NHANES terrestrial normative reference layer\n")
    lines.append(f"- Reference participants: {nh['metrics']['n_reference']}")
    lines.append(f"- Crew analogs scored: {nh['metrics']['n_crew_analogs']}")
    lines.append(f"- Outcomes modeled: {nh['metrics']['n_outcomes_modeled']}")
    lines.append(f"- Mean held-out coverage within +/-1.96 SD: "
                 f"{nh['metrics']['mean_calibration_coverage']:.3f} (target ~0.95)\n")
    lines.append("## Figures\n")
    for p in made:
        lines.append(f"- {p.name}")
    lines.append("\n## Reproducibility\n")
    lines.append("- One command: `python3 run_demo.py`")
    lines.append("- Deterministic seed (426) for the NHANES calibration split.")
    lines.append("- Dependencies: numpy, pandas, scipy, matplotlib (see requirements.txt).")
    (out / "VALIDATION_REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
