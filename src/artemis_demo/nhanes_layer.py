"""NHANES terrestrial reference layer.

This is the *transfer / reference-calibration* half of the method. A large
astronaut-like terrestrial cohort (NHANES 2011-2014, already filtered upstream
to active, mostly healthy, non-smoking adults) is used to learn a
covariate-adjusted normative predictive distribution for each outcome. Four
held-out participants serve as crew analogs and are scored as individuals
against that distribution.

The upgrade over a single global residual scale is the
``HeteroscedasticNormativeModel`` in ``stats_core``: the predictive SD is itself
a function of the covariates, so an analog is only flagged when its value is far
from expectation *relative to how variable that outcome genuinely is for people
like them*.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .stats_core import HeteroscedasticNormativeModel

# Outcomes modeled against the normative reference, grouped by domain.
OUTCOMES = {
    "Cardiometabolic": ["systolic_bp", "diastolic_bp", "resting_pulse", "bmi"],
    "Immune/Hematology": ["wbc", "lymphocyte_pct", "neutrophil_pct",
                          "hemoglobin", "platelet"],
    "Sleep": ["sleep_hours"],
    "Activity/Circadian": ["activity_mims_mean", "wake_wear_min_mean",
                           "circadian_amplitude", "night_activity_share"],
    "Data-quality (QC)": ["nonwear_fraction_mean", "valid_day_count"],
}
COVARIATES = ["age", "female", "bmi"]


def run_nhanes_layer(demo_root: Path, tables_dir: Path) -> dict:
    proc = demo_root / "data" / "processed"
    feats = pd.read_csv(proc / "nhanes_reference_features.csv")
    crew_map = pd.read_csv(proc / "crew_analog_map.csv")
    crew_seqn = set(crew_map["seqn"].astype(int))

    feats["seqn"] = feats["seqn"].astype(int)
    crew = feats[feats["seqn"].isin(crew_seqn)].copy()
    reference = feats[~feats["seqn"].isin(crew_seqn)].copy()
    seqn_to_crew = dict(zip(crew_map["seqn"].astype(int), crew_map["crew_id"]))

    rows = []
    domain_of = {o: d for d, outs in OUTCOMES.items() for o in outs}
    all_outcomes = [o for outs in OUTCOMES.values() for o in outs]

    for outcome in all_outcomes:
        if outcome not in feats.columns:
            continue
        covs = [c for c in COVARIATES if c != outcome]  # don't predict bmi from bmi
        ref = reference.dropna(subset=covs + [outcome])
        if len(ref) < 50:
            continue
        model = HeteroscedasticNormativeModel(covariates=covs, outcome=outcome)
        model.fit(ref[covs].to_numpy(), ref[outcome].to_numpy(), alpha=1.0)

        cr = crew.dropna(subset=covs + [outcome])
        if cr.empty:
            continue
        mean, sd = model.predict(cr[covs].to_numpy())
        z = model.zscore(cr[covs].to_numpy(), cr[outcome].to_numpy())
        for i, (_, r) in enumerate(cr.iterrows()):
            rows.append({
                "crew_id": seqn_to_crew.get(int(r["seqn"]), str(int(r["seqn"]))),
                "domain": domain_of[outcome],
                "outcome": outcome,
                "observed": float(r[outcome]),
                "expected": float(mean[i]),
                "predictive_sd": float(sd[i]),
                "normative_z": float(z[i]),
                "abs_z": float(abs(z[i])),
                "flag_2sd": bool(abs(z[i]) > 2.0),
                "n_reference": int(len(ref)),
            })

    dev = pd.DataFrame(rows).sort_values("abs_z", ascending=False).reset_index(drop=True)
    dev.to_csv(tables_dir / "nhanes_normative_deviations.csv", index=False)

    # Held-out calibration: leave-one-out style coverage on the reference cohort.
    calib_rows = []
    for outcome in all_outcomes:
        if outcome not in feats.columns:
            continue
        covs = [c for c in COVARIATES if c != outcome]
        ref = reference.dropna(subset=covs + [outcome])
        if len(ref) < 200:
            continue
        rng = np.random.default_rng(426)
        idx = rng.permutation(len(ref))
        cut = len(ref) // 2
        tr, te = ref.iloc[idx[:cut]], ref.iloc[idx[cut:]]
        m = HeteroscedasticNormativeModel(covariates=covs, outcome=outcome)
        m.fit(tr[covs].to_numpy(), tr[outcome].to_numpy(), alpha=1.0)
        zt = m.zscore(te[covs].to_numpy(), te[outcome].to_numpy())
        cov95 = float(np.mean(np.abs(zt) <= 1.96))
        calib_rows.append({"outcome": outcome, "n_test": int(len(te)),
                           "empirical_coverage_within_1.96sd": round(cov95, 3)})
    calib = pd.DataFrame(calib_rows)
    calib.to_csv(tables_dir / "nhanes_calibration.csv", index=False)

    metrics = {
        "n_reference": int(len(reference)),
        "n_crew_analogs": int(crew["seqn"].nunique()),
        "n_outcomes_modeled": int(dev["outcome"].nunique()) if not dev.empty else 0,
        "mean_calibration_coverage": float(
            calib["empirical_coverage_within_1.96sd"].mean()) if not calib.empty else float("nan"),
        "top_normative_deviations": dev.head(6)[
            ["crew_id", "outcome", "normative_z", "flag_2sd"]
        ].to_dict("records") if not dev.empty else [],
    }
    return {"deviations": dev, "calibration": calib, "metrics": metrics}
