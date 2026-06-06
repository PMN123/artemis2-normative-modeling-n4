"""Inspiration4 (NASA OSDR OSD-575) analysis: the n=4, p>>n, multimodal,
longitudinal SPACEFLIGHT centerpiece.

Four civilian crew (C001-C004) were sampled at seven serum timepoints
(L-92, L-44, L-3 pre-flight; R+1, R+45, R+82, R+194 post-flight) across four
assay panels totalling ~302 analytes:

    CMP            clinical metabolic chemistry          (19 analytes)
    Immune-Eve     multiplex cytokine/chemokine panel    (71 analytes)
    Cardio-Eve     cardiovascular protein panel          ( 9 analytes)
    Immune-Alamar  NULISA immuno-proteomic panel         (203 analytes)

This is the same shape as Artemis II: four people, hundreds of features,
repeated before/after deep-space exposure. The module applies the proven
small-n / high-dimensional methods in stats_core to it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .stats_core import (
    ebayes_moderated_onesample,
    exact_signflip_test,
    benjamini_hochberg,
    mahalanobis_departure,
    GaussianProcess,
)

TIMEPOINT_DAY = {
    "L-92": -92, "L-44": -44, "L-3": -3,
    "R+1": 1, "R+45": 45, "R+82": 82, "R+194": 194,
}
POSTFLIGHT_ORDER = ["R+1", "R+45", "R+82", "R+194"]


# --------------------------------------------------------------------------- #
# Data ingestion
# --------------------------------------------------------------------------- #
def _melt_wide(path: Path, marker: str, panel: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    value_cols = [
        c for c in df.columns
        if marker in c and "_range_" not in c
        and not c.endswith("_percent") and not c.endswith("_percent_normalized_value")
    ]
    m = df.melt(id_vars=["Sample Name"], value_vars=value_cols,
                var_name="col", value_name="value")
    m["analyte"] = m["col"].str.split(marker).str[0]
    m["subject"] = m["Sample Name"].str.extract(r"^(C\d{3})")
    m["timepoint"] = m["Sample Name"].str.extract(r"_(L-\d+|R\+\d+)$")
    m["panel"] = panel
    return m[["subject", "timepoint", "panel", "analyte", "value"]]


def load_inspiration4(data_dir: Path) -> pd.DataFrame:
    """Return the unified tidy table across all four panels."""
    i4 = data_dir / "i4"
    frames = [
        _melt_wide(i4 / "CMP.csv", "_value", "CMP"),
        _melt_wide(i4 / "immune_eve.csv", "_concentration_", "Immune-Eve"),
        _melt_wide(i4 / "cardio_eve.csv", "_concentration_", "Cardio-Eve"),
    ]
    alamar = pd.read_csv(i4 / "immune_alamar_long.csv")
    alamar["panel"] = "Immune-Alamar"
    frames.append(alamar[["subject", "timepoint", "panel", "analyte", "value"]])

    long = pd.concat(frames, ignore_index=True)
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long.dropna(subset=["value", "subject", "timepoint"])
    long = long[long["timepoint"].isin(TIMEPOINT_DAY)].copy()
    # The Alamar panel is reported in NULISA NPQ units, which are ALREADY a
    # log2-scale quantity; the other three panels are raw concentrations. So we
    # log2 only the raw-concentration panels and leave NPQ as-is, putting every
    # panel on a common log2 scale. The handful of exact NPQ zeros are missing-
    # value placeholders (not genuine log2 readings) and are dropped rather than
    # clipped, which would otherwise inject spurious ~-30 outliers.
    is_alamar = long["panel"] == "Immune-Alamar"
    long = long[~(is_alamar & (long["value"] <= 0))].copy()
    is_alamar = long["panel"] == "Immune-Alamar"
    long["mission_day"] = long["timepoint"].map(TIMEPOINT_DAY)
    long["phase"] = np.where(long["mission_day"] < 0, "Pre-flight", "Post-flight")
    long["feature"] = long["panel"] + " | " + long["analyte"]
    long["log_value"] = np.where(
        is_alamar.to_numpy(), long["value"].to_numpy(),
        np.log2(long["value"].clip(lower=1e-9).to_numpy()))
    # within-subject pre-flight baseline (each crew member is their own control)
    pre = (
        long[long["phase"] == "Pre-flight"]
        .groupby(["subject", "feature"])["log_value"].median()
        .rename("preflight_log_median")
    )
    long = long.merge(pre, on=["subject", "feature"], how="left")
    long["log2_fold_change"] = long["log_value"] - long["preflight_log_median"]
    return long


# --------------------------------------------------------------------------- #
# Differential abundance with empirical-Bayes moderation + exact inference
# --------------------------------------------------------------------------- #
def differential_abundance(long: pd.DataFrame, timepoint: str) -> pd.DataFrame:
    """Per-analyte post-vs-pre contrast at one post-flight timepoint, tested with
    empirical-Bayes moderated t (variance shared across analytes) and exact
    sign-flip permutation, with BH-FDR control across the panel of analytes."""
    sub = long[long["timepoint"] == timepoint]
    piv = sub.pivot_table(index="feature", columns="subject",
                          values="log2_fold_change", aggfunc="mean")
    piv = piv.dropna(thresh=3)  # need >=3 of 4 crew
    # fill an occasional missing crew value with the cross-crew mean (z=0 effect)
    filled = piv.apply(lambda r: r.fillna(r.mean()), axis=1).to_numpy()

    eb = ebayes_moderated_onesample(filled)
    signflip_p = exact_signflip_test(filled)

    meta = piv.reset_index()["feature"].str.split(" | ", regex=False, expand=True)
    out = pd.DataFrame({
        "feature": piv.index,
        "panel": meta[0].values,
        "analyte": meta[1].values,
        "timepoint": timepoint,
        "mission_day": TIMEPOINT_DAY[timepoint],
        "n_crew": piv.notna().sum(axis=1).values,
        "mean_log2_fold_change": eb["mean_change"],
        "sd_log2_fold_change": eb["sd_change"],
        "posterior_sd": eb["posterior_sd"],
        "t_ordinary": eb["t_ordinary"],
        "t_moderated": eb["t_moderated"],
        "df_total": eb["df_total"],
        "p_moderated": eb["p_moderated"],
        "q_moderated_BH": eb["q_moderated"],
        "p_exact_signflip": signflip_p,
    })
    out["direction"] = np.where(out["mean_log2_fold_change"] >= 0, "up", "down")
    out["abs_log2_fc"] = out["mean_log2_fold_change"].abs()
    out.attrs["prior_df"] = eb["prior_df"]
    out.attrs["prior_scale"] = eb["prior_scale"]
    return out.sort_values("p_moderated").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Latent axes (interpretable dimensionality reduction for p>>n)
# --------------------------------------------------------------------------- #
def _wide_standardized(long: pd.DataFrame):
    """Sample x feature matrix of log values, standardized by each feature's
    POOLED pre-flight mean/SD so 0 = the crew's collective pre-flight normal."""
    wide = long.pivot_table(index=["subject", "timepoint", "mission_day", "phase"],
                            columns="feature", values="log_value", aggfunc="mean")
    pre_mask = wide.index.get_level_values("phase") == "Pre-flight"
    mu = wide[pre_mask].mean(axis=0)
    sd = wide[pre_mask].std(axis=0).replace(0, np.nan)
    z = (wide - mu) / sd
    z = z.loc[:, sd.notna()].fillna(0.0)
    z = z.clip(-8, 8)  # winsorize extreme single-feature deviations for stability
    return z


def latent_axes(long: pd.DataFrame, n_axes: int = 2):
    """PCA (via SVD on pre-flight-standardized data) within each panel. Returns
    per-sample axis scores and the top analyte loadings for interpretation."""
    z = _wide_standardized(long)
    feat_panel = {f: f.split(" | ")[0] for f in z.columns}
    score_rows, loading_rows = [], []
    for panel in sorted(set(feat_panel.values())):
        cols = [c for c in z.columns if feat_panel[c] == panel]
        if len(cols) < 3:
            continue
        M = z[cols].to_numpy()
        pre = z.index.get_level_values("phase") == "Pre-flight"
        center = M[pre].mean(axis=0)
        Mc = M - center
        U, S, Vt = np.linalg.svd(Mc[pre], full_matrices=False)
        k = min(n_axes, Vt.shape[0])
        for a in range(k):
            axis_scores = Mc @ Vt[a]
            var_expl = float(S[a] ** 2 / (S ** 2).sum())
            for (subj, tp, day, phase), sc in zip(z.index, axis_scores):
                score_rows.append({
                    "panel": panel, "axis": f"PC{a+1}", "variance_explained": var_expl,
                    "subject": subj, "timepoint": tp, "mission_day": day,
                    "phase": phase, "score": float(sc),
                })
            load = pd.Series(Vt[a], index=cols).sort_values(key=np.abs, ascending=False)
            for analyte_feature, w in load.head(6).items():
                loading_rows.append({
                    "panel": panel, "axis": f"PC{a+1}",
                    "analyte": analyte_feature.split(" | ")[1], "loading": float(w),
                })
    return pd.DataFrame(score_rows), pd.DataFrame(loading_rows)


# --------------------------------------------------------------------------- #
# Multivariate system departure (Ledoit-Wolf Mahalanobis)
# --------------------------------------------------------------------------- #
def multivariate_departure(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per sample, the regularized multivariate distance from the crew's pooled
    pre-flight serum state, computed per panel and for the combined ~302-feature
    profile. Ledoit-Wolf shrinkage is what makes the p>>n reference covariance
    invertible. A QC diagnostic flags any panel whose post-flight departure rises
    monotonically through the final timepoint, the signature of assay drift
    rather than an acute-then-recovering biological response."""
    z = _wide_standardized(long)
    pre = z.index.get_level_values("phase") == "Pre-flight"
    feat_panel = {f: f.split(" | ")[0] for f in z.columns}
    blocks = {p: [c for c in z.columns if feat_panel[c] == p]
              for p in sorted(set(feat_panel.values()))}
    blocks["Combined (all panels)"] = list(z.columns)

    rows = []
    shrink_info = {}
    for name, cols in blocks.items():
        M = z[cols].to_numpy()
        dist, shrink = mahalanobis_departure(M[pre], M)
        thresh = np.quantile(dist[pre], 0.95)
        shrink_info[name] = {"p": len(cols), "n_reference": int(pre.sum()),
                             "shrinkage": shrink, "preflight_p95": float(thresh)}
        for (subj, tp, day, phase), dval in zip(z.index, dist):
            rows.append({
                "block": name, "n_features": len(cols),
                "ledoit_wolf_shrinkage": round(shrink, 3),
                "subject": subj, "timepoint": tp, "mission_day": day, "phase": phase,
                "mahalanobis_departure": float(dval),
                "departure_vs_preflight_p95": float(dval / thresh) if thresh else np.nan,
            })
    out = pd.DataFrame(rows)
    out.attrs["shrink_info"] = shrink_info

    # QC: monotone-drift diagnostic on the crew-averaged post-flight trajectory
    qc_rows = []
    for name in blocks:
        post = out[(out["block"] == name) & (out["phase"] == "Post-flight")]
        by_day = post.groupby("mission_day")["mahalanobis_departure"].mean()
        rho = spearmanr(by_day.index, by_day.values).statistic if len(by_day) > 2 else np.nan
        peak_day = int(by_day.idxmax()) if len(by_day) else -1
        qc_rows.append({
            "block": name,
            "n_features": shrink_info[name]["p"],
            "postflight_day_vs_departure_spearman": float(rho),
            "peak_postflight_day": peak_day,
            "monotone_drift_suspected": bool(np.isfinite(rho) and rho >= 0.6 and peak_day >= 150),
            "note": ("Departure rises monotonically through the final sampling day: "
                     "treat as probable assay drift / batch effect, quarantine from "
                     "biological interpretation."
                     if (np.isfinite(rho) and rho >= 0.6 and peak_day >= 150)
                     else "Acute-then-stabilizing profile consistent with a biological response."),
        })
    qc = pd.DataFrame(qc_rows)
    return out, qc


# --------------------------------------------------------------------------- #
# Biologically-anchored response signature + GP recovery trajectories
# --------------------------------------------------------------------------- #
def acute_signature(long: pd.DataFrame, diff_acute: pd.DataFrame,
                    abs_log2fc_threshold: float = 0.5) -> pd.DataFrame:
    """Define the acute post-flight response signature as the analytes whose
    R+1 contrast exceeds the effect-size threshold, recording the direction of
    change. The signature is defined ONLY from the acute (R+1) timepoint; its
    later magnitude is then an independent measurement of recovery dynamics."""
    sig = diff_acute[diff_acute["abs_log2_fc"] >= abs_log2fc_threshold].copy()
    sig = sig[["feature", "panel", "analyte", "direction",
               "mean_log2_fold_change", "q_moderated_BH", "p_exact_signflip"]]
    return sig.sort_values("mean_log2_fold_change", key=np.abs, ascending=False).reset_index(drop=True)


def _signature_score(long: pd.DataFrame, signature: pd.DataFrame) -> pd.DataFrame:
    """Per (subject, timepoint), the direction-aligned mean log2 fold-change of
    the signature analytes -- a single interpretable response-magnitude score."""
    direction = dict(zip(signature["feature"], signature["direction"]))
    sub = long[long["feature"].isin(direction)].copy()
    sub["signed"] = sub.apply(
        lambda r: r["log2_fold_change"] * (1.0 if direction[r["feature"]] == "up" else -1.0),
        axis=1)
    score = (sub.groupby(["subject", "timepoint", "mission_day", "phase"])["signed"]
             .mean().rename("signature_score").reset_index())
    return score.sort_values(["subject", "mission_day"])


def signature_recovery(long: pd.DataFrame, signature: pd.DataFrame):
    """Fit a per-crew Gaussian process to the acute-signature score over mission
    day and quantify peak response, return-to-baseline day, and recovered
    fraction. Pre-flight scores anchor the zero baseline."""
    score = _signature_score(long, signature)
    pre = score[score["phase"] == "Pre-flight"]["signature_score"]
    band = float(np.quantile(np.abs(pre), 0.95)) if len(pre) else 0.2

    # Per-crew recovery metrics come from the OBSERVED scores (the acute <4-day
    # rise is sampled once and is not temporally resolvable, so we do not smooth
    # across it). R+1 is the canonical acute timepoint.
    recov_rows = []
    for subj, g in score.groupby("subject"):
        obs = g.set_index("timepoint")["signature_score"]
        post = g[g["phase"] == "Post-flight"]
        acute = float(obs.get("R+1", np.nan))
        final = float(obs.get("R+194", np.nan))
        peak_tp = post.loc[post["signature_score"].idxmax()]
        recovered = (float(np.clip(1 - final / acute, 0, 1))
                     if np.isfinite(acute) and acute > band else np.nan)
        after = post[post["mission_day"] > 1].sort_values("mission_day")
        back = after[after["signature_score"].abs() <= band]
        return_day = float(back["mission_day"].iloc[0]) if len(back) else np.nan
        recov_rows.append({
            "subject": subj,
            "baseline_band_95": round(band, 3),
            "acute_R+1_signature_log2fc": acute,
            "peak_timepoint": peak_tp["timepoint"],
            "peak_signature_log2fc": float(peak_tp["signature_score"]),
            "final_R+194_signature_log2fc": final,
            "return_to_baseline_day": return_day,
            "recovered_fraction_by_R+194": recovered,
            "persistent_flag": bool(np.isfinite(final) and abs(final) > band),
        })

    # Cohort-level GP recovery curve: pooling the four crew's post-flight points
    # (plus a launch-day baseline of 0) makes the decay well-sampled, so the GP
    # estimates the population recovery envelope with honest uncertainty.
    post_all = score[score["mission_day"] > 0]
    x = np.concatenate([[0.0], post_all["mission_day"].to_numpy(dtype=float)])
    y = np.concatenate([[0.0], post_all["signature_score"].to_numpy(dtype=float)])
    gp = GaussianProcess().fit(x, y)
    grid = np.linspace(0, 194, 160)
    mu, sd = gp.predict(grid)
    traj = pd.DataFrame({"mission_day": grid, "gp_mean": mu, "gp_sd": sd})
    return traj, pd.DataFrame(recov_rows), score, {"baseline_band_95": band}


# --------------------------------------------------------------------------- #
# Sensitivity: leave-one-subject-out robustness of the acute ranking
# --------------------------------------------------------------------------- #
def loso_sensitivity(long: pd.DataFrame, timepoint: str = "R+1",
                     top_k: int = 9) -> pd.DataFrame:
    """Leave-one-subject-out robustness of the acute differential ranking.

    With only four crew, a 'signature' analyte could be driven by a single
    astronaut. We re-rank the per-analyte effect sizes with each crew member
    removed in turn and report, for each headline analyte, how many of the four
    leave-one-out subsets still rank it in the top-k, the worst-case (minimum)
    absolute effect across those subsets, and whether its direction is stable.
    This is the honest n=4 stress test that single-fit rankings hide.
    """
    sub = long[long["timepoint"] == timepoint]
    piv = sub.pivot_table(index="feature", columns="subject",
                          values="log2_fold_change", aggfunc="mean")
    piv = piv.dropna(thresh=3)
    full = piv.apply(lambda r: r.fillna(r.mean()), axis=1)
    subjects = list(piv.columns)
    headline = full.mean(axis=1).abs().sort_values(ascending=False).head(top_k).index
    rows = []
    for feat in headline:
        retained, loso_means = 0, []
        for s in subjects:
            cols = [c for c in subjects if c != s]
            ranking = full[cols].mean(axis=1).abs().sort_values(ascending=False)
            if feat in ranking.head(top_k).index:
                retained += 1
            loso_means.append(float(full.loc[feat, cols].mean()))
        rows.append({
            "feature": feat,
            "panel": feat.split(" | ")[0],
            "analyte": feat.split(" | ")[1],
            "full_mean_log2fc": float(full.loc[feat].mean()),
            "loso_retained_in_topk": f"{retained}/{len(subjects)}",
            "loso_min_abs_log2fc": float(min(abs(m) for m in loso_means)),
            "direction_stable": bool(len({np.sign(m) for m in loso_means}) == 1),
        })
    out = pd.DataFrame(rows)
    out.attrs["top_k"] = top_k
    out.attrs["n_fully_stable"] = int(
        (out["loso_retained_in_topk"] == f"{len(subjects)}/{len(subjects)}").sum())
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_inspiration4(demo_root: Path, tables_dir: Path) -> dict:
    long = load_inspiration4(demo_root / "data")
    long.to_csv(tables_dir / "i4_unified_long.csv", index=False)

    diff_acute = differential_abundance(long, "R+1")
    diff_late = differential_abundance(long, "R+194")
    diff_acute.to_csv(tables_dir / "i4_differential_acute_R+1.csv", index=False)
    diff_late.to_csv(tables_dir / "i4_differential_late_R+194.csv", index=False)

    scores, loadings = latent_axes(long)
    scores.to_csv(tables_dir / "i4_latent_axis_scores.csv", index=False)
    loadings.to_csv(tables_dir / "i4_latent_axis_loadings.csv", index=False)

    departure, departure_qc = multivariate_departure(long)
    departure.to_csv(tables_dir / "i4_multivariate_departure.csv", index=False)
    departure_qc.to_csv(tables_dir / "i4_departure_qc_flags.csv", index=False)

    signature = acute_signature(long, diff_acute)
    signature.to_csv(tables_dir / "i4_acute_signature.csv", index=False)
    loso = loso_sensitivity(long, "R+1")
    loso.to_csv(tables_dir / "i4_loso_sensitivity.csv", index=False)
    traj, recovery, sig_score, recov_ref = signature_recovery(long, signature)
    traj.to_csv(tables_dir / "i4_gp_trajectory.csv", index=False)
    recovery.to_csv(tables_dir / "i4_recovery_summary.csv", index=False)
    sig_score.to_csv(tables_dir / "i4_signature_score.csv", index=False)

    sig_acute = int((diff_acute["q_moderated_BH"] < 0.10).sum())
    drift_blocks = departure_qc[departure_qc["monotone_drift_suspected"]]["block"].tolist()
    metrics = {
        "n_subjects": int(long["subject"].nunique()),
        "n_timepoints": int(long["timepoint"].nunique()),
        "n_features_total": int(long["feature"].nunique()),
        "n_panels": int(long["panel"].nunique()),
        "panels": long.groupby("panel")["analyte"].nunique().to_dict(),
        "acute_prior_df": float(diff_acute.attrs["prior_df"]),
        "acute_prior_scale": float(diff_acute.attrs["prior_scale"]),
        "acute_significant_q010": sig_acute,
        "acute_top_features": diff_acute.sort_values("abs_log2_fc", ascending=False).head(9)[
            ["feature", "mean_log2_fold_change", "q_moderated_BH", "p_exact_signflip"]
        ].to_dict("records"),
        "signature_size": int(len(signature)),
        "signature_features": signature["feature"].tolist(),
        "qc_drift_flagged_blocks": drift_blocks,
        "loso_top_k": int(loso.attrs["top_k"]),
        "loso_n_fully_stable": int(loso.attrs["n_fully_stable"]),
        "loso": loso.to_dict("records"),
        "recovery": recovery.to_dict("records"),
    }
    return {
        "long": long, "diff_acute": diff_acute, "diff_late": diff_late,
        "scores": scores, "loadings": loadings,
        "departure": departure, "departure_qc": departure_qc,
        "signature": signature, "trajectory": traj, "recovery": recovery,
        "signature_score": sig_score, "recov_ref": recov_ref, "loso": loso,
        "metrics": metrics,
    }
