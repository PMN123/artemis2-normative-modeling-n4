"""Reviewer-facing figures. All plots use the non-interactive Agg backend and
are written as PNGs into outputs/figures/."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CREW_COLORS = {"C001": "#1f77b4", "C002": "#d62728",
               "C003": "#2ca02c", "C004": "#9467bd"}
PANEL_COLORS = {"CMP": "#8c564b", "Cardio-Eve": "#e377c2",
                "Immune-Eve": "#1f77b4", "Immune-Alamar": "#7f7f7f",
                "Combined (all panels)": "#000000"}


def fig_signature_recovery(i4: dict, figures_dir: Path) -> Path:
    """Headline: per-crew acute-inflammatory-signature trajectory with GP smoother
    + uncertainty band and the observed timepoints."""
    traj = i4["trajectory"]            # cohort GP recovery envelope
    score = i4["signature_score"]      # per-crew observed points
    band = i4["recov_ref"]["baseline_band_95"]
    recov = i4["recovery"].set_index("subject")

    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.axhspan(-band, band, color="#999999", alpha=0.16, label="pre-flight band (95%)")
    ax.axvline(0, color="gray", ls=":", lw=1)
    # cohort GP recovery envelope
    ax.plot(traj["mission_day"], traj["gp_mean"], color="black", lw=2,
            label="cohort GP recovery")
    ax.fill_between(traj["mission_day"], traj["gp_mean"] - traj["gp_sd"],
                    traj["gp_mean"] + traj["gp_sd"], color="black", alpha=0.10)
    # per-crew observed trajectories (the data)
    for subj, g in score.groupby("subject"):
        g = g.sort_values("mission_day")
        c = CREW_COLORS.get(subj, "#555")
        rf = recov.loc[subj, "recovered_fraction_by_R+194"]
        rf_s = f"{rf*100:.0f}% recovered" if rf == rf else "weak responder"
        ax.plot(g["mission_day"], g["signature_score"], "-o", color=c, ms=5,
                lw=1.0, alpha=0.85, label=f"{subj} ({rf_s})")
    ax.text(4, ax.get_ylim()[1] * 0.93, "landing", color="gray", fontsize=8)
    ax.set_xlabel("Mission day  (L- pre-flight,  R+ post-flight)")
    ax.set_ylabel("Acute inflammatory signature\n(direction-aligned mean log2 fold change)")
    n_sig = len(i4["signature"])
    ax.set_title("Inspiration4: within-crew acute immune response & recovery\n"
                 f"({n_sig}-analyte R+1 signature; points = observed, curve = cohort GP)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    out = figures_dir / "i4_signature_recovery.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_volcano(i4: dict, figures_dir: Path) -> Path:
    d = i4["diff_acute"].copy()
    d["neglog10p"] = -np.log10(d["p_moderated"].clip(lower=1e-12))
    sig = d["q_moderated_BH"] < 0.10
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(d.loc[~sig, "mean_log2_fold_change"], d.loc[~sig, "neglog10p"],
               s=16, color="#cccccc", label="q >= 0.10")
    ax.scatter(d.loc[sig, "mean_log2_fold_change"], d.loc[sig, "neglog10p"],
               s=30, color="#d62728", label="BH q < 0.10")
    for _, r in d.sort_values("abs_log2_fc", ascending=False).head(9).iterrows():
        ax.annotate(r["analyte"], (r["mean_log2_fold_change"], r["neglog10p"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("Mean post-vs-pre log2 fold change (R+1, within-subject)")
    ax.set_ylabel("-log10 p  (empirical-Bayes moderated t)")
    ax.set_title("Inspiration4 R+1 differential abundance across 302 analytes\n"
                 "(EB-moderated t with variance shared across analytes; BH-FDR)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = figures_dir / "i4_differential_volcano_Rplus1.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_departure_panels(i4: dict, figures_dir: Path) -> Path:
    """Per-panel multivariate departure (crew-averaged) over the mission, with the
    QC-flagged drift panel shown distinctly. Demonstrates multimodal integration
    AND the drift quarantine."""
    dep = i4["departure"]
    qc = i4["departure_qc"].set_index("block")
    order = ["L-92", "L-44", "L-3", "R+1", "R+45", "R+82", "R+194"]
    fig, ax = plt.subplots(figsize=(8.2, 5))
    for block in ["CMP", "Cardio-Eve", "Immune-Eve", "Immune-Alamar"]:
        sub = dep[dep["block"] == block]
        if sub.empty:
            continue
        by_tp = (sub.groupby("timepoint")["departure_vs_preflight_p95"].mean()
                 .reindex(order))
        flagged = bool(qc.loc[block, "monotone_drift_suspected"]) if block in qc.index else False
        c = PANEL_COLORS.get(block, "#555")
        ax.plot(range(len(order)), by_tp.values, "--" if flagged else "-o",
                color=c, lw=2, ms=5, alpha=0.6 if flagged else 1.0,
                label=f"{block}" + ("  (QC: drift-flagged)" if flagged else ""))
    ax.axhline(1.0, color="k", ls=":", lw=1, label="pre-flight 95th pct")
    ax.axvspan(-0.3, 2.3, color="#cfe8cf", alpha=0.3)
    ax.text(1, ax.get_ylim()[1]*0.95, "pre-flight", ha="center", fontsize=8, color="#2a7a2a")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlabel("Serum timepoint")
    ax.set_ylabel("Multivariate departure / pre-flight 95th pct\n(Ledoit-Wolf Mahalanobis)")
    any_flagged = bool(qc["monotone_drift_suspected"].any())
    subtitle = ("immune panels rise acutely then stabilize; monotone-drift QC flags none"
                if not any_flagged else "dashed = QC-flagged for monotone drift")
    ax.set_title("Multimodal system departure by panel\n(" + subtitle + ")")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out = figures_dir / "i4_departure_by_panel.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_latent_axis(i4: dict, figures_dir: Path) -> Path:
    """PC1 trajectory of the cytokine (Immune-Eve) panel -- the dominant immune
    axis -- annotated with its top analyte loadings."""
    scores, loadings = i4["scores"], i4["loadings"]
    panel = "Immune-Eve" if (scores["panel"] == "Immune-Eve").any() else scores["panel"].iloc[0]
    s = scores[(scores["panel"] == panel) & (scores["axis"] == "PC1")]
    top_load = (loadings[(loadings["panel"] == panel) & (loadings["axis"] == "PC1")]
                .head(4)["analyte"].tolist())
    fig, ax = plt.subplots(figsize=(8.2, 5))
    for subj, g in s.groupby("subject"):
        g = g.sort_values("mission_day")
        c = CREW_COLORS.get(subj, "#555")
        ax.plot(g["mission_day"], g["score"], "-o", color=c, label=subj, ms=5)
    ax.axvline(0, color="gray", ls=":", lw=1)
    ve = s["variance_explained"].iloc[0] if not s.empty else float("nan")
    ax.set_xlabel("Mission day")
    ax.set_ylabel("PC1 score (pre-flight standardized)")
    ax.set_title(f"Latent immune axis over the mission — {panel} "
                 f"(PC1 = {ve:.0%} of pre-flight variance)\n"
                 f"top loadings: {', '.join(top_load)}")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    out = figures_dir / "i4_latent_axis.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_nhanes_heatmap(nh: dict, figures_dir: Path) -> Path:
    dev = nh["deviations"]
    if dev.empty:
        return None
    piv = dev.pivot_table(index="crew_id", columns="outcome",
                          values="normative_z", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * piv.shape[1]), 3.2))
    vmax = float(np.nanmax(np.abs(piv.to_numpy()))) or 1.0
    im = ax.imshow(piv.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.to_numpy()[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        fontsize=6, color="black" if abs(v) < 0.6 * vmax else "white")
    ax.set_title("NHANES normative deviations for 4 held-out crew analogs\n"
                 "(heteroscedastic normative model; z = obs vs covariate-adjusted expectation)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="normative z")
    fig.tight_layout()
    out = figures_dir / "nhanes_normative_z_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fig_nhanes_calibration(nh: dict, figures_dir: Path) -> Path:
    cal = nh["calibration"]
    if cal.empty:
        return None
    cal = cal.sort_values("empirical_coverage_within_1.96sd")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(cal))
    ax.barh(y, cal["empirical_coverage_within_1.96sd"], color="#4c78a8")
    ax.axvline(0.95, color="k", ls="--", lw=1, label="nominal 95%")
    ax.set_yticks(y)
    ax.set_yticklabels(cal["outcome"], fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Held-out coverage within +/-1.96 predictive SD")
    ax.set_title("Normative-model calibration on held-out NHANES reference")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = figures_dir / "nhanes_calibration.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def make_all(i4: dict, nh: dict, figures_dir: Path) -> list:
    figures_dir.mkdir(parents=True, exist_ok=True)
    outs = [
        fig_signature_recovery(i4, figures_dir),
        fig_volcano(i4, figures_dir),
        fig_departure_panels(i4, figures_dir),
        fig_latent_axis(i4, figures_dir),
        fig_nhanes_heatmap(nh, figures_dir),
        fig_nhanes_calibration(nh, figures_dir),
    ]
    return [o for o in outs if o is not None]
