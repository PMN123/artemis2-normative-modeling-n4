"""Proven small-sample / high-dimensional statistical methods, implemented from
first principles in NumPy/SciPy so the reviewer package stays dependency-light
and every step is auditable.

Contents
--------
- benjamini_hochberg            : BH false-discovery-rate control.
- fit_f_dist / ebayes_moderated : Smyth (2004) empirical-Bayes variance
                                  moderation (the "limma" model), implemented
                                  for the one-sample / paired contrast that an
                                  n=4 crew produces.
- exact_signflip_test          : exact sign-flip permutation inference for a
                                  one-sample mean (2**n reassignments), the
                                  honest distribution-free test at n=4.
- ledoit_wolf_shrinkage        : analytic Ledoit-Wolf (2004) shrinkage of a
                                  sample covariance toward a scaled identity,
                                  which is what makes a p>>n covariance usable.
- mahalanobis_departure        : regularized multivariate departure of each
                                  observation from a reference distribution.
- GaussianProcess              : RBF-kernel GP regression with marginal-
                                  likelihood selection of lengthscale and noise,
                                  used for within-subject recovery trajectories.
- HeteroscedasticNormativeModel: covariate-adjusted reference model with a
                                  covariate-DEPENDENT predictive variance, i.e.
                                  a genuine normative predictive distribution.

References
----------
Smyth GK. Linear models and empirical Bayes methods for assessing differential
expression in microarray experiments. Stat Appl Genet Mol Biol. 2004;3:Article3.
Ledoit O, Wolf M. A well-conditioned estimator for large-dimensional covariance
matrices. J Multivar Anal. 2004;88(2):365-411.
Benjamini Y, Hochberg Y. Controlling the false discovery rate. JRSS-B. 1995.
Rasmussen CE, Williams CKI. Gaussian Processes for Machine Learning. MIT; 2006.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools

import numpy as np
from scipy import special, stats


# --------------------------------------------------------------------------- #
# Multiple-testing control
# --------------------------------------------------------------------------- #
def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Return BH-adjusted q-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    ok = np.isfinite(p)
    q = np.full_like(p, np.nan)
    if not ok.any():
        return q
    idx = np.where(ok)[0]
    pv = p[idx]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adj = ranked * m / (np.arange(1, m + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(adj, 0, 1)
    q[idx] = out
    return q


# --------------------------------------------------------------------------- #
# Empirical-Bayes variance moderation (Smyth 2004, "limma")
# --------------------------------------------------------------------------- #
def _trigamma_inverse(x: np.ndarray) -> np.ndarray:
    """Solve trigamma(y) = x for y by Newton iteration (limma's algorithm)."""
    x = np.asarray(x, dtype=float)
    y = 0.5 + 1.0 / x
    small = x > 1e7
    big = x < 1e-6
    y = np.where(small, 1.0 / np.sqrt(x), y)
    y = np.where(big, 1.0 / x, y)
    active = ~(small | big)
    for _ in range(60):
        tri = special.polygamma(1, y)
        tetra = special.polygamma(2, y)
        dif = tri * (1 - tri / x) / tetra
        y = np.where(active, y + dif, y)
        if np.max(np.abs(dif[active] / y[active])) < 1e-8:
            break
    return y


def fit_f_dist(s2: np.ndarray, df: float) -> tuple[float, float]:
    """Estimate prior degrees of freedom d0 and prior scale s0^2 by matching the
    sample variances s2 (each with `df` residual d.f.) to a scaled F prior."""
    s2 = np.asarray(s2, dtype=float)
    s2 = s2[np.isfinite(s2) & (s2 > 0)]
    if len(s2) < 2:
        return 0.0, float(np.nanmean(s2)) if len(s2) else np.nan
    z = np.log(s2)
    e = z - special.digamma(df / 2.0) + np.log(df / 2.0)
    emean = e.mean()
    evar = e.var(ddof=1) - special.polygamma(1, df / 2.0)
    if evar > 0:
        d0 = 2.0 * float(_trigamma_inverse(np.array([evar]))[0])
        s0_2 = float(np.exp(emean + special.digamma(d0 / 2.0) - np.log(d0 / 2.0)))
    else:
        d0 = np.inf
        s0_2 = float(np.exp(emean))
    return d0, s0_2


def ebayes_moderated_onesample(changes: np.ndarray) -> dict:
    """Empirical-Bayes moderated one-sample t across analytes.

    `changes` is an (n_analytes, n_subjects) array of per-subject paired
    contrasts (e.g. post-flight minus each crew member's own pre-flight median).
    Variance information is borrowed across analytes so that an n=4 contrast is
    stable, which is exactly the small-n regime of the challenge.
    """
    X = np.asarray(changes, dtype=float)
    n_analytes, n = X.shape
    df = n - 1
    mean = np.nanmean(X, axis=1)
    var = np.nanvar(X, axis=1, ddof=1)
    d0, s0_2 = fit_f_dist(var, df)

    if np.isfinite(d0):
        post_var = (d0 * s0_2 + df * var) / (d0 + df)
        total_df = d0 + df
    else:  # infinite prior d.f. -> fully shrink to the prior scale
        post_var = np.full_like(var, s0_2)
        total_df = np.full_like(var, 1e6)

    se_ordinary = np.sqrt(var / n)
    se_moderated = np.sqrt(post_var / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ordinary = mean / se_ordinary
        t_moderated = mean / se_moderated
    total_df_arr = np.full(n_analytes, total_df) if np.isscalar(total_df) else total_df
    p_moderated = 2.0 * stats.t.sf(np.abs(t_moderated), df=total_df_arr)
    q_moderated = benjamini_hochberg(p_moderated)
    return {
        "mean_change": mean,
        "sd_change": np.sqrt(var),
        "posterior_sd": np.sqrt(post_var),
        "t_ordinary": t_ordinary,
        "t_moderated": t_moderated,
        "df_total": total_df_arr,
        "p_moderated": p_moderated,
        "q_moderated": q_moderated,
        "prior_df": d0,
        "prior_scale": s0_2,
    }


def exact_signflip_test(changes: np.ndarray) -> np.ndarray:
    """Exact two-sided sign-flip permutation p-value for a one-sample mean.

    With n subjects there are only 2**n sign assignments. Because this is a
    two-sided test on an absolute statistic, the observed assignment and its full
    negation always tie the maximum, so the smallest attainable p-value is
    2/2**n (= 0.125 at n=4), not 1/2**n. Reporting this floor honestly is part of
    the point: it shows what single-analyte inference can and cannot claim from
    four people, independent of any normality assumption.
    """
    X = np.asarray(changes, dtype=float)
    n_analytes, n = X.shape
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))  # (2**n, n)
    obs = np.abs(np.nanmean(X, axis=1))
    flipped = np.abs((signs @ X.T) / n)  # (2**n, n_analytes)
    p = (flipped >= obs[None, :] - 1e-12).mean(axis=0)
    return p


# --------------------------------------------------------------------------- #
# High-dimensional covariance: Ledoit-Wolf analytic shrinkage
# --------------------------------------------------------------------------- #
def ledoit_wolf_shrinkage(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Analytic Ledoit-Wolf shrinkage of the sample covariance toward a scaled
    identity. Returns (Sigma, shrinkage_intensity). Works when p > n, where the
    raw sample covariance is singular and Mahalanobis distance is undefined."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    S = (Xc.T @ Xc) / n
    mu = np.trace(S) / p                       # mean eigenvalue (identity scale)
    d2 = ((S - mu * np.eye(p)) ** 2).sum() / p  # ||S - mu I||^2 (normalized)
    b_bar2 = 0.0
    for i in range(n):
        xi = Xc[i][:, None]
        diff = xi @ xi.T - S
        b_bar2 += (diff ** 2).sum() / p
    b_bar2 /= n ** 2
    b2 = min(b_bar2, d2)
    a2 = d2 - b2
    if d2 <= 0:
        return S, 0.0
    shrink = b2 / d2
    Sigma = shrink * mu * np.eye(p) + (a2 / d2) * S
    return Sigma, float(shrink)


def mahalanobis_departure(
    reference: np.ndarray, observations: np.ndarray
) -> tuple[np.ndarray, float]:
    """Regularized Mahalanobis departure of each row of `observations` from the
    distribution defined by `reference`, using a Ledoit-Wolf covariance. Returns
    (distances, shrinkage_intensity)."""
    reference = np.asarray(reference, dtype=float)
    observations = np.asarray(observations, dtype=float)
    center = np.nanmean(reference, axis=0)
    Sigma, shrink = ledoit_wolf_shrinkage(reference)
    Sigma += 1e-6 * np.eye(Sigma.shape[0])
    precision = np.linalg.pinv(Sigma)
    diff = observations - center
    dist = np.sqrt(np.einsum("ij,jk,ik->i", diff, precision, diff))
    return dist, shrink


# --------------------------------------------------------------------------- #
# Gaussian-process within-subject trajectories
# --------------------------------------------------------------------------- #
@dataclass
class GaussianProcess:
    """RBF-kernel GP regression with marginal-likelihood selection of length-
    scale and observation noise over a small grid. Used to turn a handful of
    irregular mission-day samples into a smooth trajectory with honest
    predictive uncertainty."""

    lengthscale: float = 1.0
    noise: float = 1.0
    signal: float = 1.0
    _x: np.ndarray = field(default=None, repr=False)
    _y: np.ndarray = field(default=None, repr=False)
    _L: np.ndarray = field(default=None, repr=False)
    _alpha: np.ndarray = field(default=None, repr=False)
    _ymean: float = 0.0

    def _kernel(self, a, b, ls, sig):
        d2 = (a[:, None] - b[None, :]) ** 2
        return sig ** 2 * np.exp(-0.5 * d2 / ls ** 2)

    def _log_marginal(self, x, y, ls, sig, noise):
        K = self._kernel(x, x, ls, sig) + noise ** 2 * np.eye(len(x))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return -np.inf, None, None
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
        lml = -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(x) * np.log(2 * np.pi)
        return lml, L, alpha

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self._ymean = float(np.mean(y))
        yc = y - self._ymean
        span = max(np.ptp(x), 1.0)
        y_sd = max(np.std(yc), 1e-6)
        best = (-np.inf, None, None, None)
        for ls in span * np.array([0.05, 0.08, 0.12, 0.2, 0.35, 0.6, 1.0]):
            for sig in y_sd * np.array([0.5, 1.0, 2.0]):
                for noise in y_sd * np.array([0.05, 0.1, 0.25, 0.5, 1.0]):
                    lml, L, alpha = self._log_marginal(x, yc, ls, sig, noise)
                    if lml > best[0]:
                        best = (lml, ls, sig, noise)
        _, ls, sig, noise = best
        self.lengthscale, self.signal, self.noise = ls, sig, noise
        self._x, self._y = x, yc
        _, self._L, self._alpha = self._log_marginal(x, yc, ls, sig, noise)
        return self

    def predict(self, x_star):
        x_star = np.asarray(x_star, dtype=float)
        Ks = self._kernel(x_star, self._x, self.lengthscale, self.signal)
        mean = Ks @ self._alpha + self._ymean
        v = np.linalg.solve(self._L, Ks.T)
        Kss = self._kernel(x_star, x_star, self.lengthscale, self.signal)
        var = np.diag(Kss) - np.sum(v ** 2, axis=0)
        var = np.clip(var, 1e-9, None) + self.noise ** 2
        return mean, np.sqrt(var)


# --------------------------------------------------------------------------- #
# Heteroscedastic normative reference model (for the NHANES layer)
# --------------------------------------------------------------------------- #
@dataclass
class HeteroscedasticNormativeModel:
    """Covariate-adjusted reference model with a covariate-DEPENDENT predictive
    variance. The mean is a ridge-stabilized linear model; the log residual
    variance is itself regressed on the covariates, so the predictive SD widens
    where the reference data are genuinely more variable. This is the predictive
    distribution that normative modeling (Marquand 2016) requires, in contrast
    to a single global residual scale."""

    covariates: list
    outcome: str
    beta: np.ndarray = None
    gamma: np.ndarray = None
    x_mean: np.ndarray = None
    x_scale: np.ndarray = None
    base_sigma: float = 1.0

    def _design(self, X):
        Xs = (X - self.x_mean) / self.x_scale
        return np.column_stack([np.ones(len(Xs)), Xs])

    def fit(self, X, y, alpha=1.0):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.x_mean = X.mean(axis=0)
        self.x_scale = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        D = self._design(X)
        pen = np.eye(D.shape[1]) * alpha
        pen[0, 0] = 0.0
        self.beta = np.linalg.solve(D.T @ D + pen, D.T @ y)
        resid = y - D @ self.beta
        self.base_sigma = float(np.std(resid))
        # variance model: regress log squared residual on covariates.
        # log(resid^2) estimates log(sigma^2) with a downward bias of
        # E[log chi^2_1] = psi(1/2) + log 2 = -1.2704; correct the (unpenalized)
        # intercept so the predictive variance is unbiased (Harvey 1976).
        log_r2 = np.log(resid ** 2 + 1e-8)
        self.gamma = np.linalg.solve(D.T @ D + pen, D.T @ log_r2)
        self.gamma[0] += 1.2704
        return self

    def predict(self, X):
        D = self._design(np.asarray(X, dtype=float))
        mean = D @ self.beta
        sd = np.sqrt(np.exp(D @ self.gamma))
        sd = np.clip(sd, 0.25 * self.base_sigma, 4.0 * self.base_sigma)
        return mean, sd

    def zscore(self, X, y):
        mean, sd = self.predict(X)
        return (np.asarray(y, dtype=float) - mean) / sd
