"""Classical statistics: leakage audit, effect sizes, correlations, VIF, reliability, Firth/MLE logit."""
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import expit
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import config as C

def _adjust(p, method):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method=method)[1]
    return out


def data_quality(raw):
    r = raw.replace(r"^\s*$", np.nan, regex=True)
    return pd.DataFrame({
        "column": r.columns,
        "dtype": r.dtypes.astype(str).values,
        "missing_n": r.isna().sum().values,
        "missing_pct": (r.isna().mean() * 100).round(2).values,
        "n_unique": r.nunique().values,
        "example": [str(r[c].dropna().iloc[0])[:40] if r[c].notna().any() else "" for c in r.columns],
    })


def cramers_v(x, y):
    """Bias-corrected Cramér's V (Bergsma, 2013)."""
    ct = pd.crosstab(np.asarray(x), np.asarray(y))
    if min(ct.shape) < 2:
        return np.nan, np.nan, np.nan, 0
    chi2, p, dof, _ = stats.chi2_contingency(ct, correction=False)
    n = ct.values.sum()
    r, k = ct.shape
    phi2c = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return (np.sqrt(phi2c / denom) if denom > 0 else np.nan), chi2, p, dof


def leakage_audit(raw, y, cols, seed, n_jobs=-1):
    """Univariate 5-fold CV AUC of every raw column. AUC≈1 => target leakage."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    r = raw.replace(r"^\s*$", np.nan, regex=True)
    rows = []
    for c in cols:
        s = r[[c]]
        if s[c].isna().all():
            continue
        if pd.api.types.is_numeric_dtype(s[c]):
            Xc = s
            pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                 StandardScaler(), LogisticRegression(max_iter=2000))
            binned = s[c] if s[c].nunique() <= 10 else pd.qcut(s[c], 5, duplicates="drop")
        else:
            Xc = s.fillna("NA").astype(str)
            pipe = make_pipeline(OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=40),
                                 LogisticRegression(max_iter=2000))
            binned = Xc[c]
        try:
            auc = cross_val_score(pipe, Xc, y, cv=cv, scoring="roc_auc", n_jobs=n_jobs).mean()
        except Exception:
            auc = np.nan
        v, chi2, p, _ = cramers_v(pd.Series(binned).astype(str).fillna("NA"), y)
        verdict = ("CRITICAL: near-deterministic of target" if auc >= C.LEAKAGE_AUC
                   else "Review: very strong" if auc >= 0.85 else "OK")
        if c in C.LEAKAGE_COLS:
            verdict += " | post-outcome by design (excluded)"
        rows.append({"column": c, "cv_auc": auc, "cramers_v": v, "chi2_p": p,
                     "n_unique": int(s[c].nunique()), "verdict": verdict})
    return pd.DataFrame(rows).sort_values("cv_auc", ascending=False).reset_index(drop=True)


def group_comparison(df, cols, y):
    """Mann-Whitney U, rank-biserial r, Hedges g, point-biserial r, Holm & BH adjustment."""
    y = y.astype(int)
    rows = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce")
        x1, x0 = x[y == 1].dropna(), x[y == 0].dropna()
        if len(x1) < 3 or len(x0) < 3 or x.nunique() < 2:
            continue
        U, p = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        n1, n0 = len(x1), len(x0)
        rrb = 2 * U / (n1 * n0) - 1
        sp = np.sqrt(((n1 - 1) * x1.var(ddof=1) + (n0 - 1) * x0.var(ddof=1)) / (n1 + n0 - 2))
        d = (x1.mean() - x0.mean()) / sp if sp > 0 else np.nan
        g = d * (1 - 3 / (4 * (n1 + n0) - 9))
        m = x.notna()
        rpb, ppb = stats.pointbiserialr(y[m], x[m])
        rows.append({"feature": c, "mean_dropout": x1.mean(), "mean_retained": x0.mean(),
                     "median_dropout": x1.median(), "median_retained": x0.median(),
                     "U": U, "p_mwu": p, "rank_biserial": rrb, "univariate_auc": (rrb + 1) / 2,
                     "hedges_g": g, "point_biserial_r": rpb, "p_point_biserial": ppb})
    out = pd.DataFrame(rows)
    out["p_holm"] = _adjust(out["p_mwu"], "holm")
    out["q_fdr_bh"] = _adjust(out["p_mwu"], "fdr_bh")
    return out.sort_values("rank_biserial", key=np.abs, ascending=False).reset_index(drop=True)


def categorical_association(df, cols, y):
    rows = []
    for c in cols:
        if c not in df.columns:
            continue
        x = df[c].fillna("NA").astype(str)
        v, chi2, p, dof = cramers_v(x, y)
        rows.append({"feature": c, "levels": x.nunique(), "chi2": chi2, "dof": dof,
                     "p": p, "cramers_v_bias_corrected": v})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_fdr_bh"] = _adjust(out["p"], "fdr_bh")
    return out


def mutual_information(df, cols, y, seed):
    X = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(
        df[cols].apply(pd.to_numeric, errors="coerce"))
    mi = mutual_info_classif(X, y, random_state=seed, n_neighbors=5)
    return pd.DataFrame({"feature": cols, "mutual_info_nats": mi})


def spearman_matrix(df, cols):
    d = df[[c for c in cols if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    d = d.loc[:, (d.notna().sum() > 10) & (d.std() > 0)]
    corr = d.corr(method="spearman")
    pv = pd.DataFrame(np.nan, index=corr.index, columns=corr.columns)
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[:i]:
            m = d[[a, b]].dropna()
            if len(m) > 3:
                _, p = stats.spearmanr(m[a], m[b])
                pv.loc[a, b] = pv.loc[b, a] = p
    return corr, pv


def vif_table(df, cols):
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    X = (X - X.mean()) / X.std()
    Xc = sm.add_constant(X, has_constant="add")
    vif = [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])]
    out = pd.DataFrame({"feature": X.columns, "VIF": vif,
                        "tolerance": 1 / np.asarray(vif)}).sort_values("VIF", ascending=False)
    return out.reset_index(drop=True), float(np.linalg.cond(X.values))


def cronbach_alpha(X):
    X = pd.DataFrame(X).dropna()
    k = X.shape[1]
    if k < 2:
        return np.nan
    tot = X.sum(axis=1).var(ddof=1)
    return np.nan if tot == 0 else k / (k - 1) * (1 - X.var(ddof=1).sum() / tot)


def reliability(df, scales, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    rows, items_rows = [], []
    for name, items in scales.items():
        X = df[items].dropna()
        if len(X) < 10:
            continue
        a = cronbach_alpha(X)
        boots = [cronbach_alpha(X.iloc[rng.integers(0, len(X), len(X))]) for _ in range(n_boot)]
        corr = X.corr().values
        k = len(items)
        avg_r = (np.nansum(corr) - k) / (k * (k - 1))
        eig = np.sort(np.linalg.eigvalsh(np.nan_to_num(corr)))[::-1]
        rows.append({"scale": name, "items": k, "n": len(X), "cronbach_alpha": a,
                     "alpha_ci_low": np.nanpercentile(boots, 2.5),
                     "alpha_ci_high": np.nanpercentile(boots, 97.5),
                     "mean_inter_item_r": avg_r, "first_eigen_share": eig[0] / k})
        for it in items:
            rest = X.drop(columns=it).sum(axis=1)
            items_rows.append({"scale": name, "item": it,
                               "corrected_item_total_r": X[it].corr(rest),
                               "alpha_if_deleted": cronbach_alpha(X.drop(columns=it))})
    return pd.DataFrame(rows), pd.DataFrame(items_rows)


def firth_logit(X, y, max_iter=200, tol=1e-8):
    """Firth (1993) bias-reduced logistic regression — Jeffreys-prior penalised likelihood.
    Score: U*(β) = Xᵀ[y − π + h ⊙ (½ − π)], h = diag(W½ X (XᵀWX)⁻¹ Xᵀ W½)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = np.zeros(X.shape[1])

    def pen_ll(b):
        pi = np.clip(expit(X @ b), 1e-12, 1 - 1e-12)
        info = X.T @ (X * (pi * (1 - pi))[:, None])
        return np.sum(y * np.log(pi) + (1 - y) * np.log(1 - pi)) + 0.5 * np.linalg.slogdet(info)[1]

    ll_old = pen_ll(beta)
    for _ in range(max_iter):
        pi = expit(X @ beta)
        W = pi * (1 - pi)
        Iinv = np.linalg.pinv(X.T @ (X * W[:, None]))
        h = np.einsum("ij,jk,ik->i", X, Iinv, X) * W
        step = Iinv @ (X.T @ (y - pi + h * (0.5 - pi)))
        mx = np.max(np.abs(step))
        if mx > 5:
            step *= 5 / mx
        for _ in range(30):                      # step-halving
            nb = beta + step
            ll_new = pen_ll(nb)
            if ll_new >= ll_old - 1e-10:
                break
            step /= 2
        beta = nb
        if np.max(np.abs(step)) < tol:
            break
        ll_old = ll_new
    pi = expit(X @ beta)
    cov = np.linalg.pinv(X.T @ (X * (pi * (1 - pi))[:, None]))
    return beta, np.sqrt(np.diag(cov))


def _standardized_logit_predictors(df, predictors):
    d = df[[p for p in predictors if p in df.columns]].apply(pd.to_numeric, errors="coerce")
    d = d.loc[:, d.notna().mean() > 0.5]
    d = d.fillna(d.median())
    d = d.loc[:, d.std() > 0]
    return (d - d.mean()) / d.std(ddof=0)


def inferential_logit(df, y, predictors):
    """Standardised-predictor logit → odds ratios per 1 SD. Falls back to Firth under separation."""
    z = _standardized_logit_predictors(df, predictors)
    X = sm.add_constant(z, has_constant="add")
    yv = y.loc[X.index].astype(float).values
    method, healthy = "Maximum likelihood", False
    try:
        res = sm.Logit(yv, X).fit(disp=0, maxiter=300)
        healthy = (res.mle_retvals.get("converged", False) and np.all(np.isfinite(res.bse))
                   and np.max(np.abs(res.params)) < 10 and np.max(res.bse) < 50)
    except Exception:
        healthy = False
    if healthy:
        beta, se = res.params.values, res.bse.values
    else:
        method = "Firth penalised likelihood (separation detected)"
        beta, se = firth_logit(X.values, yv)
    zst = beta / se
    p = 2 * stats.norm.sf(np.abs(zst))
    table = pd.DataFrame({"term": X.columns, "coef": beta, "se": se, "z": zst, "p": p,
                          "OR": np.exp(beta), "CI_low": np.exp(beta - 1.96 * se),
                          "CI_high": np.exp(beta + 1.96 * se)})
    pi = np.clip(expit(X.values @ beta), 1e-12, 1 - 1e-12)
    n, k = X.shape
    llf = np.sum(yv * np.log(pi) + (1 - yv) * np.log(1 - pi))
    yb = yv.mean()
    lln = n * (yb * np.log(yb) + (1 - yb) * np.log(1 - yb))
    lr = 2 * (llf - lln)
    nag = (1 - np.exp(2 * (lln - llf) / n)) / (1 - np.exp(2 * lln / n))
    fit = {"method": method, "n": n, "k_predictors": k - 1, "loglik": llf, "loglik_null": lln,
           "LR_chi2": lr, "LR_df": k - 1, "LR_p": stats.chi2.sf(lr, k - 1),
           "McFadden_R2": 1 - llf / lln, "Nagelkerke_R2": nag,
           "AIC": 2 * k - 2 * llf, "BIC": k * np.log(n) - 2 * llf,
           "AUC_in_sample": roc_auc_score(yv, pi)}
    return table, fit


def _fit_interaction_glm(formula, data):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Perfect separation.*")
        fit = smf.glm(
            formula, data=data, family=sm.families.Binomial(), missing="raise"
        ).fit(maxiter=300)
    if not fit.converged or not np.isfinite(fit.llf):
        raise ValueError("The logistic model did not converge to a finite likelihood.")
    return fit


def pairwise_logit_interactions(df, y, predictors):
    """Test each two-way interaction against the same main-effects GLM."""
    data = _standardized_logit_predictors(df, predictors)
    columns = list(data.columns)
    if len(columns) < 2:
        raise ValueError("At least two usable predictors are required.")
    data["_dropout_outcome"] = y.loc[data.index].astype(float)
    formula = "_dropout_outcome ~ " + " + ".join(columns)
    main_fit = _fit_interaction_glm(formula, data)

    rows = []
    for left, right in combinations(columns, 2):
        term = f"{left}:{right}"
        row = {
            "interaction": term, "n": int(main_fit.nobs), "coefficient": np.nan,
            "coef_ci_low": np.nan, "coef_ci_high": np.nan,
            "LR_chi2": np.nan, "LR_df": np.nan, "LR_p": np.nan, "status": "ok",
        }
        try:
            fit = _fit_interaction_glm(f"{formula} + {term}", data)
            df_diff = int(fit.df_model - main_fit.df_model)
            lr_stat = 2 * (fit.llf - main_fit.llf)
            if fit.nobs != main_fit.nobs or df_diff != 1 or lr_stat < -1e-8:
                raise ValueError("The models do not support a one-degree-of-freedom LR test.")
            lr_stat = max(0.0, lr_stat)
            ci_low, ci_high = fit.conf_int().loc[term]
            row.update(
                coefficient=fit.params[term], coef_ci_low=ci_low, coef_ci_high=ci_high,
                LR_chi2=lr_stat, LR_df=df_diff, LR_p=stats.chi2.sf(lr_stat, df_diff),
            )
        except (ValueError, PerfectSeparationError, np.linalg.LinAlgError, Warning) as exc:
            row["status"] = str(exc)
        rows.append(row)

    results = pd.DataFrame(rows)
    results["LR_p_holm"] = _adjust(results["LR_p"], method="holm")
    return results.sort_values("LR_p", kind="stable", ignore_index=True)



def _logit_formula(columns):
    return "_dropout_outcome ~ " + (" + ".join(columns) if columns else "1")


def course_logit_analysis(df, y, predictors):
    """Run AIC forward selection, focused LR tests and residual diagnostics."""
    data = _standardized_logit_predictors(df, predictors)
    remaining = list(data.columns)
    data["_dropout_outcome"] = y.loc[data.index].astype(float)
    selected = []
    current = _fit_interaction_glm(_logit_formula(selected), data)
    selection = [{"step": 0, "added": "(intercept only)", "AIC": current.aic,
                  "AIC_improvement": np.nan, "terms": "", "n": int(current.nobs)}]

    while remaining:
        candidates = []
        for name in remaining:
            try:
                fit = _fit_interaction_glm(_logit_formula(selected + [name]), data)
            except (ValueError, PerfectSeparationError, np.linalg.LinAlgError, Warning):
                continue
            candidates.append((fit.aic, name, fit))
        if not candidates:
            break

        aic, name, fit = min(candidates, key=lambda item: (item[0], item[1]))
        improvement = current.aic - aic
        if improvement <= 1e-8:
            break

        selected.append(name)
        remaining.remove(name)
        current = fit
        selection.append({"step": len(selected), "added": name, "AIC": aic,
                          "AIC_improvement": improvement, "terms": ", ".join(selected),
                          "n": int(fit.nobs)})

    full = _fit_interaction_glm(_logit_formula(list(data.columns.drop("_dropout_outcome"))), data)
    comparison = pd.DataFrame([
        {"model": label, "n": int(fit.nobs), "predictors": int(fit.df_model),
         "loglik": fit.llf, "AIC": fit.aic, "BIC": fit.bic_llf}
        for label, fit in (("full main-effects", full), ("AIC-selected main-effects", current))
    ])

    # Compare each focal interaction with the same hierarchy-preserving model.
    pairs = [("engagement_index", "tech_burden"), ("engagement_index", "perf_change")]
    available = [(left, right) for left, right in pairs if {left, right}.issubset(data.columns)]
    focal_columns = list(dict.fromkeys(selected + [name for pair in available for name in pair]))
    focal_formula = _logit_formula(focal_columns)
    focal_base = _fit_interaction_glm(focal_formula, data)
    tests, profiles = [], []
    for left, right in available:
        term = f"{left}:{right}"
        fit = _fit_interaction_glm(f"{focal_formula} + {term}", data)
        df_diff = int(fit.df_model - focal_base.df_model)
        lr_stat = 2 * (fit.llf - focal_base.llf)
        if fit.nobs != focal_base.nobs or df_diff != 1 or lr_stat < -1e-8:
            raise ValueError(f"Invalid nested LR comparison for {term}.")
        lr_stat = max(lr_stat, 0.0)
        ci_low, ci_high = fit.conf_int().loc[term]
        tests.append({"interaction": term, "n": int(fit.nobs), "base_terms": ", ".join(focal_columns),
                      "coefficient": fit.params[term], "coef_ci_low": ci_low, "coef_ci_high": ci_high,
                      "LR_chi2": lr_stat, "LR_df": df_diff, "LR_p": stats.chi2.sf(lr_stat, df_diff)})
        x = np.linspace(data[right].quantile(0.05), data[right].quantile(0.95), 60)
        for group, level in data[left].quantile([0.25, 0.50, 0.75]).items():
            profile = pd.DataFrame(0.0, index=range(len(x)), columns=focal_columns)
            profile[left] = level
            profile[right] = x
            profiles.append(pd.DataFrame({"interaction": term, "x_standardized": x,
                                          "engagement_quantile": group,
                                          "predicted_dropout": fit.predict(profile)}))

    focused = pd.DataFrame(tests)
    if not focused.empty:
        focused["LR_p_holm_focused"] = _adjust(focused["LR_p"], method="holm")

    residuals = pd.DataFrame({
        "row": data.index, "observed_dropout": data["_dropout_outcome"].to_numpy(),
        "fitted_probability": np.asarray(current.fittedvalues),
        "deviance_residual": np.asarray(current.resid_deviance),
        "pearson_residual": np.asarray(current.resid_pearson),
        "studentized_pearson_residual": np.asarray(current.get_influence().resid_studentized),
    })
    return {
        "logit_forward_selection": pd.DataFrame(selection),
        "logit_aic_model_comparison": comparison,
        "logit_focused_interaction_lr": focused,
        "logit_interaction_profiles": pd.concat(profiles, ignore_index=True) if profiles else pd.DataFrame(),
        "logit_residuals": residuals,
    }
