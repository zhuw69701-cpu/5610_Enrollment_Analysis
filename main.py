"""Online-learning dropout early-warning pipeline (ISOM5610).
Run:  python main.py --data data/online_learning_dropout.csv  [--fast] [--use-text]
"""
import argparse
import traceback
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, learning_curve,
                                     permutation_test_score, train_test_split)

from src import config as C
from src import evaluation as E
from src import modeling as M
from src import plotting as P
from src import statistics_tests as ST
from src.preprocessing import clean_label, engineer, load_raw

BUDGETS = {
    "full": dict(outer=5, repeats=3, inner=3, n_iter=20, n_boot=2000, n_perm=200, perm_rep=30, coef_boot=500),
    "fast": dict(outer=5, repeats=1, inner=3, n_iter=6, n_boot=300, n_perm=30, perm_rep=10, coef_boot=100),
}


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def safe(label, fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:
        log(f"   ! {label} skipped: {e}")
        traceback.print_exc(limit=1)
        return None


def md_table(df, fmt="{:.3f}"):
    df = df.reset_index() if df.index.name else df
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                              for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def parse_args():
    ap = argparse.ArgumentParser(description="Online-learning dropout early-warning pipeline")
    ap.add_argument("--data", default=str(C.DEFAULT_DATA))
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--use-text", action="store_true", help="deploy model with TF-IDF free-text features")
    ap.add_argument("--threshold-rule", choices=["F2", "F1", "Youden"], default="F2")
    ap.add_argument("--test-size", type=float, default=0.20)
    ap.add_argument("--n-jobs", type=int, default=-1)
    return ap.parse_args()



def cost_sensitive_thresholds(y_train, p_train, y_test, p_test, baseline_threshold, baseline_rule):
    """Select cost-minimizing cutoffs on OOF training predictions and score on holdout."""
    y_train, p_train = np.asarray(y_train), np.asarray(p_train)
    y_test, p_test = np.asarray(y_test), np.asarray(p_test)
    # Include every distinct flagging rule, including contacting nobody.
    thresholds = np.r_[np.nextafter(1.0, np.inf), np.unique(p_train)[::-1]]
    positive = np.sort(p_train[y_train == 1])
    negative = np.sort(p_train[y_train == 0])
    train_fn = np.searchsorted(positive, thresholds, side="left")
    train_fp = len(negative) - np.searchsorted(negative, thresholds, side="left")
    rows = []
    for fn_cost in (1, 2, 5):
        cost = fn_cost * train_fn + train_fp
        # Descending cutoffs break ties in favor of fewer contacts.
        selected = thresholds[cost.argmin()]
        for rule, cutoff in (("cost-minimizing", selected), (baseline_rule, baseline_threshold)):
            pred = p_test >= cutoff
            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
            train_alerts = p_train >= cutoff
            rows.append({
                "rule": rule, "cost_FN": fn_cost, "cost_FP": 1,
                "threshold": cutoff,
                "oof_cost": int(fn_cost * ((y_train == 1) & ~train_alerts).sum()
                                + ((y_train == 0) & train_alerts).sum()),
                "test_contacts": int(tp + fp), "test_TP": int(tp), "test_FP": int(fp),
                "test_FN": int(fn), "test_TN": int(tn), "test_cost": int(fn_cost * fn + fp),
            })
    return pd.DataFrame(rows)


def plot_course_logit(tables, figure_dir):
    import matplotlib.pyplot as plt

    residuals = tables["logit_residuals"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(residuals["fitted_probability"], residuals["deviance_residual"],
               alpha=0.30, s=14)
    ax.axhline(0, color="0.35", linewidth=1)
    ax.set(xlabel="Fitted dropout probability", ylabel="Deviance residual",
           title="AIC-selected logistic regression: residual diagnostics")
    fig.tight_layout()
    fig.savefig(figure_dir / "fig_logit_residuals.png", dpi=160)
    plt.close(fig)

    profiles = tables["logit_interaction_profiles"]
    if not profiles.empty:
        grouped = list(profiles.groupby("interaction", sort=False))
        fig, axes = plt.subplots(1, len(grouped), figsize=(6 * len(grouped), 4), squeeze=False)
        for ax, (term, frame) in zip(axes[0], grouped):
            for quantile, line in frame.groupby("engagement_quantile", sort=True):
                ax.plot(line["x_standardized"], line["predicted_dropout"],
                        label=f"Engagement P{quantile * 100:.0f}")
            ax.set(xlabel=f"{C.pretty(term.split(':')[1])} (standardized)",
                   ylabel="Fitted dropout probability", ylim=(0, 1))
            ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / "fig_logit_interactions.png", dpi=160)
        plt.close(fig)


def main():
    args = parse_args()
    B = BUDGETS["fast" if args.fast else "full"]
    seed = C.RANDOM_STATE
    for w in (ConvergenceWarning, UserWarning, FutureWarning, RuntimeWarning):
        warnings.filterwarnings("ignore", category=w)
    for d in (C.FIG_DIR, C.TAB_DIR, C.MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    P.set_style()
    T = {}

    # 1. LOAD ----------------------------------------------------------------
    log("1/9 Loading data")
    raw = load_raw(args.data)
    if C.TARGET not in raw.columns:
        raise KeyError(f"'{C.TARGET}' column not found")
    raw = raw.loc[pd.to_numeric(raw[C.TARGET], errors="coerce").isin([0, 1])].reset_index(drop=True)
    y_raw = pd.to_numeric(raw[C.TARGET]).astype(int)
    log(f"   n = {len(raw)}, dropout prevalence = {y_raw.mean():.3f}")

    # 2. QUALITY + LEAKAGE AUDIT ----------------------------------------------
    log("2/9 Data quality & leakage audit")
    T["01_data_quality"] = ST.data_quality(raw)
    P.plot_missingness(T["01_data_quality"].set_index("column")["missing_pct"])
    P.plot_class_balance(y_raw)
    audit_cols = [c for c in raw.columns if c not in {C.TARGET, "timestamp", *C.EMPTY_COLS}]
    audit = ST.leakage_audit(raw, y_raw, audit_cols, seed, args.n_jobs)
    T["02_leakage_audit"] = audit
    P.plot_leakage_audit(audit)
    flagged = audit.loc[audit.cv_auc >= C.LEAKAGE_AUC, "column"].tolist()
    text_cols = [c for c in C.TEXT_COLS if c not in flagged]
    excluded = sorted(set(C.LEAKAGE_COLS) | (set(flagged) & set(C.TEXT_COLS)))
    for c in flagged:
        if c not in excluded:
            log(f"   ! '{c}' is near-deterministic of target (kept: verify it is pre-outcome!)")
    log(f"   excluded as leakage: {excluded}")

    df = engineer(raw, text_cols=text_cols)
    y = df[C.TARGET].astype(int)

    # 3. CLASSICAL STATISTICS -----------------------------------------------
    log("3/9 Statistical tests, correlations, reliability, inferential logit")
    num_cols = C.NUMERIC_FEATURES + C.COMPOSITES
    grp = ST.group_comparison(df, num_cols, y).merge(ST.mutual_information(df, num_cols, y, seed),
                                                     on="feature", how="left")
    T["03_group_tests_effect_sizes"] = grp
    T["04_categorical_cramers_v"] = ST.categorical_association(
        df, C.CATEGORICAL_FEATURES + ["education_level", "platform_usage_duration",
                                      "hours_per_week", "academic_performance_change"], y)
    corr, corr_p = ST.spearman_matrix(df, C.CORR_COLS + [C.TARGET])
    T["05_spearman_rho"], T["06_spearman_p"] = corr, corr_p
    vif, cond = ST.vif_table(df, C.NUMERIC_FEATURES)
    T["07_vif"] = vif
    rel, rel_items = ST.reliability(df, {"Engagement": C.ENGAGEMENT_ITEMS,
                                         "Learning experience": C.EXPERIENCE_ITEMS,
                                         "Technical burden": C.TECH_ITEMS}, n_boot=min(B["n_boot"], 1000))
    T["08_reliability"], T["09_item_analysis"] = rel, rel_items
    or_tab, logit_fit = ST.inferential_logit(df, y, C.LOGIT_PREDICTORS)
    T["10_logit_odds_ratios"], T["11_logit_fit"] = or_tab, pd.DataFrame([logit_fit])
    interaction_lr = safe(
        "pairwise logistic interactions",
        ST.pairwise_logit_interactions, df, y, C.LOGIT_PREDICTORS,
    )
    if interaction_lr is not None:
        T["logit_interaction_lr"] = interaction_lr
    course_logit = safe("AIC selection and logit diagnostics",
                        ST.course_logit_analysis, df, y, C.LOGIT_PREDICTORS)
    if course_logit is not None:
        T.update(course_logit)
        safe("logit diagnostic figures", plot_course_logit, course_logit, C.FIG_DIR)
    P.plot_corr_heatmap(corr); P.plot_associations(grp); P.plot_forest(or_tab, logit_fit)

    # 4. SPLIT -----------------------------------------------------------------
    log("4/9 Stratified train / hold-out split")
    feats_struct = (C.NUMERIC_FEATURES, C.CATEGORICAL_FEATURES, None)
    feats_text = (C.NUMERIC_FEATURES, C.CATEGORICAL_FEATURES, C.TEXT_FEATURE)
    feats_main, feats_alt = (feats_text, feats_struct) if args.use_text else (feats_struct, feats_text)
    cols_main = feats_main[0] + feats_main[1] + ([feats_main[2]] if feats_main[2] else [])
    assert not set(cols_main) & set(C.LEAKAGE_COLS), "Leakage column in feature set!"
    X_all = df[C.NUMERIC_FEATURES + C.CATEGORICAL_FEATURES + [C.TEXT_FEATURE]]
    idx_tr, idx_te = train_test_split(df.index, test_size=args.test_size, stratify=y, random_state=seed)
    X_tr, X_te, y_tr, y_te = X_all.loc[idx_tr], X_all.loc[idx_te], y.loc[idx_tr], y.loc[idx_te]
    yt = y_te.values
    log(f"   train {len(idx_tr)} | test {len(idx_te)}")

    # 5. NESTED CV -------------------------------------------------------------
    log("5/9 Repeated nested cross-validation (model selection)")
    specs = M.get_model_specs(args.fast)
    cv_df = M.nested_cv(specs, X_tr, y_tr, feats_main, B["outer"], B["repeats"], B["inner"],
                        B["n_iter"], seed, args.n_jobs, log)
    T["12_nested_cv_folds"] = cv_df
    cv_auc = E.summarize_cv(cv_df, "ROC_AUC"); cv_brier = E.summarize_cv(cv_df, "Brier")
    cv_pr = E.summarize_cv(cv_df, "PR_AUC")
    T["13_cv_summary_auc"], T["14_cv_summary_brier"], T["15_cv_summary_prauc"] = cv_auc, cv_brier, cv_pr
    best = cv_auc.drop(index="Baseline (prior)", errors="ignore")["mean"].idxmax()
    T["16_corrected_ttests_vs_best"] = E.pairwise_vs_best(cv_df, best, "ROC_AUC")
    log(f"   best model: {best}  (AUC {cv_auc.loc[best, 'mean']:.3f})")
    P.plot_cv_distribution(cv_df, cv_auc, "ROC_AUC", best, "fig07_nested_cv_auc", True)
    P.plot_cv_distribution(cv_df, cv_brier, "Brier", best, "fig08_nested_cv_brier", False)

    text_increment = None
    if text_cols:
        log("   sensitivity: best model with alternative feature set (text on/off)")
        alt = M.nested_cv({best: specs[best]}, X_tr, y_tr, feats_alt, B["outer"], B["repeats"],
                          B["inner"], B["n_iter"], seed, args.n_jobs, lambda *_: None)
        a = cv_df[cv_df.model == best].sort_values("fold").ROC_AUC.values
        b = alt.sort_values("fold").ROC_AUC.values
        diff, tt, pp = E.corrected_ttest(a, b, cv_df.n_train.mean(), cv_df.n_test.mean())
        text_increment = {"main_set": "with text" if args.use_text else "structured",
                          "AUC_main": a.mean(), "AUC_alt": b.mean(), "diff": diff, "t": tt, "p": pp}
        T["17_text_sensitivity"] = pd.DataFrame([text_increment])

    # 6. FIT ON TRAIN, CALIBRATE, THRESHOLD ----------------------------------
    log("6/9 Tuning all models on full training set; calibrating best")
    fitted, params, test_raw = {}, {}, {}
    for name, (est, grid) in specs.items():
        s = M.make_search(est, grid, feats_main, 5, B["n_iter"], seed, args.n_jobs).fit(X_tr, y_tr)
        fitted[name] = M.best_estimator(s)
        params[name] = str(getattr(s, "best_params_", {}))
        test_raw[name] = fitted[name].predict_proba(X_te)[:, 1]
    T["18_best_hyperparameters"] = pd.DataFrame({"model": list(params), "params": list(params.values())})

    cal_method = "isotonic" if len(y_tr) >= 1000 else "sigmoid"
    final = CalibratedClassifierCV(clone(fitted[best]), method=cal_method, cv=5).fit(X_tr, y_tr)
    p_cal, p_raw = final.predict_proba(X_te)[:, 1], test_raw[best]

    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = cross_val_predict(CalibratedClassifierCV(clone(fitted[best]), method=cal_method, cv=5),
                            X_tr, y_tr, cv=skf, method="predict_proba", n_jobs=args.n_jobs)[:, 1]
    thr_tab = E.threshold_table(y_tr.values, oof)
    thr = float(thr_tab.loc[thr_tab[args.threshold_rule].idxmax(), "threshold"])
    T["19_threshold_table_oof"] = thr_tab
    T["cost_sensitive_thresholds"] = cost_sensitive_thresholds(
        y_tr.values, oof, yt, p_cal, thr, args.threshold_rule,
    )
    log(f"   calibration = {cal_method}; threshold ({args.threshold_rule}) = {thr:.2f}")

    # 7. HOLD-OUT EVALUATION -------------------------------------------------
    log("7/9 Hold-out evaluation with bootstrap & DeLong inference")
    test_ci = E.bootstrap_metrics(yt, p_cal, thr, B["n_boot"], seed)
    T["20_test_metrics_bootstrap_ci"] = test_ci
    T["21_test_all_models"] = pd.DataFrame({n: E.classification_metrics(yt, p, 0.5)
                                            for n, p in test_raw.items()}).T
    auc, auc_lo, auc_hi = E.delong_ci(yt, p_cal)
    T["22_delong_vs_best"] = pd.DataFrame([
        {"comparison": f"{best} (cal.) vs {n}", "AUC_best": a[0], "AUC_other": a[1], "z": z, "p": pv}
        for n, p in test_raw.items() if n != best for a, z, pv in [E.delong_test(yt, p_cal, p)]])
    hl_c, hl_df, hl_p = E.hosmer_lemeshow(yt, p_cal)
    slope, citl = E.calibration_slope_intercept(yt, p_cal)
    slope_r, citl_r = E.calibration_slope_intercept(yt, p_raw)
    T["23_calibration_diagnostics"] = pd.DataFrame([
        {"model": "uncalibrated", "ECE": E.expected_calibration_error(yt, p_raw), "slope": slope_r, "CITL": citl_r,
         "Brier": E.classification_metrics(yt, p_raw)["Brier"]},
        {"model": f"calibrated ({cal_method})", "ECE": E.expected_calibration_error(yt, p_cal), "slope": slope,
         "CITL": citl, "Brier": E.classification_metrics(yt, p_cal)["Brier"], "HL_chi2": hl_c, "HL_df": hl_df, "HL_p": hl_p}])

    roc_probs = {n: p for n, p in test_raw.items() if n != best}
    best_lab = f"{best} (cal.)"; roc_probs[best_lab] = p_cal
    P.plot_roc(yt, roc_probs, best_lab, E.bootstrap_roc_band(yt, p_cal, max(B["n_boot"] // 4, 100), seed))
    P.plot_pr(yt, roc_probs, best_lab)
    P.plot_calibration(yt, {"Uncalibrated": p_raw, f"Calibrated ({cal_method})": p_cal},
                       f"Slope {slope:.2f} · CITL {citl:+.2f} · Hosmer–Lemeshow p = {hl_p:.3f}")
    dca_models = {best_lab: p_cal}
    if best != "Logistic (L2)":
        dca_models["Logistic (L2)"] = test_raw["Logistic (L2)"]
    dca = E.decision_curve(yt, dca_models); T["24_decision_curve"] = dca
    P.plot_decision_curve(dca, thr)
    P.plot_confusion(confusion_matrix(yt, (p_cal >= thr).astype(int), labels=[0, 1]), thr)
    P.plot_threshold_curve(thr_tab, thr, args.threshold_rule)
    P.plot_risk_distribution(yt, p_cal, thr, test_ci.loc["KS", "estimate"])
    P.plot_gains(yt, p_cal)

    # 8. TRUSTWORTHINESS DIAGNOSTICS -----------------------------------------
    log("8/9 Trust diagnostics: permutation test, learning curve, importance, stability, temporal, subgroups")
    perm = safe("permutation test", permutation_test_score, clone(fitted[best]), X_tr, y_tr, cv=skf,
                n_permutations=B["n_perm"], scoring="roc_auc", n_jobs=args.n_jobs, random_state=seed)
    if perm:
        P.plot_permutation_test(*perm)
        T["25_permutation_test"] = pd.DataFrame([{"cv_auc": perm[0], "null_mean": np.mean(perm[1]),
                                                   "null_sd": np.std(perm[1]), "p_value": perm[2]}])
    lc = safe("learning curve", learning_curve, clone(fitted[best]), X_tr, y_tr, cv=skf,
              train_sizes=np.linspace(0.15, 1, 8), scoring="roc_auc", n_jobs=args.n_jobs,
              shuffle=True, random_state=seed)
    if lc:
        P.plot_learning_curve(*lc)
    pi = permutation_importance(final, X_te[cols_main], y_te, scoring="roc_auc",
                                n_repeats=B["perm_rep"], random_state=seed, n_jobs=args.n_jobs)
    imp = pd.DataFrame({"feature": cols_main, "mean": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("mean", ascending=False)
    T["26_permutation_importance"] = imp; P.plot_perm_importance(imp)
    coef = safe("coefficient bootstrap", M.bootstrap_coefficients, fitted["Logistic (L2)"],
                X_tr, y_tr, B["coef_boot"], seed)
    if coef is not None:
        T["27_coef_bootstrap"] = coef; P.plot_coef_stability(coef)

    temporal = None
    if "timestamp" in df and df["timestamp"].notna().mean() > 0.8:
        order = df["timestamp"].dropna().sort_values().index
        cut = int(0.8 * len(order)); early, late = order[:cut], order[cut:]
        if y.loc[early].nunique() == 2 and y.loc[late].nunique() == 2:
            m = clone(fitted[best]).fit(X_all.loc[early], y.loc[early])
            pt = m.predict_proba(X_all.loc[late])[:, 1]
            a_, lo_, hi_ = E.delong_ci(y.loc[late].values, pt)
            temporal = {"train_until": str(df.loc[early, "timestamp"].max()), "n_future": len(late),
                        "AUC": a_, "CI_low": lo_, "CI_high": hi_,
                        "Brier": E.classification_metrics(y.loc[late].values, pt)["Brier"]}
            T["28_temporal_validation"] = pd.DataFrame([temporal])
    groups = df.loc[idx_te, "education_level"].map(clean_label).fillna("Unknown").values
    T["29_subgroup_performance"] = E.subgroup_performance(yt, p_cal, groups, thr)
    shap_ok = safe("SHAP", P.plot_shap, fitted[best], X_te[cols_main])

    # 9. SAVE ----------------------------------------------------------------
    log("9/9 Saving model, predictions, tables, summary")
    tiers = pd.cut(p_cal, [0, thr / 2, thr, 1.0001], labels=["Low", "Medium", "High"], right=False)
    T["30_test_predictions"] = pd.DataFrame({"row": idx_te, "target": yt, "p_uncalibrated": p_raw,
                                             "p_dropout": p_cal, "flag": (p_cal >= thr).astype(int),
                                             "risk_tier": tiers})
    for k, v in T.items():
        v.to_csv(C.TAB_DIR / f"{k}.csv", index=not isinstance(v.index, pd.RangeIndex))
    with pd.ExcelWriter(C.TAB_DIR / "all_results.xlsx") as xw:
        for k, v in T.items():
            v.to_excel(xw, sheet_name=k[:31], index=not isinstance(v.index, pd.RangeIndex))
    joblib.dump({"model": final, "threshold": thr, "features": cols_main, "text_cols": text_cols,
                 "best_model": best, "calibration": cal_method, "trained": datetime.now().isoformat()},
                C.MODEL_DIR / "dropout_model.joblib")

    sig_or = or_tab[(or_tab.term != "const") & (or_tab.p < 0.05)]
    interaction_summary = ["Pairwise LR tests unavailable (see run log)."]
    if interaction_lr is not None:
        tested = interaction_lr["LR_p_holm"].notna()
        significant = interaction_lr["LR_p_holm"].lt(0.05)
        interaction_summary = [
            f"- Valid tests: {tested.sum()}/{len(interaction_lr)}; "
            f"Holm-adjusted p < 0.05: {significant.sum()}.",
            "- See the logit_interaction_lr table for estimates and adjusted p-values.",
        ]
        if significant.any():
            interaction_summary.extend(
                f"- {row.interaction.replace(':', ' × ')}: "
                f"LR χ²({int(row.LR_df)}) = {row.LR_chi2:.2f}, "
                f"Holm-adjusted p = {row.LR_p_holm:.3g}."
                for row in interaction_lr.loc[significant].itertuples(index=False)
            )
    course_summary = ["AIC selection or diagnostics unavailable (see run log)."]
    if course_logit is not None:
        selection = course_logit["logit_forward_selection"]
        course_summary = [
            f"- AIC-selected terms: {selection.iloc[-1]['terms'] or '(intercept only)'}.",
            md_table(course_logit["logit_aic_model_comparison"]),
            "",
            "### Focused interaction LR tests",
            "The focused models share the selected controls and retain both component main effects.",
            "These comparisons follow data-driven selection and are exploratory.",
        ]
        focused = course_logit["logit_focused_interaction_lr"]
        if not focused.empty:
            course_summary.extend(
                f"- {row.interaction.replace(':', ' × ')}: LR χ²({int(row.LR_df)}) = "
                f"{row.LR_chi2:.2f}, raw p = {row.LR_p:.3g}, "
                f"Holm p across focused tests = {row.LR_p_holm_focused:.3g}."
                for row in focused.itertuples(index=False)
            )
        course_summary += ["", "Residuals are saved for the AIC-selected main-effects model."]
    L = ["# Results summary: online-learning dropout early-warning model", "",
         f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", "", "## Data",
         f"- n = **{len(df)}**, dropout prevalence **{y.mean():.1%}**; train/test = {len(idx_tr)}/{len(idx_te)}.",
         f"- Removed empty columns: {', '.join(C.EMPTY_COLS)}.",
         f"- Excluded for target leakage: **{', '.join(excluded)}** "
         f"(univariate CV-AUC: {', '.join(f'{r.column}={r.cv_auc:.3f}' for r in audit[audit.column.isin(excluded)].itertuples())}).",
         "", "## Reliability of survey scales", md_table(rel), "",
         "## Inferential logistic regression (OR per +1 SD)",
         f"- {logit_fit['method']}; McFadden R² = {logit_fit['McFadden_R2']:.3f}, Nagelkerke R² = "
         f"{logit_fit['Nagelkerke_R2']:.3f}, LR χ²({logit_fit['LR_df']}) = {logit_fit['LR_chi2']:.2f}, p = {logit_fit['LR_p']:.3g}.",
         *[f"- {C.pretty(r.term)}: OR = {r.OR:.2f} [{r.CI_low:.2f}, {r.CI_high:.2f}], p = {r.p:.3g}" for r in sig_or.itertuples()],
         f"- Max VIF = {vif.VIF.max():.2f}; condition number = {cond:.1f}.", "",
         "## AIC forward selection and logistic diagnostics", *course_summary, "",
         "## Exploratory interactions in the full main-effects model", *interaction_summary, "",
         "## Model selection: repeated nested CV (corrected 95% CI)", md_table(cv_auc), "",
         f"**Selected model: {best}**", "", "## Hold-out test (calibrated model)",
         f"- ROC-AUC = **{auc:.3f}** (DeLong 95% CI {auc_lo:.3f}–{auc_hi:.3f})",
         *[f"- {k}: {r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]" for k, r in test_ci.iterrows()],
         f"- Threshold ({args.threshold_rule}, chosen on OOF training predictions) = {thr:.2f}",
         f"- Calibration slope = {slope:.2f}, CITL = {citl:+.2f}, Hosmer–Lemeshow χ²({hl_df}) = {hl_c:.2f}, p = {hl_p:.3f}",
         "", "## Cost-sensitive threshold scenarios",
         "False-positive cost is one unit; false-negative costs are hypothetical.",
         "Cost cutoffs were selected using training OOF predictions.",
         md_table(T["cost_sensitive_thresholds"]),
         "", "## Trust diagnostics"]
    if perm:
        L.append(f"- Label-permutation test: CV-AUC {perm[0]:.3f} vs null {np.mean(perm[1]):.3f}; p = {perm[2]:.4f}")
    if temporal:
        L.append(f"- Temporal validation (train on earliest 80%, test on latest 20%): AUC {temporal['AUC']:.3f} "
                 f"[{temporal['CI_low']:.3f}, {temporal['CI_high']:.3f}]")
    if text_increment:
        L.append(f"- Text sensitivity: ΔAUC (main − alt) = {text_increment['diff']:+.3f}, corrected p = {text_increment['p']:.3f}")
    L += ["", "## Top risk drivers (permutation importance)",
          *[f"{i + 1}. {C.pretty(r.feature)}: ΔAUC = {r.mean:.4f} ± {r.std:.4f}" for i, r in enumerate(imp.head(8).itertuples())]]
    (C.OUT_DIR / "results_summary.md").write_text("\n".join(L), encoding="utf-8")
    log(f"Done. SHAP figure: {'yes' if shap_ok else 'no (pip install shap)'}. Outputs in {C.OUT_DIR}")


if __name__ == "__main__":
    main()
