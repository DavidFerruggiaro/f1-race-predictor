# f1_modeling_advanced.py
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score, roc_auc_score, average_precision_score,
    brier_score_loss, confusion_matrix
)
from sklearn.calibration import CalibratedClassifierCV
import joblib
import matplotlib.pyplot as plt


print("🤖 F1 ADVANCED MACHINE LEARNING MODELS (Calibrated + OOF)")
print("=" * 60)


# -----------------------------
# Data loading & feature list
# -----------------------------
def load_and_prepare_data(path="f1_features_2019_2025.csv"):
    df = pd.read_csv(path)
    print(f"📊 Dataset loaded: {df.shape}")
    print(f"📅 Years: {df['Year'].min()} - {df['Year'].max()}")
    print(f"🏎️ Drivers: {df['FullName'].nunique()}")
    print(f"🏁 Races: {len(df.groupby(['Year','Round']))}")
    df = df.sort_values(["Year","Round","FullName"]).reset_index(drop=True)
    return df


def get_feature_columns(df: pd.DataFrame):
    exclude_cols = {
        "Year","Round","RaceName","FullName","TeamName",
        "Points","Podium","Win","DNF","Position",
        "y_position","y_win","y_podium","y_points_scored","y_top10","y_dnf",
    }
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    print(f"🎯 Feature columns identified: {len(feature_cols)}")
    print(f"  • Driver features: {sum(c.startswith('drv_') for c in feature_cols)}")
    print(f"  • Team features:   {sum(c.startswith('team_') for c in feature_cols)}")
    print(f"  • Track features:  {sum(c.startswith('trk_') for c in feature_cols)}")
    print(f"  • Context feats:   {sum(c.startswith(('era_','season_','championship_')) for c in feature_cols)}")
    return feature_cols


# -----------------------------------------
# Race-aware Time Series CV (no leakage)
# -----------------------------------------
def create_race_time_splits(df: pd.DataFrame, n_splits=5):
    race_ids = df.groupby(["Year","Round"], sort=False).ngroup().to_numpy()
    unique_races = np.unique(race_ids)

    base = TimeSeriesSplit(n_splits=n_splits)
    splits = []
    for train_u, test_u in base.split(unique_races):
        train_r = set(unique_races[train_u])
        test_r  = set(unique_races[test_u])
        train_idx = np.where(np.isin(race_ids, list(train_r)))[0]
        test_idx  = np.where(np.isin(race_ids, list(test_r)))[0]
        splits.append((train_idx, test_idx))
    print(f"⏰ Created {n_splits} race-grouped time-series splits")
    return splits


# -----------------------------
# Helpers: metrics & OOF loop
# -----------------------------
def metrics_from_probs(y_true, p_hat, threshold=0.5):
    y_pred = (p_hat >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    # Some folds can be degenerate; guard AUCs
    try:
        roc = roc_auc_score(y_true, p_hat)
    except Exception:
        roc = np.nan
    try:
        prauc = average_precision_score(y_true, p_hat)
    except Exception:
        prauc = np.nan
    try:
        brier = brier_score_loss(y_true, p_hat)
    except Exception:
        brier = np.nan
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return dict(acc=acc, roc_auc=roc, pr_auc=prauc, brier=brier, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def train_oof_calibrated(
    base_estimator,
    X, y, ids_df, cv_splits,
    method="isotonic",
    inner_cv=3,
    label_name="Win"
):
    """
    For each fold:
      - fit base on train
      - calibrate via CalibratedClassifierCV(base, method, cv=inner_cv)
      - predict_proba on test (OOF)
    Returns: calibrated_final_model (fit on ALL data with cv=5), metrics dict, oof DataFrame
    """
    oof_rows = []
    fold_metrics = []

    for fold, (tr, te) in enumerate(cv_splits, start=1):
        X_tr, y_tr = X[tr], y[tr]
        X_te, y_te = X[te], y[te]

        base = clone(base_estimator)
        cal = CalibratedClassifierCV(base, method=method, cv=inner_cv)
        cal.fit(X_tr, y_tr)
        p = cal.predict_proba(X_te)[:, 1]

        m = metrics_from_probs(y_te, p, threshold=0.5)
        fold_metrics.append(m)
        # collect OOF with identifiers
        ids_te = ids_df.iloc[te].copy()
        ids_te[f"p_{label_name.lower()}"] = p
        ids_te[f"y_{label_name.lower()}"] = y_te
        oof_rows.append(ids_te)

        print(f"  Fold {fold}: acc={m['acc']:.3f}  roc={m['roc_auc']:.3f}  prAUC={m['pr_auc']:.3f}  brier={m['brier']:.4f}")

    oof_df = pd.concat(oof_rows, ignore_index=True)
    # aggregate metrics
    metrics = {
        "acc_mean": np.nanmean([m["acc"] for m in fold_metrics]),
        "acc_std":  np.nanstd([m["acc"] for m in fold_metrics]),
        "roc_auc_mean": np.nanmean([m["roc_auc"] for m in fold_metrics]),
        "pr_auc_mean":  np.nanmean([m["pr_auc"] for m in fold_metrics]),
        "brier_mean":   np.nanmean([m["brier"] for m in fold_metrics]),
        "confusion_sum": dict(
            tn=int(sum(m["tn"] for m in fold_metrics)),
            fp=int(sum(m["fp"] for m in fold_metrics)),
            fn=int(sum(m["fn"] for m in fold_metrics)),
            tp=int(sum(m["tp"] for m in fold_metrics)),
        ),
    }

    # final calibrated model on ALL data using cv=5 for calibration
    final_cal = CalibratedClassifierCV(clone(base_estimator), method=method, cv=5)
    final_cal.fit(X, y)

    return final_cal, metrics, oof_df


# -----------------------------
# Regression training
# -----------------------------
def train_regression_model(X, y, cv_splits):
    model = RandomForestRegressor(
        n_estimators=100, max_depth=15, min_samples_split=5,
        random_state=42, n_jobs=-1
    )
    maes = []
    for (tr, te) in cv_splits:
        m = clone(model)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        maes.append(np.abs(pred - y[te]).mean())
    mae_mean, mae_std = float(np.mean(maes)), float(np.std(maes))
    model.fit(X, y)
    print(f"\n🎯 Position Regression:")
    print("-" * 30)
    print(f"Cross-val MAE: {mae_mean:.2f} ± {mae_std:.2f} positions")
    return model, mae_mean, mae_std


# -----------------------------
# Visualization
# -----------------------------
def create_model_comparison_viz(results_dict, feature_columns, df, save_path="f1_model_comparison.png"):
    plt.figure(figsize=(15, 10))

    # Plot 1: Model comparison by target (accuracy)
    plt.subplot(2, 3, 1)
    targets = ["Win","Podium","Top10"]
    accs = [results_dict[t]["metrics"]["acc_mean"] for t in targets]
    x = np.arange(len(targets))
    plt.bar(x, accs, width=0.5, alpha=0.85)
    plt.ylim(0, 1.0)
    plt.xticks(x, targets); plt.ylabel("CV Accuracy")
    plt.title("Model Performance by Target (OOF, Calibrated)")
    plt.grid(True, alpha=0.3)

    # Plot 2: Top features for Win (from base RF importance saved earlier)
    plt.subplot(2, 3, 2)
    imp_path = "results/f1_feature_importance.csv"
    if os.path.exists(imp_path):
        imp = pd.read_csv(imp_path).sort_values("importance", ascending=False).head(10)
        plt.barh(range(len(imp)), imp["importance"])
        plt.yticks(range(len(imp)), [f[:24] for f in imp["feature"]])
        plt.xlabel("Importance"); plt.title("Top 10 Features (Win RF)")
        plt.gca().invert_yaxis()

    # Plot 3: PR-AUC by target
    plt.subplot(2, 3, 3)
    pr_aucs = [results_dict[t]["metrics"]["pr_auc_mean"] for t in targets]
    plt.bar(x, pr_aucs, width=0.5, alpha=0.85)
    plt.ylim(0, 1.0)
    plt.xticks(x, targets); plt.ylabel("PR-AUC")
    plt.title("Precision-Recall AUC (OOF, Calibrated)")
    plt.grid(True, alpha=0.3)

    # Plot 4: Summary
    plt.subplot(2, 3, 4); plt.axis("off")
    summary_text = (
        "MODEL PERFORMANCE SUMMARY (OOF Calibrated)\n\n"
        f"- Races: {len(df.groupby(['Year','Round']))}\n"
        f"- Results: {len(df):,}\n"
        f"- Features: {len(feature_columns)}\n"
        f"- CV: Race-grouped Time Series (5 folds)\n"
        f"- Metrics: Accuracy, PR-AUC, ROC-AUC, Brier\n"
    )
    plt.text(0.05, 0.95, summary_text, fontsize=10, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"📊 Model comparison visualization saved to: {save_path}")


# -----------------------------
# Main run
# -----------------------------
if __name__ == "__main__":
    # Load & columns
    df = load_and_prepare_data("f1_features_2019_2025.csv")
    feature_columns = get_feature_columns(df)

    # X/y and identifiers for OOF joins
    X = df[feature_columns].fillna(0).to_numpy(dtype=float)
    ids_df = df[["Year","Round","RaceName","FullName","TeamName"]].copy()

    y_win     = df["y_win"].fillna(0).astype(int).to_numpy()
    y_podium  = df["y_podium"].fillna(0).astype(int).to_numpy()
    y_top10   = df["y_top10"].fillna(0).astype(int).to_numpy()
    y_position= df["y_position"].fillna(23).to_numpy()  # DNF backstop: grid size + 1

    print(f"\n📊 MODELING DATASET PREPARED:")
    print(f"• Features shape: {X.shape}")
    print(f"• Target distributions:  Win={y_win.mean():.3f}  Podium={y_podium.mean():.3f}  Top10={y_top10.mean():.3f}")

    # CV
    cv_splits = create_race_time_splits(df, n_splits=5)

    # Output dirs
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # -----------------------------
    # Train base models once for feature importance (RF on Win)
    # -----------------------------
    rf_base = RandomForestClassifier(
        n_estimators=100, max_depth=15, min_samples_split=5,
        random_state=42, n_jobs=-1, class_weight="balanced_subsample"
    )
    rf_base.fit(X, y_win)
    if hasattr(rf_base, "feature_importances_"):
        pd.DataFrame({
            "feature": feature_columns,
            "importance": rf_base.feature_importances_
        }).sort_values("importance", ascending=False).to_csv("results/f1_feature_importance.csv", index=False)
        print("💾 Base RF feature importance saved to /results")

    # -----------------------------
    # Best classifiers (per your earlier results):
    #   - Win: RF
    #   - Podium: RF
    #   - Top10: Logistic Regression
    # -----------------------------
    rf_cls = RandomForestClassifier(
        n_estimators=100, max_depth=15, min_samples_split=5,
        random_state=42, n_jobs=-1, class_weight="balanced_subsample"
    )
    lr_cls = LogisticRegression(random_state=42, max_iter=1000, C=1.0, class_weight="balanced")

    results_summary = {}

    print("\n🎯 WIN (calibrated)")
    win_cal_model, win_metrics, oof_win = train_oof_calibrated(
        rf_cls, X, y_win, ids_df, cv_splits, method="isotonic", inner_cv=3, label_name="Win"
    )
    results_summary["Win"] = {"model": win_cal_model, "metrics": win_metrics}
    joblib.dump(win_cal_model, "models/f1_win_predictor_cal.pkl")
    print("💾 Saved models/f1_win_predictor_cal.pkl")

    print("\n🎯 PODIUM (calibrated)")
    pod_cal_model, pod_metrics, oof_pod = train_oof_calibrated(
        rf_cls, X, y_podium, ids_df, cv_splits, method="isotonic", inner_cv=3, label_name="Podium"
    )
    results_summary["Podium"] = {"model": pod_cal_model, "metrics": pod_metrics}
    joblib.dump(pod_cal_model, "models/f1_podium_predictor_cal.pkl")
    print("💾 Saved models/f1_podium_predictor_cal.pkl")

    print("\n🎯 TOP-10 (calibrated)")
    top10_cal_model, top10_metrics, oof_top = train_oof_calibrated(
        lr_cls, X, y_top10, ids_df, cv_splits, method="isotonic", inner_cv=3, label_name="Top10"
    )
    results_summary["Top10"] = {"model": top10_cal_model, "metrics": top10_metrics}
    joblib.dump(top10_cal_model, "models/f1_top10_predictor_cal.pkl")
    print("💾 Saved models/f1_top10_predictor_cal.pkl")

    # Regression (position)
    position_model, mae_mean, mae_std = train_regression_model(X, y_position, cv_splits)
    joblib.dump(position_model, "models/f1_position_predictor.pkl")
    print("💾 Saved models/f1_position_predictor.pkl")

    # -----------------------------
    # OOF predictions & metrics report
    # -----------------------------
    oof = ids_df.copy()
    oof = oof.merge(oof_win[["Year","Round","FullName","p_win","y_win"]],   on=["Year","Round","FullName"], how="left")
    oof = oof.merge(oof_pod[["Year","Round","FullName","p_podium","y_podium"]], on=["Year","Round","FullName"], how="left")
    oof = oof.merge(oof_top[["Year","Round","FullName","p_top10","y_top10"]], on=["Year","Round","FullName"], how="left")
    oof_path = "results/oof_predictions.csv"
    oof.to_csv(oof_path, index=False)
    print(f"💾 OOF predictions saved -> {oof_path}")

    md_lines = []
    def block(name, m):
        md_lines.extend([
            f"### {name}",
            f"- Accuracy (OOF): **{m['acc_mean']:.3f}**",
            f"- PR-AUC (OOF): **{m['pr_auc_mean']:.3f}**",
            f"- ROC-AUC (OOF): **{m['roc_auc_mean']:.3f}**",
            f"- Brier (OOF): **{m['brier_mean']:.4f}**",
            f"- Confusion (sum over folds): TN={m['confusion_sum']['tn']} FP={m['confusion_sum']['fp']} FN={m['confusion_sum']['fn']} TP={m['confusion_sum']['tp']}",
            ""
        ])

    md_lines.append("# Metrics Report (OOF, Calibrated)\n")
    block("Win", win_metrics)
    block("Podium", pod_metrics)
    block("Top-10", top10_metrics)
    md_lines.extend([
        "### Position Regression",
        f"- MAE (OOF): **{mae_mean:.2f} ± {mae_std:.2f}** positions",
        ""
    ])
    with open("results/metrics_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print("💾 results/metrics_report.md written")

    # Visualization (uses accuracy + PR-AUC bars + top features)
    create_model_comparison_viz(results_summary, feature_columns, df)

    print("\n" + "="*60)
    print("🎉 F1 MODELS (CALIBRATED) COMPLETE!")
    print("="*60)
    print(f"📊 FINAL (OOF means):")
    print(f"• Win:    acc={win_metrics['acc_mean']:.3f}  prAUC={win_metrics['pr_auc_mean']:.3f}  rocAUC={win_metrics['roc_auc_mean']:.3f}  brier={win_metrics['brier_mean']:.4f}")
    print(f"• Podium: acc={pod_metrics['acc_mean']:.3f}  prAUC={pod_metrics['pr_auc_mean']:.3f}  rocAUC={pod_metrics['roc_auc_mean']:.3f}  brier={pod_metrics['brier_mean']:.4f}")
    print(f"• Top10:  acc={top10_metrics['acc_mean']:.3f} prAUC={top10_metrics['pr_auc_mean']:.3f} rocAUC={top10_metrics['roc_auc_mean']:.3f} brier={top10_metrics['brier_mean']:.4f}")
    print(f"• Position MAE: {mae_mean:.2f} ± {mae_std:.2f}")
    print("\n🎯 Calibrated models saved with *_cal.pkl")
