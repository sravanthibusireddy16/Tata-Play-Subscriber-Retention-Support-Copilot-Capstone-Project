import os
import pickle

try:
    import joblib
except ImportError:
    joblib = None

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def build_features(sub_path: str, rech_path: str) -> pd.DataFrame:
    """Load cleaned subscribers and recharges, engineer 6m features as of 2026-03-31."""
    subs = pd.read_csv(sub_path)
    rech = pd.read_csv(rech_path)

    # Filter recharges strictly on or before prediction cutoff (2026-03-31)
    cutoff_date = pd.Timestamp("2026-03-31")
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    rech_6m = rech[rech["recharge_date"] <= cutoff_date].copy()

    # Count successful and failed recharges per subscriber
    success_df = rech_6m[rech_6m["status"] == "success"]
    failed_df = rech_6m[rech_6m["status"] == "failed"]

    n_success = (
        success_df.groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
        .reset_index()
    )
    n_failed = (
        failed_df.groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
        .reset_index()
    )

    # Recency in days from 2026-03-31 to most recent successful recharge
    last_success = (
        success_df.groupby("subscriber_id")["recharge_date"]
        .max()
        .reset_index()
    )
    last_success["recency_days"] = (cutoff_date - last_success["recharge_date"]).dt.days
    last_success = last_success[["subscriber_id", "recency_days"]]

    # Merge onto subscribers
    df = (
        subs.merge(n_success, on="subscriber_id", how="left")
        .merge(n_failed, on="subscriber_id", how="left")
        .merge(last_success, on="subscriber_id", how="left")
    )

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    # recency_days remains NaN for the 76 subscribers with 0 successful recharges

    return df


def make_pipeline(classifier, num_cols, cat_cols) -> Pipeline:
    """Create a leak-free preprocessing + classifier pipeline."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])



def main():
    # Update paths if your cleaned Part A files live in data/clean/ instead of data/raw/
    sub_path = "data/clean/subscribers.csv" if os.path.exists("data/clean/subscribers.csv") else "data/raw/subscribers.csv"
    rech_path = "data/clean/recharges.csv" if os.path.exists("data/clean/recharges.csv") else "data/raw/recharges.csv"

    df = build_features(sub_path, rech_path)
    target_col = "churned"

    numeric_features = [
        "tenure_months",
        "age",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "n_success_6m",
        "n_failed_6m",
        "recency_days",
    ]
    categorical_features = [
        "city",
        "plan_id",
        "payment_mode",
        "auto_renew",
    ]
    clean_features = numeric_features + categorical_features

    print(f"Total rows: {len(df)} | Churners: {df[target_col].sum()} ({df[target_col].mean():.2%})")
    print(f"Missing recency_days count: {df['recency_days'].isna().sum()}")

    # Stratified Three-Way Split: 60% Train (1,440) / 20% Val (480) / 20% Test (480)
    train_idx, temp_idx = train_test_split(
        df.index,
        test_size=0.40,
        random_state=42,
        stratify=df[target_col],
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=42,
        stratify=df.loc[temp_idx, target_col],
    )

    X_train, y_train = df.loc[train_idx, clean_features], df.loc[train_idx, target_col]
    X_val, y_val = df.loc[val_idx, clean_features], df.loc[val_idx, target_col]
    X_test, y_test = df.loc[test_idx, clean_features], df.loc[test_idx, target_col]

    print(
        f"Split sizes -> Train: {len(X_train)} ({y_train.sum()} churn), "
        f"Val: {len(X_val)} ({y_val.sum()} churn), "
        f"Test: {len(X_test)} ({y_test.sum()} churn)"
    )

    # --- Task 2(c): Target Leakage Experiment ---
    leaky_num = numeric_features + (["next_cycle_recharge_inr"] if "next_cycle_recharge_inr" in df.columns else [])
    leaky_cat = categorical_features + (["closure_request_logged"] if "closure_request_logged" in df.columns else [])
    leaky_cols = leaky_num + leaky_cat

    if len(leaky_cols) > len(clean_features):
        leaky_rf = make_pipeline(
            RandomForestClassifier(n_estimators=100, random_state=42),
            leaky_num,
            leaky_cat,
        )
        leaky_rf.fit(df.loc[train_idx, leaky_cols], y_train)
        leaky_preds = leaky_rf.predict(df.loc[val_idx, leaky_cols])
        print(
            f"\n[Leakage Audit] Leaky RF Val Accuracy: {accuracy_score(y_val, leaky_preds):.3f} | "
            f"Churn F1: {f1_score(y_val, leaky_preds):.3f}"
        )

    clean_rf_audit = make_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=42),
        numeric_features,
        categorical_features,
    )
    clean_rf_audit.fit(X_train, y_train)
    clean_preds = clean_rf_audit.predict(X_val)
    print(
        f"[Leakage Audit] Clean RF Val Accuracy: {accuracy_score(y_val, clean_preds):.3f} | "
        f"Churn F1: {f1_score(y_val, clean_preds):.3f}"
    )

    # --- Task 3: Model Comparison on Validation Set ---
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    best_name = None
    best_model = None
    best_val_auc = -1.0

    print("\n--- Candidate Validation Performance (Default 0.50 Threshold) ---")
    for name, clf in candidates.items():
        pipe = make_pipeline(clf, numeric_features, categorical_features)
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.50).astype(int)
        val_auc = roc_auc_score(y_val, val_probs)
        val_f1 = f1_score(y_val, val_preds)
        print(f"{name:20s} | ROC-AUC: {val_auc:.4f} | Val F1: {val_f1:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_name = name
            best_model = pipe

    print(f"\nSelected Best Model: {best_name} (Val ROC-AUC: {best_val_auc:.4f})")

    # --- Task 4: Cost-Optimal Threshold Tuning on Validation Set ---
    # Cost matrix: FN (missed churner) = INR 1,200 | FP (needless offer) = INR 300
    fn_cost = 1200
    fp_cost = 300

    val_probs = best_model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.05, 0.90, 171)
    best_cost = float("inf")
    selected_t = 0.50

    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
        total_cost = (fn * fn_cost) + (fp * fp_cost)
        if total_cost < best_cost:
            best_cost = total_cost
            selected_t = float(round(t, 4))

    val_opt_preds = (val_probs >= selected_t).astype(int)
    print(
        f"Cost-Optimal Threshold on Validation: {selected_t:.4f} "
        f"(Val Business Cost: INR {best_cost:,} | Val Churn F1: {f1_score(y_val, val_opt_preds):.4f})"
    )

    # --- Task 5: Save Model, Reload, and Score Held-Out Test Set ---
    os.makedirs("outputs", exist_ok=True)
    model_path = "outputs/churn_model.joblib"
    artifact = {"model": best_model, "threshold": selected_t, "features": clean_features}

    if joblib is not None:
        joblib.dump(artifact, model_path)
        artifact = joblib.load(model_path)
    else:
        with open(model_path, "wb") as model_file:
            pickle.dump(artifact, model_file)
        with open(model_path, "rb") as model_file:
            artifact = pickle.load(model_file)

    reloaded = artifact["model"]
    selected_t = artifact["threshold"]

    out_df = df.loc[
        X_test.index,
        ["subscriber_id", "city", "plan_id", "monthly_recharge_inr", target_col],
    ].copy()
    out_df["churn_prob"] = reloaded.predict_proba(X_test)[:, 1]
    out_df["predicted_churn"] = (out_df["churn_prob"] >= selected_t).astype(int)
    out_df["threshold_used"] = selected_t
    out_df.to_csv("outputs/test_scores.csv", index=False)

    # Final Test Evaluation Summary
    tn, fp, fn, tp = confusion_matrix(y_test, out_df["predicted_churn"]).ravel()
    test_cost = (fn * fn_cost) + (fp * fp_cost)

    print("\n--- Final Held-Out Test Set Evaluation ---")
    print(f"Test ROC-AUC : {roc_auc_score(y_test, out_df['churn_prob']):.4f}")
    print(f"Test F1      : {f1_score(y_test, out_df['predicted_churn']):.4f}")
    print(f"Test Recall  : {recall_score(y_test, out_df['predicted_churn']):.4f}")
    print(f"Test Precision: {precision_score(y_test, out_df['predicted_churn']):.4f}")
    print(f"Confusion Matrix -> TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
    print(f"Test Business Cost: INR {test_cost:,} (vs. Do-Nothing Cost: INR {y_test.sum() * fn_cost:,})")
    print("\nSaved outputs/churn_model.joblib and outputs/test_scores.csv successfully.")

if __name__ == "__main__":
    main()
