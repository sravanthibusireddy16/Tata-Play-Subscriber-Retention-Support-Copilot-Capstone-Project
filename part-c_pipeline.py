import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

# Ensure outputs directory exists
os.makedirs("outputs", exist_ok=True)

# 1. Load datasets
df = pd.read_csv(r"data\raw\subscribers.csv")
test_scores = pd.read_csv(r"outputs\test_scores.csv")

print(f"Loaded subscribers: {df.shape[0]} rows | Loaded test_scores: {test_scores.shape[0]} rows\n")


# TASK 1: Cluster with K-means (K = 2 to 8)
print("=" * 70)
print("TASK 1: K-MEANS CLUSTERING (K = 2 to 8)")
print("=" * 70)

cluster_features = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler_km = StandardScaler()
X_km_scaled = scaler_km.fit_transform(df[cluster_features])

km_results = []
km_models = {}

for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_km_scaled)
    inertia = km.inertia_
    sil = silhouette_score(X_km_scaled, labels)
    km_results.append({"K": k, "Inertia": round(inertia, 1), "Silhouette": round(sil, 3)})
    km_models[k] = km

km_summary_df = pd.DataFrame(km_results)
print(km_summary_df.to_string(index=False))
print()

# TASK 2: Profile, Name, and Assign (Chosen K = 4)

print("=" * 70)
print("TASK 2: PROFILE, NAME & ASSIGN (CHOSEN K = 4)")
print("=" * 70)

CHOSEN_K = 4
best_km = km_models[CHOSEN_K]
df["segment_id"] = best_km.labels_

# Profile segments
profile = (
    df.groupby("segment_id")
    .agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    .reset_index()
)

# Dynamically assign business names based on exact rubric rules:
# - Highest mean monthly recharge -> "Premium"
# - Highest churn rate -> "At-Risk"
# - Remaining two -> "Loyal Casuals" (high tenure, lower usage/spend) and "Growing Regulars" (mid tenure/usage)
premium_id = profile.loc[profile["mean_recharge"].idxmax(), "segment_id"]
at_risk_id = profile.loc[profile["churn_rate"].idxmax(), "segment_id"]

remaining = profile[~profile["segment_id"].isin([premium_id, at_risk_id])].sort_values(
    "mean_tenure", ascending=False
)
loyal_id = remaining.iloc[0]["segment_id"]
regular_id = remaining.iloc[1]["segment_id"]

name_map = {
    premium_id: "Premium",
    at_risk_id: "At-Risk",
    loyal_id: "Loyal Casuals",
    regular_id: "Growing Regulars",
}

action_map = {
    "Premium": "Offer VIP early-access content, loyalty perks, and annual plan lock-in discounts.",
    "At-Risk": "Trigger immediate proactive retention outreach, onboarding tips, and targeted discount vouchers.",
    "Loyal Casuals": "Cross-sell bundled add-ons or weekend binge recommendations to lift weekly engagement.",
    "Growing Regulars": "Promote mid-tier HD/sports upgrades to transition them toward Premium ARPU.",
}

profile["segment_name"] = profile["segment_id"].map(name_map)
profile["recommended_action"] = profile["segment_name"].map(action_map)
print(profile.round({"mean_tenure": 2, "mean_hours": 2, "mean_recharge": 2, "churn_rate": 4}).to_string(index=False))
print()

# Hand assignment vs kmeans.predict for new subscriber:
# tenure = 4 months, hours_watched_per_week = 15, monthly_recharge_inr = 520
new_sub = pd.DataFrame(
    [[4, 15, 520]],
    columns=["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"],
)
new_sub_scaled = scaler_km.transform(new_sub)[0]
print("New Subscriber Raw:", [4, 15, 520])
print("New Subscriber Scaled:", np.round(new_sub_scaled, 4))

centroids = best_km.cluster_centers_
distances = {}
for cid in range(CHOSEN_K):
    dist = np.linalg.norm(new_sub_scaled - centroids[cid])
    distances[cid] = dist
    print(f"  Distance to Cluster {cid} ({name_map[cid]}): {dist:.4f}")

hand_nearest_id = min(distances, key=distances.get)
predict_nearest_id = int(best_km.predict(new_sub_scaled.reshape(1, -1))[0])

print(f"\nHand-computed nearest cluster: {hand_nearest_id} ({name_map[hand_nearest_id]}) at distance {distances[hand_nearest_id]:.4f}")
print(f"kmeans.predict() cluster     : {predict_nearest_id} ({name_map[predict_nearest_id]})")
assert hand_nearest_id == predict_nearest_id, "Mismatch between hand distance and predict!"
print("Confirmed: Hand calculation matches kmeans.predict()!\n")

# Export outputs/segments.csv
df["segment_name"] = df["segment_id"].map(name_map)
segments_out = df[["subscriber_id", "segment_id", "segment_name"]]
segments_out.to_csv("outputs/segments.csv", index=False)
print(f"Saved outputs/segments.csv ({len(segments_out)} rows)\n")

# ==============================================================================
# TASK 3: Collinearity & Spend Model with Ridge and Lasso
# ==============================================================================
print("=" * 70)
print("TASK 3: COLLINEARITY & SPEND MODEL (RIDGE vs LASSO)")
print("=" * 70)

# 3(a) Correlation matrix on full clean dataset
corr_cols = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
corr_mat = df[corr_cols].corr()
print("3(a) Correlation Matrix:")
print(corr_mat.round(3))
print("\nPairs with |r| > 0.90:")
for i in range(len(corr_cols)):
    for j in range(i + 1, len(corr_cols)):
        r_val = corr_mat.iloc[i, j]
        if abs(r_val) > 0.90:
            print(f"  {corr_cols[i]} -- {corr_cols[j]}: {r_val:.3f}")
print()

# 3(b) Regression on active subscribers (churned == 0)
active_df = df[df["churned"] == 0].copy()
reg_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
target_col = "next_cycle_recharge_inr"

X = active_df[reg_features]
y = active_df[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"3(b) Active Subscribers Split -> Train: {len(X_train)} rows | Test: {len(X_test)} rows")

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# 1. Linear Regression
lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
lr_pipe.fit(X_train, y_train)
lr_pred = lr_pipe.predict(X_test)

# 2. Ridge with GridSearchCV
ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge())])
ridge_gs = GridSearchCV(ridge_pipe, {"model__alpha": alphas}, cv=5, scoring="r2")
ridge_gs.fit(X_train, y_train)
best_ridge = ridge_gs.best_estimator_
ridge_pred = best_ridge.predict(X_test)

# 3. Lasso with GridSearchCV
lasso_pipe = Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))])
lasso_gs = GridSearchCV(lasso_pipe, {"model__alpha": alphas}, cv=5, scoring="r2")
lasso_gs.fit(X_train, y_train)
best_lasso = lasso_gs.best_estimator_
lasso_pred = best_lasso.predict(X_test)

reg_summary = pd.DataFrame([
    {
        "Model": "LinearRegression",
        "Best Alpha": "N/A",
        "CV R2": "N/A",
        "Test R2": round(r2_score(y_test, lr_pred), 5),
        "Test MAE": round(mean_absolute_error(y_test, lr_pred), 2),
        "Test RMSE": round(root_mean_squared_error(y_test, lr_pred), 2),
    },
    {
        "Model": "Ridge",
        "Best Alpha": ridge_gs.best_params_["model__alpha"],
        "CV R2": round(ridge_gs.best_score_, 5),
        "Test R2": round(r2_score(y_test, ridge_pred), 5),
        "Test MAE": round(mean_absolute_error(y_test, ridge_pred), 2),
        "Test RMSE": round(root_mean_squared_error(y_test, ridge_pred), 2),
    },
    {
        "Model": "Lasso",
        "Best Alpha": lasso_gs.best_params_["model__alpha"],
        "CV R2": round(lasso_gs.best_score_, 5),
        "Test R2": round(r2_score(y_test, lasso_pred), 5),
        "Test MAE": round(mean_absolute_error(y_test, lasso_pred), 2),
        "Test RMSE": round(root_mean_squared_error(y_test, lasso_pred), 2),
    },
])
print(reg_summary.to_string(index=False))
print()

# 3(c) Lasso coefficients & zeroed features
lasso_coefs = pd.Series(best_lasso.named_steps["model"].coef_, index=reg_features)
print("3(c) Best Lasso Coefficients (Standardised):")
print(lasso_coefs.round(4))
zero_features = lasso_coefs[lasso_coefs == 0].index.tolist()
print(f"Features shrunk to EXACTLY zero: {zero_features}\n")

# 3(d) Stability experiment across 5 subsamples (80% of X_train)
lr_hours_coefs = []
ridge30_hours_coefs = []
hours_idx = reg_features.index("hours_watched_per_week")

for k in range(5):
    X_sub = X_train.sample(frac=0.8, random_state=k)
    y_sub = y_train.loc[X_sub.index]

    pipe_lr_sub = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    pipe_lr_sub.fit(X_sub, y_sub)
    lr_hours_coefs.append(pipe_lr_sub.named_steps["model"].coef_[hours_idx])

    pipe_r30_sub = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))])
    pipe_r30_sub.fit(X_sub, y_sub)
    ridge30_hours_coefs.append(pipe_r30_sub.named_steps["model"].coef_[hours_idx])

print("3(d) Stability Experiment (hours_watched_per_week coefficient across 5 subsamples):")
print("  LinearRegression coefs:", [round(c, 4) for c in lr_hours_coefs])
print("  Ridge(alpha=30) coefs :", [round(c, 4) for c in ridge30_hours_coefs])
print(f"  Pop Std (ddof=0) -> LinearRegression: {np.std(lr_hours_coefs, ddof=0):.4f} | Ridge(30): {np.std(ridge30_hours_coefs, ddof=0):.4f}")
print("  LinearRegression coefs:", [round(c, 4) for c in lr_hours_coefs])
print("  Ridge(alpha=30) coefs :", [round(c, 4) for c in ridge30_hours_coefs])
print(f"  Pop Std (ddof=0) -> LinearRegression: {np.std(lr_hours_coefs, ddof=0):.4f} | Ridge(30): {np.std(ridge30_hours_coefs, ddof=0):.4f}")
print(f"  Sam Std (ddof=1) -> LinearRegression: {np.std(lr_hours_coefs, ddof=1):.4f} | Ridge(30): {np.std(ridge30_hours_coefs, ddof=1):.4f}\n")

# TASK 4: Revenue at Risk (480 Test Subscribers from Part B)

print("=" * 70)
print("TASK 4: REVENUE AT RISK & RETENTION PRIORITY LIST")
print("=" * 70)

# Merge test_scores with full subscriber features and segment_name
test_scores = pd.read_csv("outputs/test_scores.csv")
# Example: if the column in test_scores.csv is named 'churn_prob'
test_scores = test_scores.rename(columns={"churn_prob": "churn_probability"})

test_merged = test_scores[["subscriber_id", "churn_probability"]].merge(
df, on="subscriber_id", how="left"
)

#Predict next-cycle recharge for ALL 480 test subscribers using best Ridge pipeline

test_merged["predicted_next_recharge_inr"] = best_ridge.predict(test_merged[reg_features])
test_merged["revenue_at_risk_inr"] = (
test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"]
)

# Top 15 highest revenue at risk

top15 = (
test_merged.sort_values("revenue_at_risk_inr", ascending=False)
.head(15)
[
[
"subscriber_id",
"churn_probability",
"predicted_next_recharge_inr",
"revenue_at_risk_inr",
"segment_name",
"churned",
]
]
.copy()
)
top15.to_csv("outputs/retention_priority.csv", index=False)
total_rar = top15["revenue_at_risk_inr"].sum()
actual_churned_count = int(top15["churned"].sum())
print(top15.round({"churn_probability": 4, "predicted_next_recharge_inr": 2, "revenue_at_risk_inr": 2}).to_string(index=False))
print(f"\nSaved outputs/retention_priority.csv ({len(top15)} rows)")
print(f"Total Revenue at Risk (Top 15): INR {total_rar:,.2f}")
print(f"Actual Churned in Top 15      : {actual_churned_count} / 15 ({actual_churned_count/15:.1%})")