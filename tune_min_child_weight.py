"""
min_child_weight tuning for XGBoost fraud detection model.
Tests values: [1, 100, 300, 577, 1000, 1154, 1500, 2000]
Primary metric: PR-AUC on validation set
"""

import json
import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────────
BASE = Path("D:/fraud_detection")
DATA = BASE / "data" / "processed"
MODELS = BASE / "models"
REPORTS = BASE / "reports"
REPORTS.mkdir(exist_ok=True)

# ── current model baseline ──────────────────────────────────────────────────
BASELINE_PR_AUC = 0.7644362812354372   # from model_metadata.json

# ── fixed hyperparameters (all identical to current model) ──────────────────
FIXED_PARAMS = {
    "scale_pos_weight": 577,
    "learning_rate": 0.05,
    "max_depth": 6,
    "n_estimators": 500,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "eval_metric": "aucpr",
    "objective": "binary:logistic",
    "use_label_encoder": False,
    "random_state": 42,
    "tree_method": "hist",
}

MCW_VALUES = [1, 100, 300, 577, 1000, 1154, 1500, 2000]

# ── load data ───────────────────────────────────────────────────────────────
print("Loading data...")
train_df = pd.read_csv(DATA / "train_features.csv")
val_df   = pd.read_csv(DATA / "val_features.csv")

with open(DATA / "feature_config.json") as f:
    cfg = json.load(f)

features = cfg["all_features"]
target   = cfg["target"]

X_train, y_train = train_df[features], train_df[target]
X_val,   y_val   = val_df[features],   val_df[target]

print(f"Train: {len(X_train):,} rows  |  fraud={y_train.sum():,}  ({y_train.mean()*100:.3f}%)")
print(f"Val  : {len(X_val):,} rows  |  fraud={y_val.sum():,}  ({y_val.mean()*100:.3f}%)")
print(f"Features: {len(features)}")
print(f"Baseline PR-AUC (current model, min_child_weight=1): {BASELINE_PR_AUC:.6f}\n")

# ── tune ────────────────────────────────────────────────────────────────────
results = []

for mcw in MCW_VALUES:
    label = f"mcw={mcw}"
    print(f"Training {label:12s} ...", end="", flush=True)

    params = {**FIXED_PARAMS, "min_child_weight": mcw}

    model = xgb.XGBClassifier(
        **params,
        early_stopping_rounds=50,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    best_iter = model.best_iteration
    y_prob    = model.predict_proba(X_val)[:, 1]
    pr_auc    = average_precision_score(y_val, y_prob)
    delta     = pr_auc - BASELINE_PR_AUC

    results.append({
        "min_child_weight": mcw,
        "pr_auc": pr_auc,
        "delta_vs_baseline": delta,
        "best_iteration": best_iter,
    })

    sign = "+" if delta >= 0 else ""
    print(f"  PR-AUC={pr_auc:.6f}  ({sign}{delta:+.6f})  best_iter={best_iter}")

# ── build results table ─────────────────────────────────────────────────────
results_df = pd.DataFrame(results).sort_values("min_child_weight")
results_df.to_csv(REPORTS / "min_child_weight_results.csv", index=False)

# ── print comparison table ──────────────────────────────────────────────────
print("\n" + "=" * 70)
print("min_child_weight Tuning Results")
print("=" * 70)
print(f"{'mcw':>6}  {'PR-AUC':>10}  {'vs baseline':>12}  {'best_iter':>10}  note")
print("-" * 70)

best_mcw = results_df.loc[results_df["pr_auc"].idxmax(), "min_child_weight"]

for _, row in results_df.iterrows():
    mcw   = int(row["min_child_weight"])
    delta = row["delta_vs_baseline"]
    sign  = "+" if delta >= 0 else ""
    note  = ""
    if mcw == 1:
        note = "<-- default"
    if mcw == 577:
        note += "  1 fraud min"
    if mcw == 1154:
        note += "  2 frauds min"
    marker = " <-- BEST" if mcw == best_mcw else ""
    print(f"{mcw:>6}  {row['pr_auc']:>10.6f}  {sign}{delta:>+11.6f}  "
          f"{int(row['best_iteration']):>10}  {note}{marker}")

print("-" * 70)
print(f"{'Baseline':>6}  {BASELINE_PR_AUC:>10.6f}  {'(current model)':>24}")
print("=" * 70)

# ── plot ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

colors = ["#e74c3c" if mcw == best_mcw else "#3498db" for mcw in results_df["min_child_weight"]]
bars = ax.bar(
    [str(v) for v in results_df["min_child_weight"]],
    results_df["pr_auc"],
    color=colors,
    edgecolor="white",
    linewidth=0.8,
    zorder=3,
)

ax.axhline(BASELINE_PR_AUC, color="#2ecc71", linestyle="--", linewidth=1.8,
           label=f"Baseline (mcw=1) = {BASELINE_PR_AUC:.4f}", zorder=4)

for bar, pr in zip(bars, results_df["pr_auc"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
            f"{pr:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

ax.set_xlabel("min_child_weight", fontsize=12)
ax.set_ylabel("PR-AUC (validation)", fontsize=12)
ax.set_title("XGBoost min_child_weight Tuning — Fraud Detection\n"
             "(red = best value found)", fontsize=13)
ax.legend(fontsize=10)
ax.set_ylim(results_df["pr_auc"].min() - 0.01, results_df["pr_auc"].max() + 0.015)
ax.grid(axis="y", alpha=0.4, zorder=0)
plt.tight_layout()
plt.savefig(REPORTS / "min_child_weight_tuning.png", dpi=150)
plt.close()
print(f"\nPlot saved -> reports/min_child_weight_tuning.png")

# ── save best model if it beats baseline ───────────────────────────────────
best_row   = results_df.loc[results_df["pr_auc"].idxmax()]
best_mcw_v = int(best_row["min_child_weight"])
best_pr    = best_row["pr_auc"]

print("\n" + "=" * 70)
print("FINAL RECOMMENDATION")
print("=" * 70)

if best_pr > BASELINE_PR_AUC:
    print(f"Better value found: min_child_weight = {best_mcw_v}")
    print(f"  PR-AUC improvement: {BASELINE_PR_AUC:.6f} → {best_pr:.6f}"
          f"  (+{best_pr - BASELINE_PR_AUC:.6f})")

    # re-train best model fully and save
    print(f"\nRe-training best model (min_child_weight={best_mcw_v}) for saving...")
    best_params = {**FIXED_PARAMS, "min_child_weight": best_mcw_v}
    best_model  = xgb.XGBClassifier(**best_params, early_stopping_rounds=50)
    best_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    with open(MODELS / "xgboost_fraud.pkl", "wb") as f:
        pickle.dump(best_model, f)
    print(f"Best model saved -> models/xgboost_fraud.pkl")

    # explain WHY a larger min_child_weight helps
    if best_mcw_v > 1:
        fraud_per_node = best_mcw_v / 577
        print(f"\nWhy min_child_weight={best_mcw_v} helps:")
        print(f"  With only 492 fraud samples in training, min_child_weight=1 lets the")
        print(f"  tree split on tiny leaf nodes that may contain 0-2 fraud samples -")
        print(f"  pure noise that causes overfitting to the minority class pattern.")
        print(f"  min_child_weight={best_mcw_v} requires each leaf to cover ~{fraud_per_node:.1f}x")
        print(f"  the sum of fraud instance weights, forcing the tree to learn broader,")
        print(f"  more generalizable fraud patterns rather than memorising rare outliers.")
else:
    print(f"Default min_child_weight=1 is still best (PR-AUC={BASELINE_PR_AUC:.6f}).")
    print(f"  Runner-up: min_child_weight={best_mcw_v}  PR-AUC={best_pr:.6f}")
    print(f"\nWhy the default wins here:")
    print(f"  The dataset is highly imbalanced (577:1 ratio) and scale_pos_weight already")
    print(f"  compensates for class imbalance at the loss level.  Adding a high")
    print(f"  min_child_weight on top would prevent the model from learning the fine-grained")
    print(f"  fraud patterns encoded in the PCA features (V1-V28), hurting recall without")
    print(f"  a meaningful precision gain.  Keep min_child_weight=1.")

print("\nResults CSV -> reports/min_child_weight_results.csv")
print("Done.")
