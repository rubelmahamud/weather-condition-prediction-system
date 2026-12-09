"""
Weather Condition Prediction System (Rain / No Rain) using a Decision Tree.

Course : Artificial Intelligence and Neural Network Lab
Dataset: Weather Data Bangladesh (Kaggle)
         https://www.kaggle.com/datasets/apurboshahidshawon/weatherdatabangladesh

Run:
    python weather_decision_tree.py

Outputs:
    figures/    all graphs (PNG) used in the report
    models/     trained model (weather_dt_model.joblib)
    results/    metrics.json, classification_report.txt, dataset_sample.csv ...
"""

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# ----------------------------------------------------------------------------
# 0. Configuration
# ----------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data_raw", "Weather_Data.csv")
FIG_DIR = os.path.join(BASE, "figures")
MODEL_DIR = os.path.join(BASE, "models")
RES_DIR = os.path.join(BASE, "results")
for d in (FIG_DIR, MODEL_DIR, RES_DIR):
    os.makedirs(d, exist_ok=True)

RANDOM_STATE = 42
TARGET = "RainToday"

# Input features: temperature, humidity, wind speed and atmospheric pressure
FEATURES = [
    "MinTemp", "MaxTemp", "Temp9am", "Temp3pm",          # temperature (°C)
    "Humidity9am", "Humidity3pm",                        # humidity (%)
    "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",     # wind speed (km/h)
    "Pressure9am", "Pressure3pm",                        # pressure (hPa)
]

sns.set_theme(style="whitegrid", context="notebook")
results = {}


def save_fig(name):
    path = os.path.join(FIG_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  saved figure -> figures/{name}")


# ----------------------------------------------------------------------------
# 1. Load dataset
# ----------------------------------------------------------------------------
print("\n[1] Loading dataset")
df = pd.read_csv(DATA_PATH)
print("  shape:", df.shape)
print(df.head())
results["raw_shape"] = list(df.shape)
results["columns"] = list(df.columns)
df.head(10).to_csv(os.path.join(RES_DIR, "dataset_sample.csv"), index=False)

# Data types and summary
info = pd.DataFrame({"dtype": df.dtypes.astype(str),
                     "non_null": df.notna().sum(),
                     "missing": df.isna().sum()})
info.to_csv(os.path.join(RES_DIR, "column_info.csv"))
df.describe().T.round(2).to_csv(os.path.join(RES_DIR, "describe.csv"))

# ----------------------------------------------------------------------------
# 2. Data preprocessing
# ----------------------------------------------------------------------------
print("\n[2] Preprocessing")

# 2.1 Missing values
missing_before = df.isna().sum()
results["missing_before"] = {k: int(v) for k, v in missing_before.items() if v > 0}
results["missing_total_before"] = int(missing_before.sum())
num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in df.columns if c not in num_cols]
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].mode()[0])
results["missing_total_after"] = int(df.isna().sum().sum())
print("  missing values before:", results["missing_total_before"],
      "after:", results["missing_total_after"])

# 2.2 Duplicates
dup = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
results["duplicates_removed"] = dup
print("  duplicate rows removed:", dup)

# 2.3 Encoding categorical variables
df[TARGET] = df[TARGET].astype(str).str.strip().map({"Yes": 1, "No": 0})
df = df.dropna(subset=[TARGET])
df[TARGET] = df[TARGET].astype(int)
df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%y", errors="coerce")
df["Month"] = df["Date"].dt.month
# wind directions (used only for EDA, not as model input)
wind_dir_cols = [c for c in ["WindGustDir", "WindDir9am", "WindDir3pm"] if c in df.columns]
for c in wind_dir_cols:
    df[c + "_code"] = df[c].astype("category").cat.codes

results["clean_shape"] = list(df.shape)
counts = df[TARGET].value_counts().sort_index()
results["class_counts"] = {"No Rain (0)": int(counts.get(0, 0)),
                           "Rain (1)": int(counts.get(1, 0))}
print("  class counts:", results["class_counts"])

# 2.4 Feature scaling: NOT required for Decision Trees (split thresholds are
# scale-invariant), so the raw units are kept. This also keeps the tree rules
# readable in real units (°C, %, km/h, hPa).

# ----------------------------------------------------------------------------
# 3. Exploratory Data Analysis (EDA)
# ----------------------------------------------------------------------------
print("\n[3] EDA graphs")
label_map = {0: "No Rain", 1: "Rain"}
palette = {"No Rain": "#F2A541", "Rain": "#2F6DB5"}
df["Condition"] = df[TARGET].map(label_map)

# Fig 1: class distribution
plt.figure(figsize=(6, 4))
ax = sns.countplot(x="Condition", data=df, order=["No Rain", "Rain"], hue="Condition",
                   palette=palette, legend=False)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())}\n({p.get_height() / len(df):.1%})",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=10)
ax.set_title("Distribution of Target Variable (RainToday)")
ax.set_xlabel("Weather condition"); ax.set_ylabel("Number of days")
ax.set_ylim(0, counts.max() * 1.2)
save_fig("fig01_class_distribution.png")

# Fig 2: correlation heatmap
plt.figure(figsize=(10, 8))
corr = df[FEATURES + [TARGET]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, cbar_kws={"shrink": .8}, annot_kws={"size": 7})
plt.title("Correlation Heatmap of Input Features and Target")
save_fig("fig02_correlation_heatmap.png")
results["corr_with_target"] = corr[TARGET].drop(TARGET).round(3).sort_values(
    ascending=False).to_dict()

# Fig 3: feature distributions by class (histograms)
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.ravel(), ["Humidity3pm", "Pressure3pm", "Temp3pm", "WindGustSpeed"]):
    sns.histplot(data=df, x=col, hue="Condition", kde=True, ax=ax,
                 palette=palette, stat="density", common_norm=False, alpha=.45)
    ax.set_title(col)
fig.suptitle("Distribution of Key Features for Rain vs No Rain Days", y=1.01)
save_fig("fig03_feature_distributions.png")

# Fig 4: boxplots
fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
for ax, col in zip(axes, ["Humidity9am", "Humidity3pm", "Pressure9am", "MaxTemp"]):
    sns.boxplot(data=df, x="Condition", y=col, order=["No Rain", "Rain"], hue="Condition",
                palette=palette, legend=False, ax=ax)
    ax.set_title(col); ax.set_xlabel("")
fig.suptitle("Boxplots of Features by Weather Condition", y=1.02)
save_fig("fig04_boxplots.png")

# Fig 5: monthly rain probability
if df["Month"].notna().any():
    monthly = df.groupby("Month")[TARGET].mean().reindex(range(1, 13))
    plt.figure(figsize=(9, 4))
    sns.barplot(x=monthly.index, y=monthly.values * 100, color="#2F6DB5")
    plt.title("Percentage of Rainy Days per Month")
    plt.xlabel("Month"); plt.ylabel("Rainy days (%)")
    plt.xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    save_fig("fig05_monthly_rain.png")
    results["monthly_rain_pct"] = (monthly * 100).round(1).to_dict()

# Fig 6: scatter humidity vs pressure
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Humidity3pm", y="Pressure3pm", hue="Condition",
                palette=palette, alpha=.6, s=18)
plt.title("Humidity (3pm) vs Pressure (3pm)")
save_fig("fig06_humidity_vs_pressure.png")

# ----------------------------------------------------------------------------
# 4. Feature selection and train / test split
# ----------------------------------------------------------------------------
print("\n[4] Train / test split")
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
results["train_size"] = int(len(X_train))
results["test_size"] = int(len(X_test))
results["train_class_counts"] = {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()}
results["test_class_counts"] = {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()}
print(f"  train: {len(X_train)}  test: {len(X_test)}")


def evaluate(model, name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    m = {
        "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "depth": int(model.get_depth()),
        "leaves": int(model.get_n_leaves()),
    }
    m = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in m.items()}
    print(f"  {name}: {m}")
    return m, y_pred, y_prob


# ----------------------------------------------------------------------------
# 5. Model 1 - baseline Decision Tree (default parameters)
# ----------------------------------------------------------------------------
print("\n[5] Baseline Decision Tree")
baseline = DecisionTreeClassifier(random_state=RANDOM_STATE)
baseline.fit(X_train, y_train)
results["baseline"], _, _ = evaluate(baseline, "baseline")

# ----------------------------------------------------------------------------
# 6. Model 2 - tuned Decision Tree (GridSearchCV, 5-fold, F1 score)
# ----------------------------------------------------------------------------
print("\n[6] Hyper-parameter tuning (GridSearchCV)")
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [3, 4, 5, 6, 7, 8, 10, 12],
    "min_samples_split": [2, 10, 20, 40],
    "min_samples_leaf": [1, 5, 10, 20],
    "class_weight": [None, "balanced"],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(DecisionTreeClassifier(random_state=RANDOM_STATE), param_grid,
                    scoring="f1", cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)
model = grid.best_estimator_
results["best_params"] = grid.best_params_
results["best_cv_f1"] = round(float(grid.best_score_), 4)
results["grid_size"] = int(len(grid.cv_results_["params"]))
print("  best params:", grid.best_params_, " CV F1:", results["best_cv_f1"])

results["tuned"], y_pred, y_prob = evaluate(model, "tuned")
report_txt = classification_report(y_test, y_pred, target_names=["No Rain", "Rain"], digits=4)
print(report_txt)
with open(os.path.join(RES_DIR, "classification_report.txt"), "w") as f:
    f.write(report_txt)
results["classification_report"] = classification_report(
    y_test, y_pred, target_names=["No Rain", "Rain"], output_dict=True)
cm = confusion_matrix(y_test, y_pred)
results["confusion_matrix"] = cm.tolist()

# ----------------------------------------------------------------------------
# 7. Result visualisation
# ----------------------------------------------------------------------------
print("\n[7] Result graphs")

# Fig 7: confusion matrix
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ConfusionMatrixDisplay(cm, display_labels=["No Rain", "Rain"]).plot(
    ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Confusion Matrix (Tuned Decision Tree)")
save_fig("fig07_confusion_matrix.png")

# Fig 8: feature importance
imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
results["feature_importance"] = imp.sort_values(ascending=False).round(4).to_dict()
plt.figure(figsize=(8, 5))
imp.plot(kind="barh", color="#2F6DB5")
plt.title("Feature Importance (Decision Tree)")
plt.xlabel("Importance (Gini / entropy reduction)")
save_fig("fig08_feature_importance.png")

# Fig 9: ROC curve
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name="Decision Tree")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
ax.legend(loc="lower right")
ax.set_title("ROC Curve")
save_fig("fig09_roc_curve.png")

# Fig 10: depth vs accuracy (overfitting analysis)
depths = list(range(1, 21))
tr_acc, te_acc, te_f1 = [], [], []
for d in depths:
    m_ = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE).fit(X_train, y_train)
    tr_acc.append(accuracy_score(y_train, m_.predict(X_train)))
    te_acc.append(accuracy_score(y_test, m_.predict(X_test)))
    te_f1.append(f1_score(y_test, m_.predict(X_test)))
results["depth_curve"] = {"depth": depths,
                          "train_acc": [round(v, 4) for v in tr_acc],
                          "test_acc": [round(v, 4) for v in te_acc],
                          "test_f1": [round(v, 4) for v in te_f1]}
plt.figure(figsize=(8, 4.5))
plt.plot(depths, tr_acc, "o-", label="Training accuracy")
plt.plot(depths, te_acc, "s-", label="Testing accuracy")
plt.plot(depths, te_f1, "^-", label="Testing F1-score")
plt.xlabel("Maximum depth of tree"); plt.ylabel("Score")
plt.title("Effect of Tree Depth (Overfitting Analysis)")
plt.xticks(depths); plt.legend()
save_fig("fig10_depth_vs_accuracy.png")

# Fig 11: the tree itself (top levels)
plt.figure(figsize=(22, 10))
plot_tree(model, feature_names=FEATURES, class_names=["No Rain", "Rain"],
          filled=True, rounded=True, max_depth=3, fontsize=9, impurity=True,
          proportion=False)
plt.title("Trained Decision Tree (first 3 levels)")
save_fig("fig11_decision_tree.png")

# Fig 12: baseline vs tuned comparison
comp = pd.DataFrame({
    "Baseline (default)": [results["baseline"][k] for k in ["accuracy", "precision", "recall", "f1"]],
    "Tuned (GridSearchCV)": [results["tuned"][k] for k in ["accuracy", "precision", "recall", "f1"]],
}, index=["Accuracy", "Precision", "Recall", "F1-score"])
ax = comp.plot(kind="bar", figsize=(8, 4.5), color=["#BBBBBB", "#2F6DB5"], rot=0)
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=8)
ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.set_title("Baseline vs Tuned Decision Tree")
save_fig("fig12_model_comparison.png")

# Tree rules as text (appendix)
with open(os.path.join(RES_DIR, "tree_rules.txt"), "w") as f:
    f.write(export_text(model, feature_names=FEATURES, max_depth=4))

# Actual vs predicted sample
sample = X_test.copy()
sample["Actual"] = y_test.map(label_map)
sample["Predicted"] = pd.Series(y_pred, index=X_test.index).map(label_map)
sample["Rain_Probability"] = np.round(y_prob, 3)
sample.head(10).to_csv(os.path.join(RES_DIR, "actual_vs_predicted_sample.csv"), index=False)

# ----------------------------------------------------------------------------
# 8. Save model and results
# ----------------------------------------------------------------------------
joblib.dump({"model": model, "features": FEATURES,
             "feature_ranges": X.describe().T[["min", "max", "50%"]].to_dict("index")},
            os.path.join(MODEL_DIR, "weather_dt_model.joblib"))
with open(os.path.join(RES_DIR, "metrics.json"), "w") as f:
    json.dump(results, f, indent=2, default=str)
print("\nDone. Model saved to models/weather_dt_model.joblib")
