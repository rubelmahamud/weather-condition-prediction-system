"""Draws the system workflow diagram used in Chapter 3 (figures/fig00_workflow.png)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE = os.path.dirname(os.path.abspath(__file__))
steps = [
    ("Dataset collection", "Weather_Data.csv from Kaggle\n3,271 rows x 21 columns"),
    ("Data preprocessing", "missing values, duplicates,\nencoding (Yes/No -> 1/0)"),
    ("Exploratory data analysis", "distributions, correlation,\nmonthly pattern"),
    ("Feature selection", "11 features: temperature, humidity,\nwind speed, pressure"),
    ("Train / test split", "80% training, 20% testing\n(stratified)"),
    ("Decision Tree training", "baseline model + GridSearchCV\n(5-fold, F1 score)"),
    ("Testing and evaluation", "accuracy, precision, recall,\nF1-score, confusion matrix"),
    ("Visualization and UI", "result graphs + Streamlit app\nRain / No Rain prediction"),
]
fig, ax = plt.subplots(figsize=(7.5, 11))
ax.set_xlim(0, 10); ax.set_ylim(0, len(steps) * 1.35 + 0.3); ax.axis("off")
for i, (title, sub) in enumerate(steps):
    y = (len(steps) - 1 - i) * 1.35 + 0.4
    color = "#2F6DB5" if i in (0, 5, 7) else "#5B8FD1"
    ax.add_patch(FancyBboxPatch((1.2, y), 7.6, 0.95, boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc=color, ec="#1D4E8C", lw=1.5))
    ax.text(5, y + 0.66, f"{i + 1}. {title}", ha="center", va="center",
            color="white", fontsize=12.5, fontweight="bold")
    ax.text(5, y + 0.29, sub, ha="center", va="center", color="white", fontsize=9.5)
    if i < len(steps) - 1:
        ax.annotate("", xy=(5, y - 0.36), xytext=(5, y - 0.02),
                    arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.8))
ax.set_title("Workflow of the Weather Condition Prediction System", fontsize=13, fontweight="bold")
os.makedirs(os.path.join(BASE, "figures"), exist_ok=True)
plt.savefig(os.path.join(BASE, "figures", "fig00_workflow.png"), dpi=200, bbox_inches="tight")
print("saved figures/fig00_workflow.png")
