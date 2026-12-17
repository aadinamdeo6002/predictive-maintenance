"""Two figures for the README: warning timelines for test engines, and top features."""
import json

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")
BLUE, TEXT, MUTED, GRID, ZONE = "#257de0", "#1f1f1f", "#6b6b6b", "#e7e7e7", "#f1f1f1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})

res = json.load(open("results.json"))
threshold = res["threshold"]
pred = pd.read_csv("test_predictions.csv")

# 1. Probability of failure as each engine approaches failure (RUL counts down to 0)
ends = pred.groupby("engine")["rul"].min()
engines = ends[ends <= 10].sort_values().index[:3]  # test engines observed close to failure
fig, axes = plt.subplots(1, len(engines), figsize=(12, 3.4), sharey=True)
for ax, e in zip(axes, engines):
    d = pred[pred["engine"] == e]
    ax.axvspan(30, 0, color=ZONE, zorder=0)
    ax.plot(d["rul"], d["prob"], color=BLUE, lw=2)
    ax.axhline(threshold, color=MUTED, lw=1, ls="--")
    ax.set_xlim(d["rul"].max(), 0)
    ax.set_title(f"Test engine {e}", color=TEXT, loc="left", fontsize=11)
    ax.set_xlabel("Cycles remaining before failure")
    ax.grid(axis="y", color=GRID, lw=0.8)
axes[0].set_ylabel("Predicted probability")
axes[0].text(axes[0].get_xlim()[0], threshold + 0.03, f"alarm threshold {threshold}", color=MUTED, fontsize=8)
fig.suptitle("The model's failure probability rises as engines near the end of their life "
             "(shaded: last 30 cycles)",
             x=0.01, ha="left", color=TEXT, fontsize=12)
fig.tight_layout()
fig.savefig("engine_timeline.png", dpi=150)

# 2. Most influential features
imp = pd.read_csv("feature_importance.csv", index_col=0)["importance"].head(12)[::-1]
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
ax.set_xlabel("Importance (|coefficient| on standardised features)" if res["best_model"] ==
              "Logistic regression" else "Importance")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_title("Top 12 features", color=TEXT, loc="left", fontsize=12)
fig.tight_layout()
fig.savefig("feature_importance.png", dpi=150)
print("Saved engine_timeline.png and feature_importance.png")
