"""Compare models with engine-wise cross-validation, pick a decision threshold, test on held-out engines."""
import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from prepare import HORIZON, feature_columns, useful_sensors

MISS_COST = 10        # a missed failure costs 10x a false alarm
FALSE_ALARM_COST = 1


def models():
    return {
        "Always 'healthy' (baseline)": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, alpha=10)),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=-1),
    }


def metrics(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {"PR-AUC": average_precision_score(y, prob), "ROC-AUC": roc_auc_score(y, prob),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "F1": f1_score(y, pred)}


def cost_threshold(y, prob):
    """Threshold that minimises total cost when a missed failure is MISS_COST times worse than a false alarm."""
    best = None
    for t in np.arange(0.01, 0.96, 0.01):
        pred = prob >= t
        fn = ((y == 1) & ~pred).sum()
        fp = ((y == 0) & pred).sum()
        cost = MISS_COST * fn + FALSE_ALARM_COST * fp
        if best is None or cost < best[1]:
            best = (round(float(t), 2), int(cost))
    return best[0]


def main():
    train = pd.read_parquet("train_features.parquet")
    test = pd.read_parquet("test_features.parquet")
    feats = feature_columns(train, useful_sensors(train))
    X, y, groups = train[feats], train["label"].to_numpy(), train["engine"]

    # 1. Cross-validation, split by ENGINE so no engine appears in both train and validation folds
    cv = GroupKFold(n_splits=5)
    oof = {}
    print("5-fold cross-validation on 100 training engines (threshold 0.5)")
    print(f"{'model':30} {'PR-AUC':>7} {'ROC-AUC':>8} {'precision':>10} {'recall':>7} {'F1':>6}")
    for name, model in models().items():
        prob = np.zeros(len(y))
        for tr, va in cv.split(X, y, groups):
            model.fit(X.iloc[tr], y[tr])
            prob[va] = model.predict_proba(X.iloc[va])[:, 1]
        oof[name] = prob
        m = metrics(y, prob, 0.5)
        print(f"{name:30} {m['PR-AUC']:>7.3f} {m['ROC-AUC']:>8.3f} {m['precision']:>10.3f} "
              f"{m['recall']:>7.3f} {m['F1']:>6.3f}")

    # 2. Pick the best model by PR-AUC (the right metric when positives are rare)
    best = max((n for n in oof if "baseline" not in n), key=lambda n: average_precision_score(y, oof[n]))
    threshold = cost_threshold(y, oof[best])
    print(f"\nBest model: {best}. Cost-based threshold (miss = {MISS_COST}x false alarm): {threshold}")

    # 3. Retrain on all training engines, evaluate once on the 100 unseen test engines
    model = models()[best].fit(X, y)
    test_prob = model.predict_proba(test[feats])[:, 1]
    results = {}
    print(f"\nHeld-out test set: 100 engines, {len(test):,} rows, {int(test['label'].sum())} positive")
    for label, t in (("threshold 0.5", 0.5), (f"cost threshold {threshold}", threshold)):
        m = metrics(test["label"], test_prob, t)
        results[label] = m
        print(f"  {label:22} PR-AUC {m['PR-AUC']:.3f} | ROC-AUC {m['ROC-AUC']:.3f} | precision "
              f"{m['precision']:.3f} | recall {m['recall']:.3f} | F1 {m['F1']:.3f}")

    # 4. Engine-level view: how much warning do we give, and how bad are the false alarms?
    test = test.assign(prob=test_prob, alarm=test_prob >= threshold)
    failing = test[test["label"] == 1]["engine"].unique()
    first_alarm_rul = [test[(test["engine"] == e) & test["alarm"]]["rul"].max() for e in failing]
    caught = sum(r >= 0 for r in first_alarm_rul if pd.notna(r))
    false_rows = test[(test["label"] == 0) & test["alarm"]]
    print(f"\nEngines that reach the {HORIZON}-cycle danger zone in test: {len(failing)}; warned: {caught}")
    print(f"Median warning given: {np.nanmedian(first_alarm_rul):.0f} cycles before failure "
          f"(the first alarm can come before the 30-cycle zone)")
    print(f"False alarms: {len(false_rows)} rows on {false_rows['engine'].nunique()} engines; "
          f"{(false_rows['rul'] <= 45).mean():.0%} of them are within 45 cycles of failure (early, not wrong)")

    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=feats)
    else:  # logistic regression: size of each coefficient on standardised features
        imp = pd.Series(np.abs(model[-1].coef_[0]), index=feats)
    print("\nTop 10 features:")
    print(imp.sort_values(ascending=False).head(10).round(3).to_string())

    pd.DataFrame({"engine": test["engine"], "cycle": test["cycle"], "rul": test["rul"],
                  "prob": test_prob}).to_csv("test_predictions.csv", index=False)
    json.dump({"best_model": best, "threshold": threshold, "test": results,
               "failing_engines": int(len(failing)), "warned": int(caught),
               "median_warning_cycles": float(np.nanmedian(first_alarm_rul)),
               "false_alarm_rows": int(len(false_rows)),
               "false_alarm_engines": int(false_rows["engine"].nunique())}, open("results.json", "w"), indent=2)
    imp.sort_values(ascending=False).to_csv("feature_importance.csv", header=["importance"])
    print("\nSaved results.json, test_predictions.csv, feature_importance.csv")


if __name__ == "__main__":
    main()
