# Predictive Maintenance: Early Failure Warning for Turbofan Engines

Predicts whether a jet engine will fail within the next 30 operating cycles, from its sensor history, using NASA's C-MAPSS run-to-failure dataset (FD001: 100 training and 100 test engines, 21 sensors).

![Failure probability for three test engines as they approach failure](engine_timeline.png)

## Results

All 25 test engines that came within 30 cycles of failure were flagged, a median of **39 cycles** before failure.

**Model comparison** (5-fold cross-validation, split by engine):

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Always "healthy" (baseline) | 0.150 | 0.500 | 0.000 | 0.000 | 0.000 |
| **Logistic regression (used)** | **0.978** | **0.996** | 0.918 | 0.909 | **0.913** |
| Random forest | 0.968 | 0.993 | 0.915 | 0.875 | 0.894 |
| XGBoost | 0.977 | 0.995 | 0.923 | 0.900 | 0.912 |

**Held-out test set** (100 unseen engines, 13,096 rows, 332 positive):

| Decision threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Default 0.5 | 0.903 | 0.997 | 0.843 | 0.795 | 0.819 |
| **Cost-based 0.06 (used)** | 0.903 | 0.997 | 0.614 | **0.973** | 0.753 |

## Approach

1. **Label:** remaining useful life (RUL) = cycles left until failure. Target = 1 if RUL <= 30, i.e. "will fail within 30 cycles" (15% of training rows).
2. **Cleaning:** dropped 7 sensors that barely vary in FD001 and carry no information.
3. **Features (113):** for each of the 14 remaining sensors, rolling mean and standard deviation over the last 5, 10 and 20 cycles, plus a 10-cycle trend, all computed within each engine using only past cycles, so nothing leaks from the future.
4. **Validation:** `GroupKFold` by engine, so no engine appears in both training and validation folds. Splitting by row would let the model recognise individual engines and inflate the scores.
5. **Metric:** PR-AUC, because positives are rare. An "always healthy" model is 85% accurate while catching no failures.
6. **Threshold:** assuming a missed failure costs 10x a false alarm, the cost-minimising threshold on cross-validation predictions is 0.06. This raises test recall from 0.80 to 0.97.

## Findings

- **The simplest model was best.** Logistic regression matched XGBoost (PR-AUC 0.978 vs 0.977) and is faster and easier to explain, so it was chosen.
- **The default 0.5 threshold is the wrong choice for maintenance.** It misses 20% of failures. Choosing the threshold by cost trades precision (0.84 to 0.61) for recall (0.80 to 0.97).
- **Most false alarms are early warnings, not wrong ones.** 77% of the 203 false-alarm rows fall within 45 cycles of failure.
- **Engine age (`cycle`) is the strongest single feature,** followed by the variability and trend of sensors 14, 9 and 11. Age is available in practice. The sensor features are what separate engines that wear out at different speeds.

![Top 12 features](feature_importance.png)

## Limitations

- FD001 has a single operating condition and a single fault mode. Subsets FD002 to FD004 (six conditions, two fault modes) would need per-condition normalisation.
- The data is simulated. Real sensors have gaps, drift and recalibrations.
- Only 25 test engines enter the 30-cycle zone, so engine-level numbers rest on a small sample.
- The 10:1 cost ratio is an assumption. In practice it would come from real repair and downtime costs.

## Run

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# put train_FD001.txt, test_FD001.txt, RUL_FD001.txt in data/
python prepare.py   # features and labels
python train.py     # cross-validation, threshold, test evaluation
python plots.py     # figures
```

**Data:** NASA Prognostics Center of Excellence, C-MAPSS Turbofan Engine Degradation Simulation (Saxena et al., 2008).
**Stack:** Python, pandas, scikit-learn, XGBoost, matplotlib
