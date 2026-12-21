# SENTINEL — Fraud Intelligence v1.1

[Launch dashboard](https://brianpaulotzky.github.io/SENTINEL-Fraud-Detection/) · [CI and deployment](https://github.com/brianpaulotzky/SENTINEL-Fraud-Detection/actions)

Interactive dark-mode fraud operations prototype with synthetic transaction replay, shared-device network, risk filtering and mock case review. Demo risk scores are heuristics, not trained model predictions.

## Reproducible ML evaluation
Public benchmark: [OpenML credit card fraud, dataset 1597](https://www.openml.org/d/1597). The OpenML extract lacks transaction timestamps. Use a reproducible stratified random 60/20/20 split; temporal validation is not possible with this extract. Compare logistic regression, random forest, Isolation Forest, XGBoost and LightGBM. Select thresholds by validation F1, report held-out average precision, ROC-AUC, precision, recall and confusion matrices. No test-set threshold tuning.

Run:
```sh
pip install -r requirements.txt
python train.py
```
Set SENTINEL_SYNTHETIC=1 for an offline synthetic smoke test. GitHub Actions builds metrics.json and publishes the dashboard. Enable GitHub Actions in Settings > Pages first.

## Limitations
Historical anonymized data is not representative of every payment system. Scores are not calibrated probabilities; F1 does not optimize financial costs. The interactive demo is separate from model evaluation. No actual transactions or enforcement. Benchmark execution and Pages deployment must be verified before citing results. Next: calibration, SHAP, cost analysis and trained inference.
