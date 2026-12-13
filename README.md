# Reproduction code: Beyond accuracy in employee attrition prediction

Python 3.13; scikit-learn 1.10, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10, shap 0.54.1, imbalanced-learn 0.14.2, scikit-posthocs, matplotlib.

1. Download the three Kaggle datasets (see Table 1) and set the paths in `data.py` (variable `D`).
2. `python run_main.py IBM JobChange HRD` runs 5x3 repeated stratified CV for 6 models x 3 imbalance strategies and SHAP (about 25 min on 4 CPU cores).
3. `python analyze_main.py` writes discrimination, statistics and SHAP-stability tables to `out/`.
4. `python run_extra.py IBM=LR HRD=LR JobChange=XGB` runs leakage, calibration, cost and fairness experiments for the best model per dataset.
5. `python analyze_extra.py` and `python figs.py` produce the remaining tables and Figures 1-6.

Fold-level outputs used in the paper are in `../results/`.
