🚀 Starting ML Pipeline - Mode: train
📊 Project: Supply Chain Risk Prediction
🤖 Model: Bayesian-Optimized LightGBM

============================================================
RUNNING MODEL TRAINING
============================================================
🔧 Training Bayesian-Optimized LightGBM model...
Loading data from data/processed/train_balanced.csv...
Data loaded: (22586, 34)
Features: 33
Target distribution: {0: 11293, 1: 11293}
Starting Bayesian optimization...
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Fitting 5 folds for each of 1 candidates, totalling 5 fits
Best Cross-Validation AUC: 0.9663
Best Parameters:
  colsample_bytree: 0.6
  learning_rate: 0.04368237965664131
  max_depth: 15
  min_child_samples: 20
  n_estimators: 3000
  num_leaves: 50
  reg_alpha: 0.01
  reg_lambda: 0.01
  subsample: 0.6
Training LightGBM model...
Training until validation scores don't improve for 50 rounds
Early stopping, best iteration is:
[1720]  valid_0's auc: 0.964767
Model training completed!
Validation Results:
  Accuracy:  0.9150
  Precision: 0.8944
  Recall:    0.9411
  ROC AUC:   0.9648
Confusion Matrix:[[2008  251]
 [ 133 2126]]
Model saved to models/trained_models/bo_lightgbm_model.pkl
Metrics saved to results/metrics/model_performance.json
Top 10 Most Important Features:
  1. national_inv: 4880.0000
  2. lead_time: 2821.0000
  3. in_transit_qty: 1094.0000
  4. forecast_3_month: 2888.0000
  5. forecast_6_month: 3939.0000
  6. forecast_9_month: 4504.0000
  7. sales_1_month: 941.0000
  8. sales_3_month: 2652.0000
  9. sales_6_month: 3143.0000
  10. sales_9_month: 4771.0000
============================================================
TRAINING COMPLETED SUCCESSFULLY!
============================================================
Final Model Performance:
  Accuracy:  0.9150
  Precision: 0.8944
  Recall:    0.9411
  ROC AUC:   0.9648
📊 Comparison with Paper Results:
  Accuracy: 0.9150 vs 0.8800 ✅
  Recall: 0.9411 vs 0.8900 ✅
  Roc_Auc: 0.9648 vs 0.9570 ✅
💾 Model and metrics saved to:
  - models/trained_models/bo_lightgbm_model.pkl
  - results/metrics/model_performance.json

✅ TRAIN mode completed successfully!