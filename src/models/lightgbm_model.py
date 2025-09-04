"""
GPU-enabled Bayesian Optimization and LightGBM Training
"""

import numpy as np
import lightgbm as lgb
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

class LightGBMTrainer:
    def __init__(self, random_state=42):
        self.model = None
        self.random_state = random_state
        self.metrics = {}

    def load_processed_data(self, data_path='data/processed/train_balanced.csv'):
        print(f"Loading data from {data_path}...")
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Processed data not found at {data_path}")
        import pandas as pd
        data = pd.read_csv(data_path)
        print(f"Data loaded: {data.shape}")
        target_col = 'went_on_backorder'
        X = data.drop(columns=[target_col])
        y = data[target_col]
        print(f"Features: {X.shape[1]}")
        print(f"Target distribution: {y.value_counts().to_dict()}")
        return X, y

    def split_data(self, X, y, test_size=0.2):
        return train_test_split(X, y, test_size=test_size, stratify=y, random_state=self.random_state)

    def train_model(self, X_train, y_train, X_val, y_val, params=None):
        print("Training LightGBM model...")
        if params is None:
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'verbose': -1,
                'random_state': self.random_state
            }

        self.model = lgb.LGBMClassifier(**params)

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric='auc',
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(0)]
        )

        print("Model training completed!")

    def evaluate_model(self, X_val, y_val):
        if self.model is None:
            raise ValueError("Model not trained yet!")
        y_pred = self.model.predict(X_val)
        y_prob = self.model.predict_proba(X_val)[:, 1]

        self.metrics = {
            'accuracy': accuracy_score(y_val, y_pred),
            'precision': precision_score(y_val, y_pred),
            'recall': recall_score(y_val, y_pred),
            'roc_auc': roc_auc_score(y_val, y_prob)
        }

        print("Validation Results:")
        print(f"  Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"  Precision: {self.metrics['precision']:.4f}")
        print(f"  Recall:    {self.metrics['recall']:.4f}")
        print(f"  ROC AUC:   {self.metrics['roc_auc']:.4f}")

        cm = confusion_matrix(y_val, y_pred)
        print(f"Confusion Matrix:{cm}")

        return self.metrics

    def save_model(self, model_path='models/trained_models/bo_lightgbm_model.pkl'):
        if self.model is None:
            raise ValueError("No model to save!")
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self.model, model_path)
        print(f"Model saved to {model_path}")

    def save_metrics(self, metrics_path='results/metrics/model_performance.json'):
        if not self.metrics:
            raise ValueError("No metrics to save!")
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=4)
        print(f"Metrics saved to {metrics_path}")

    def get_feature_importance(self, feature_names):
        if self.model is None:
            raise ValueError("Model not trained yet!")
        import numpy as np
        importances = self.model.feature_importances_
        return dict(zip(feature_names, importances))


def optimize_lightgbm_params(X_train, y_train, n_iter=50, cv_folds=5, use_gpu=False, random_state=42):
    print("Starting Bayesian optimization...")

    search_space = {
        'max_depth': Integer(3, 15, name='max_depth'),
        'n_estimators': Integer(100, 3000, name='n_estimators'),
        'learning_rate': Real(0.01, 0.3, prior='log-uniform', name='learning_rate'),
        'num_leaves': Integer(10, 50, name='num_leaves'),
        'min_child_samples': Integer(20, 100, name='min_child_samples'),
        'reg_alpha': Real(0.01, 1.0, prior='log-uniform', name='reg_alpha'),
        'reg_lambda': Real(0.01, 2.0, prior='log-uniform', name='reg_lambda'),
        'subsample': Real(0.6, 1.0, name='subsample'),
        'colsample_bytree': Real(0.6, 1.0, name='colsample_bytree')
    }

    base_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'verbose': -1,
        'random_state': random_state,
        'n_jobs': 1  # Limit threads for resource management
    }

    if use_gpu:
        base_params.update({
            'device': 'gpu',
            'gpu_platform_id': 0,
            'gpu_device_id': 0
        })

    lgb_model = lgb.LGBMClassifier(**base_params)

    bayes_search = BayesSearchCV(
        estimator=lgb_model,
        search_spaces=search_space,
        n_iter=n_iter,
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
        scoring='roc_auc',
        n_jobs=1,  # Limit parallel jobs for resource management
        verbose=1,
        random_state=random_state
    )

    bayes_search.fit(X_train, y_train)

    print(f"Best Cross-Validation AUC: {bayes_search.best_score_:.4f}")
    print("Best Parameters:")
    for param, value in bayes_search.best_params_.items():
        print(f"  {param}: {value}")

    optimized_params = {
        **bayes_search.best_params_,
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'verbose': -1,
        'random_state': random_state
    }

    if use_gpu:
        optimized_params.update({
            'device': 'gpu',
            'gpu_platform_id': 0,
            'gpu_device_id': 0
        })

    return optimized_params


def train_lightgbm_model(use_optimization=False, n_trials=50, use_gpu=False):
    try:
        trainer = LightGBMTrainer()
        X, y = trainer.load_processed_data()
        X_train, X_val, y_train, y_val = trainer.split_data(X, y)

        if use_optimization:
            best_params = optimize_lightgbm_params(X_train, y_train, n_iter=n_trials, use_gpu=use_gpu)
            trainer.train_model(X_train, y_train, X_val, y_val, params=best_params)
        else:
            default_params = {'device': 'gpu'} if use_gpu else None
            trainer.train_model(X_train, y_train, X_val, y_val, params=default_params)

        metrics = trainer.evaluate_model(X_val, y_val)
        trainer.save_model()
        trainer.save_metrics()

        feature_importance = trainer.get_feature_importance(X.columns)
        print("Top 10 Most Important Features:")
        for i, (feat, imp) in enumerate(list(feature_importance.items())[:10]):
            print(f"  {i+1}. {feat}: {imp:.4f}")

        return True, metrics

    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False, {}