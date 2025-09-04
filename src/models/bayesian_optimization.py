from skopt import BayesSearchCV
from skopt.space import Real, Integer
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

def optimize_lightgbm_params(X_train, y_train, n_iter=50, cv_folds=5, use_gpu=False, random_state=42):
    """
    Perform Bayesian optimization for LightGBM hyperparameters with optional GPU support
    """
    print("="*60)
    print("STARTING BAYESIAN HYPERPARAMETER OPTIMIZATION")
    print("="*60)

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
        'random_state': random_state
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
        n_jobs=-1,
        verbose=1,
        random_state=random_state
    )

    bayes_search.fit(X_train, y_train)

    print(" " + "="*60)
    print("BAYESIAN OPTIMIZATION COMPLETED")
    print("="*60)
    print(f"Best Cross-Validation AUC: {bayes_search.best_score_:.4f}")
    print("Best Parameters:")

    best_params = bayes_search.best_params_
    for param, value in best_params.items():
        print(f"  {param}: {value}")

    optimized_params = {
        **best_params,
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