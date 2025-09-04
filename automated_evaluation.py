"""
automated_evaluation.py
Automates metrics calculation and visualization for an already trained model.
"""

import joblib
import pandas as pd
from sklearn.metrics import roc_curve
from src.utils.metrics import calculate_metrics, print_metrics
from src.utils.visualization import plot_roc_curve, plot_confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Paths (adjust if needed)
MODEL_PATH = 'models/trained_models/bo_lightgbm_model.pkl'
TEST_DATA_PATH = 'data/processed/test_processed.csv'
TARGET_COL = 'went_on_backorder'
FIGURE_DIR = 'results/figures'

os.makedirs(FIGURE_DIR, exist_ok=True)


def main():
    # Load model
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")

    # Load test data
    df = pd.read_csv(TEST_DATA_PATH)
    print(f"Test data loaded: {df.shape}")

    # Prepare features and target
    X_test = df.drop(columns=[TARGET_COL])
    y_test = df[TARGET_COL]

    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
    print_metrics(metrics)


    # Plot and save confusion matrix
    plt.figure(figsize=(6, 5))
    plot_confusion_matrix(metrics['confusion_matrix'])
    plt.savefig(os.path.join(FIGURE_DIR, 'confusion_matrix.png'))
    plt.close()

    # Plot and save ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc_score = metrics['roc_auc']
    plt.figure(figsize=(8, 6))
    plot_roc_curve(fpr, tpr, auc_score)
    plt.savefig(os.path.join(FIGURE_DIR, 'roc_curve.png'))
    plt.close()

    # Plot and save correlation matrix (numeric features only)
    numeric_features = X_test.select_dtypes(include=['number'])
    plt.figure(figsize=(12, 10))
    corr = numeric_features.corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm')
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, 'correlation_matrix.png'))
    plt.close()

    # Plot and save correlation matrix for only the engineered features
    engineered_features = [
        'performance_trend',
        'sales_to_forecast_ratio',
        'inventory_to_sales_ratio',
        'transit_to_inventory_ratio',
        'avg_sales_3_6_months',
        'supplier_risk_score',
        'demand_risk_score',
        'total_risk_score',
        'sales_1_to_6_ratio',
        'forecast_3_to_9_ratio',
        'low_inventory_flag',
        'high_lead_time_flag'
    ]
    try:
        df_eng = pd.read_csv('data/features/train_engineered_features.csv', usecols=engineered_features)
        corr_eng = df_eng.corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_eng, annot=True, cmap='coolwarm')
        plt.title('Correlation Matrix of Engineered Features Only')
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURE_DIR, 'engineered_features_only_correlation_matrix.png'))
        plt.close()
        print('Engineered features only correlation matrix saved.')
    except Exception as e:
        print(f'Could not generate engineered features only correlation matrix: {e}')

    print(f"Plots saved to {FIGURE_DIR}")

if __name__ == "__main__":
    main()
