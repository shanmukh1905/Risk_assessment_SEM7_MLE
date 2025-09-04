"""
metrics.py
Utility functions to calculate and display common evaluation metrics
"""

from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix


def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    """Calculate common classification metrics."""
    metrics = {}

    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision'] = precision_score(y_true, y_pred)
    metrics['recall'] = recall_score(y_true, y_pred)

    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    else:
        metrics['roc_auc'] = None

    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)

    return metrics


def print_metrics(metrics):
    """Print metrics in a readable format."""
    print("Evaluation Metrics:")
    print(f"  Accuracy:  {metrics.get('accuracy', 0):.4f}")
    print(f"  Precision: {metrics.get('precision', 0):.4f}")
    print(f"  Recall:    {metrics.get('recall', 0):.4f}")
    if metrics.get('roc_auc', None) is not None:
        print(f"  ROC AUC:   {metrics.get('roc_auc', 0):.4f}")
    else:
        print("  ROC AUC:   Not provided")
    print("  Confusion Matrix:")
    print(metrics.get('confusion_matrix', "Not provided"))
