"""
visualization.py
Utility functions for plotting and visualization of model metrics
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_roc_curve(fpr, tpr, auc_score, title="ROC Curve"):
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.3f)' % auc_score)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    # plt.show() removed for automation


def plot_confusion_matrix(cm, classes=['No Backorder', 'Backorder'], title='Confusion Matrix'):
    sns.heatmap(cm, annot=True, fmt="d", cmap=plt.cm.Blues, xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    # plt.show() removed for automation