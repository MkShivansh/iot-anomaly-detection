# src/feature_selection.py
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold

def select_features_variance(X_train, X_test, threshold=0.01):
    """
    Remove features with variance below threshold.
    """
    selector = VarianceThreshold(threshold=threshold)
    X_train_selected = selector.fit_transform(X_train)
    X_test_selected = selector.transform(X_test)
    # Get selected feature indices
    selected_indices = selector.get_support(indices=True)
    return X_train_selected, X_test_selected, selected_indices

def remove_highly_correlated_features(X_train, X_test, corr_threshold=0.95):
    """
    Remove one of each pair of features with correlation > corr_threshold.
    """
    # Compute correlation matrix
    corr_matrix = np.corrcoef(X_train.T)
    # Find pairs to drop
    to_drop = set()
    for i in range(corr_matrix.shape[0]):
        for j in range(i+1, corr_matrix.shape[1]):
            if abs(corr_matrix[i, j]) > corr_threshold:
                to_drop.add(j)  # drop the second feature
    if to_drop:
        keep_indices = [i for i in range(X_train.shape[1]) if i not in to_drop]
        X_train_selected = X_train[:, keep_indices]
        X_test_selected = X_test[:, keep_indices]
        return X_train_selected, X_test_selected, keep_indices
    else:
        return X_train, X_test, list(range(X_train.shape[1]))