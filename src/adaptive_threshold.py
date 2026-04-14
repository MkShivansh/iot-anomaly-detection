# src/adaptive_threshold.py (modified)
import numpy as np

def get_anomaly_scores_if(model, X):
    """
    Get anomaly scores from Isolation Forest.
    Lower decision_function value = more anomalous.
    We invert so that higher score = more anomalous.
    """
    scores = model.decision_function(X)
    # Invert: more negative becomes higher anomaly score
    anomaly_scores = -scores
    return anomaly_scores

def get_anomaly_scores_ocsvm(model, X):
    """
    Get anomaly scores from One-Class SVM.
    Lower decision_function value = more anomalous.
    Invert so that higher score = more anomalous.
    """
    scores = model.decision_function(X)
    anomaly_scores = -scores
    return anomaly_scores

def find_threshold(scores_normal, k=1.5):
    """
    Compute threshold = mean(scores_normal) + k * std(scores_normal)
    where scores_normal are anomaly scores (higher = more anomalous).
    """
    mean_score = np.mean(scores_normal)
    std_score = np.std(scores_normal)
    threshold = mean_score + k * std_score
    return threshold

def apply_threshold(scores, threshold):
    """
    Convert scores to binary labels: 1 if anomaly (score > threshold), else 0.
    """
    predictions = (scores > threshold).astype(int)
    return predictions