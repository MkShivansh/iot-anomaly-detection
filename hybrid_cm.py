# generate_hybrid_cm.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Load your latest results (assuming you have predictions saved)
# If not, we recompute quickly by importing the hybrid model
import sys, os
sys.path.append('src')
from data_preprocessing import load_and_preprocess_data
from train_isolation_forest import train_isolation_forest
from train_ocsvm import train_oneclass_svm
from hybrid_model import HybridAnomalyDetector
from feature_selection import select_features_variance, remove_highly_correlated_features

# Load data
X_train_normal, X_test, y_test, _ = load_and_preprocess_data("data/raw/dataset_fixed.csv")
# Feature selection (same as in main_improved)
X_train_sel, X_test_sel, _ = select_features_variance(X_train_normal, X_test, threshold=0.01)
X_train_sel, X_test_sel, _ = remove_highly_correlated_features(X_train_sel, X_test_sel, corr_threshold=0.95)

# Train models
if_model = train_isolation_forest(X_train_sel)
ocsvm_model = train_oneclass_svm(X_train_sel)

# Hybrid weighted
hybrid = HybridAnomalyDetector(if_model, ocsvm_model, weight_if=0.7, weight_svm=0.3)
y_pred_hybrid = hybrid.predict(X_test_sel)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_hybrid)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Hybrid Weighted')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('results/cm_Hybrid_Weighted.png')
plt.close()
print("Saved results/cm_Hybrid_Weighted.png")