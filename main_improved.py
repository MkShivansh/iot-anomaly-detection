# main_improved.py
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import load_and_preprocess_data
from train_isolation_forest import train_isolation_forest, predict_isolation_forest
from train_ocsvm import train_oneclass_svm, predict_oneclass_svm
from evaluation import evaluate_model
from feature_selection import select_features_variance, remove_highly_correlated_features
from adaptive_threshold import get_anomaly_scores_if, get_anomaly_scores_ocsvm, find_threshold, apply_threshold
from hybrid_model import HybridAnomalyDetector

def main():
    print("="*70)
    print("IMPROVED IoT NETWORK INTRUSION DETECTION SYSTEM (Review 3)")
    print("With Feature Selection, Adaptive Thresholding, and Hybrid Model")
    print("="*70)
    
    dataset_path = "data/raw/dataset_fixed.csv"
    if not os.path.exists(dataset_path):
        print("Dataset not found. Please run generate_sensor_data.py first.")
        return
    
    # Step 1: Load and preprocess data
    X_train_normal, X_test, y_test, scaler = load_and_preprocess_data(dataset_path)
    if X_train_normal is None:
        return
    
    # Step 2: Feature Selection (variance threshold)
    print("\n--- Applying Feature Selection ---")
    X_train_sel, X_test_sel, selected_idx = select_features_variance(X_train_normal, X_test, threshold=0.01)
    print(f"Original features: {X_train_normal.shape[1]} -> Selected: {X_train_sel.shape[1]}")
    
    # Optional: remove highly correlated features
    X_train_sel, X_test_sel, _ = remove_highly_correlated_features(X_train_sel, X_test_sel, corr_threshold=0.95)
    print(f"After removing high correlation: {X_train_sel.shape[1]} features")
    
    # Step 3: Train models on selected features
    print("\n--- Training Base Models on Selected Features ---")
    if_model = train_isolation_forest(X_train_sel)
    ocsvm_model = train_oneclass_svm(X_train_sel)
    
    # Step 4: Adaptive Thresholding
    print("\n--- Computing Adaptive Thresholds ---")
    # Compute anomaly scores on training normal data

    if_scores_train = get_anomaly_scores_if(if_model, X_train_sel)
    ocsvm_scores_train = get_anomaly_scores_ocsvm(ocsvm_model, X_train_sel)

    # if_scores_train = get_anomaly_scores_if(if_model, X_train_sel)
    # ocsvm_scores_train = get_anomaly_scores_ocsvm(ocsvm_model, X_train_sel)

    
    
    # Set thresholds at 95th percentile (anomalies are lower scores for IF, so we invert)
    # For IF: more negative = anomaly. We want to treat scores below threshold as anomaly.
    # We'll use percentile on the raw decision_function (higher = normal).

    # Use mean + k*std with k=1.5
    if_threshold = find_threshold(if_scores_train, k=1.5)
    ocsvm_threshold = find_threshold(ocsvm_scores_train, k=1.5)

    print(f"Isolation Forest threshold: {if_threshold:.4f}")
    print(f"One-Class SVM threshold: {ocsvm_threshold:.4f}")

    # if_threshold = np.percentile(if_scores_train, 5)   # lowest 5% are anomalies
    # ocsvm_threshold = np.percentile(ocsvm_scores_train, 5)
    
    # print(f"Isolation Forest threshold: {if_threshold:.4f}")
    # print(f"One-Class SVM threshold: {ocsvm_threshold:.4f}")
    
    # Get test scores
    if_scores_test = get_anomaly_scores_if(if_model, X_test_sel)
    ocsvm_scores_test = get_anomaly_scores_ocsvm(ocsvm_model, X_test_sel)
    
    # -----------------------------
    # Apply thresholds
    # y_pred_if_adaptive = apply_threshold(if_scores_test, if_threshold, invert=True)
    # y_pred_ocsvm_adaptive = apply_threshold(ocsvm_scores_test, ocsvm_threshold, invert=True)

    y_pred_if_adaptive = apply_threshold(if_scores_test, if_threshold)
    y_pred_ocsvm_adaptive = apply_threshold(ocsvm_scores_test, ocsvm_threshold)
    # -------------------------------------
    
    # Step 5: Evaluate adaptive models
    print("\n--- Evaluation of Adaptive Models ---")
    metrics_if_adapt = evaluate_model(y_test, y_pred_if_adaptive, "IF (Adaptive)")
    metrics_ocsvm_adapt = evaluate_model(y_test, y_pred_ocsvm_adaptive, "OCSVM (Adaptive)")
    
    # # Step 6: Hybrid Model
    print("\n--- Training Hybrid Model (Majority Voting) ---")

    # --- Hybrid Model (weighted, not voting) ---
    hybrid = HybridAnomalyDetector(if_model, ocsvm_model, weight_if=0.7, weight_svm=0.3)
    y_pred_hybrid = hybrid.predict(X_test_sel)

    # hybrid = HybridAnomalyDetector(if_model, ocsvm_model, method='voting')
    # y_pred_hybrid = hybrid.predict(X_test_sel)
    metrics_hybrid = evaluate_model(y_test, y_pred_hybrid, "Hybrid (Weighted)")

   
    
    # # Also try average-score hybrid
    # print("\n--- Hybrid Model (Average Scores) ---")
    # hybrid_avg = HybridAnomalyDetector(if_model, ocsvm_model, method='average')
    # y_pred_hybrid_avg = hybrid_avg.predict(X_test_sel)
    # metrics_hybrid_avg = evaluate_model(y_test, y_pred_hybrid_avg, "Hybrid (Avg)")
    
    # Step 7: Comparison with Base (no improvements)
    # We need base results from original main_base.py – we can either run it or load saved.
    # For simplicity, we assume we have base metrics from earlier run (we can compute again if needed)
    # Let's compute base predictions using default thresholds (0.1 contamination, nu=0.1)
    print("\n--- Computing Base Model Results (without improvements) ---")
    # Re-train on original features (no feature selection) and default thresholds
    X_train_orig = X_train_normal  # from earlier
    X_test_orig = X_test
    if_base = train_isolation_forest(X_train_orig)  # contamination=0.1
    ocsvm_base = train_oneclass_svm(X_train_orig)   # nu=0.1
    y_pred_if_base = predict_isolation_forest(if_base, X_test_orig)
    y_pred_ocsvm_base = predict_oneclass_svm(ocsvm_base, X_test_orig)
    metrics_if_base = evaluate_model(y_test, y_pred_if_base, "IF (Base)")
    metrics_ocsvm_base = evaluate_model(y_test, y_pred_ocsvm_base, "OCSVM (Base)")
    
    # Step 8: Save all results to CSV
    results_df = pd.DataFrame({
        'Model': ['IF Base', 'OCSVM Base', 'IF Adaptive', 'OCSVM Adaptive', 'Hybrid Voting'],
        #  'Hybrid Avg'
        'Accuracy': [metrics_if_base['accuracy'], metrics_ocsvm_base['accuracy'],
                     metrics_if_adapt['accuracy'], metrics_ocsvm_adapt['accuracy'],
                     metrics_hybrid['accuracy']],
        'Precision': [metrics_if_base['precision'], metrics_ocsvm_base['precision'],
                      metrics_if_adapt['precision'], metrics_ocsvm_adapt['precision'],
                      metrics_hybrid['precision']],
        'Recall': [metrics_if_base['recall'], metrics_ocsvm_base['recall'],
                   metrics_if_adapt['recall'], metrics_ocsvm_adapt['recall'],
                   metrics_hybrid['recall']],
        'F1-Score': [metrics_if_base['f1_score'], metrics_ocsvm_base['f1_score'],
                     metrics_if_adapt['f1_score'], metrics_ocsvm_adapt['f1_score'],
                     metrics_hybrid['f1_score']],
        'ROC-AUC': [metrics_if_base['roc_auc'], metrics_ocsvm_base['roc_auc'],
                    metrics_if_adapt['roc_auc'], metrics_ocsvm_adapt['roc_auc'],
                    metrics_hybrid['roc_auc']]

                    # , metrics_hybrid_avg['roc_auc']
    })
    
    os.makedirs("results", exist_ok=True)
    results_df.to_csv("results/improved_comparison.csv", index=False)
    print("\n--- Results saved to results/improved_comparison.csv ---")
    print(results_df.to_string(index=False))
    
    # Step 9: Save confusion matrix images
    def save_cm(y_true, y_pred, name):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(f'results/cm_{name.replace(" ", "_")}.png')
        plt.close()
    
    save_cm(y_test, y_pred_if_base, "IF_Base")
    save_cm(y_test, y_pred_ocsvm_base, "OCSVM_Base")
    save_cm(y_test, y_pred_if_adaptive, "IF_Adaptive")
    save_cm(y_test, y_pred_ocsvm_adaptive, "OCSVM_Adaptive")
    save_cm(y_test, y_pred_hybrid, "Hybrid_Voting")
    # save_cm(y_test, y_pred_hybrid_avg, "Hybrid_Avg")
    
    print("\nConfusion matrix images saved in 'results/' folder.")
    print("="*70)
    print("IMPROVED SYSTEM COMPLETED SUCCESSFULLY")
    print("="*70)

if __name__ == "__main__":
    main()