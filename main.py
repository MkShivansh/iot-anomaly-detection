#for review 1, ML.

import sys
import os

#Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import load_and_preprocess_data
from train_isolation_forest import train_isolation_forest, predict_isolation_forest
from train_ocsvm import train_oneclass_svm, predict_oneclass_svm
from evaluation import evaluate_model

def main():
    """
    Main function to execute the complete IoT IDS pipeline.
    """
    print("="*70)
    print("IOT NETWORK INTRUSION DETECTION SYSTEM - REVIEW 1")
    print("Implementation based on: 'Real-Time Anomaly Detection in Large-Scale")
    print("Sensor Networks using Isolation Forests'")
    print("="*70)
    
    #defining dataset path
    dataset_path = "data/raw/dataset_fixed.csv"
    
    #checking if dataset exists
    if not os.path.exists(dataset_path):
        print(f"\nERROR: Dataset not found at {dataset_path}")
        print("Please ensure your CSV dataset is placed in data/raw/dataset.csv")
        print("Dataset should have a 'Label' column with 0=normal, 1=attack")
        return
    
    #Data Preprocessing
    X_train_normal, X_test, y_test, scaler = load_and_preprocess_data(dataset_path)
    
    #checking if preprocessing was successful or not
    if X_train_normal is None:
        print("\nERROR: Data preprocessing failed. Please check your dataset.")
        return
    
    #Train and evaluate Isolation Forest (Primary Model)
    print("\n" + "="*70)
    print("PRIMARY MODEL: ISOLATION FOREST")
    print("="*70)
    
    if_model = train_isolation_forest(X_train_normal)
    y_pred_if = predict_isolation_forest(if_model, X_test)
    metrics_if = evaluate_model(y_test, y_pred_if, "ISOLATION FOREST")
    
    #Train and evaluate One-Class SVM (Comparison Model)
    print("\n" + "="*70)
    print("COMPARISON MODEL: ONE-CLASS SVM")
    print("="*70)
    
    ocsvm_model = train_oneclass_svm(X_train_normal)
    y_pred_ocsvm = predict_oneclass_svm(ocsvm_model, X_test)
    metrics_ocsvm = evaluate_model(y_test, y_pred_ocsvm, "ONE-CLASS SVM")
    
    #Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("Model            Accuracy  Precision  Recall    F1-Score")
    print("-"*70)
    print(f"Isolation Forest  {metrics_if['accuracy']:.4f}     {metrics_if['precision']:.4f}     {metrics_if['recall']:.4f}     {metrics_if['f1_score']:.4f}")
    print(f"One-Class SVM     {metrics_ocsvm['accuracy']:.4f}     {metrics_ocsvm['precision']:.4f}     {metrics_ocsvm['recall']:.4f}     {metrics_ocsvm['f1_score']:.4f}")

if __name__ == "__main__":
    main()


'''
Dataset:
The dataset has 9,000 normal samples (label 0) and 1,000 attack samples (label 1).
The models were trained on 5,400 normal samples (a subset of the 9,000) to simulate a real-world scenario where only normal data is available for training.

'''
# -----------------------------------------
'''
# from base paper;

The dataset utilized in this exploration contains ongoing sensor readings from a colossal extension sensor association. 
These readings incorporate different biological limits like temperature, dampness, pressure, and other significant estimations, dependent upon the particular application setting [6].

'''
