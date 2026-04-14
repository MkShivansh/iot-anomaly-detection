"""
Evaluation module for IoT IDS Review-1.
Calculates metrics as specified in the base paper.
"""
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix
)

def evaluate_model(y_true, y_pred, model_name):
    """
    Evaluate model performance and print metrics.
    
    Args:
        y_true (array): True labels
        y_pred (array): Predicted labels
        model_name (str): Name of the model for display
    """
    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS - {model_name}")
    print('='*60)
    
    #calculating metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # ROC-AUC (requires probability scores or decision function)
    # For Isolation Forest and One-Class SVM, we'll use decision function
    try:
        roc_auc = roc_auc_score(y_true, y_pred)
    except:
        roc_auc = "N/A"
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Print metrics
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc if isinstance(roc_auc, str) else roc_auc:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"               Predicted")
    print(f"              Normal  Attack")
    print(f"Actual Normal   {cm[0,0]:^6}   {cm[0,1]:^6}")
    print(f"       Attack   {cm[1,0]:^6}   {cm[1,1]:^6}")
    
    # Return metrics as dictionary
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm
    }
    
    return metrics