"""
One-Class SVM training module for IoT IDS Review-1.
Implements the comparison model as specified in the base paper.
"""
from sklearn.svm import OneClassSVM

def train_oneclass_svm(X_train_normal):
    print("\n" + "="*50)
    print("Training One-Class SVM")
    print("="*50)
    
    # For subtle anomalies, use intermediate value
    nu = 0.05  # Between 0.1 and 0.2
    
    model = OneClassSVM(
        kernel='rbf',
        gamma='scale',
        nu=nu
    )
    
    model.fit(X_train_normal)
    print(f"Parameters: kernel=rbf, gamma=scale, nu={nu}")
    return model

def predict_oneclass_svm(model, X_test):
    """
    Make predictions using One-Class SVM.
    Note: One-Class SVM returns -1 for anomalies, 1 for normal.
    
    Args:
        model: Trained One-Class SVM model
        X_test (array): Test samples
    
    Returns:
        array: Predictions (0=normal, 1=anomaly)
    """
    # Get predictions (-1 = anomaly, 1 = normal)
    predictions = model.predict(X_test)
    
    # Convert to 0/1 format (0=normal, 1=anomaly)
    predictions_binary = [1 if pred == -1 else 0 for pred in predictions]
    
    return predictions_binary