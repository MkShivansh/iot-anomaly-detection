"""
Isolation Forest training module for IoT IDS Review-1.
Implements the primary model as specified in the base paper.
"""
from sklearn.ensemble import IsolationForest

def train_isolation_forest(X_train_normal):
    """
    Train Isolation Forest model on normal traffic only.
    
    Args:
        X_train_normal (array): Normal training samples
    
    Returns:
        IsolationForest: Trained model
    """
    print("\n" + "="*50)
    print("Training Isolation Forest")
    print("="*50)
    
    # CHANGE: Use 'auto' instead of 0.1 to match base paper better
    contamination = 0.05 
    
    # Initialize Isolation Forest with updated parameters
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination, 
        random_state=42
    )
    
    # Train on normal data
    model.fit(X_train_normal)
    # ---------------------------------------------------------000000000000000000000000000
    print(f"Isolation Forest trained on {len(X_train_normal)} normal samples")
    print(f"Parameters: n_estimators=100, contamination={contamination}")
    
    return model

def predict_isolation_forest(model, X_test):
    """
    Make predictions using Isolation Forest.
    Note: Isolation Forest returns -1 for anomalies, 1 for normal.
    
    Args:
        model: Trained Isolation Forest model
        X_test (array): Test samples
    
    Returns:
        array: Predictions (0=normal, 1=anomaly)
    """
    # Get predictions (-1 = anomaly, 1 = normal)
    predictions = model.predict(X_test)
    
    # Convert to 0/1 format (0=normal, 1=anomaly)
    predictions_binary = [1 if pred == -1 else 0 for pred in predictions]
    
    return predictions_binary