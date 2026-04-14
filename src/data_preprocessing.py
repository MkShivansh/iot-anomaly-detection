"""
Data preprocessing module for IoT IDS Review-1.
Handles data loading, splitting, and normalization.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess_data(filepath):
    """
    Load dataset and preprocess for anomaly detection.
    Handles both numeric and categorical features.
    
    Args:
        filepath (str): Path to CSV dataset
    
    Returns:
        tuple: (X_train_normal, X_test, y_test, scaler)
    """
    # Load dataset
    print("Loading dataset...")
    data = pd.read_csv(filepath)
    
    # Display dataset info for debugging
    print(f"Dataset shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    print(f"Label distribution:\n{data['Label'].value_counts()}")
    
    # Separate features and labels
    X = data.drop('Label', axis=1)
    y = data['Label']
    
    # Identify non-numeric columns
    non_numeric_cols = X.select_dtypes(include=['object']).columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    
    print(f"\nNumeric columns ({len(numeric_cols)}): {list(numeric_cols)}")
    print(f"Non-numeric columns ({len(non_numeric_cols)}): {list(non_numeric_cols)}")
    
    # Handle non-numeric columns: encode them
    if len(non_numeric_cols) > 0:
        print(f"\nEncoding {len(non_numeric_cols)} non-numeric columns...")
        encoders = {}
        
        for col in non_numeric_cols:
            print(f"  Encoding column: {col}")
            # Use LabelEncoder for categorical features
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
            
            # Show encoding info
            unique_values = X[col].unique()
            print(f"    Unique values encoded: {len(unique_values)}")
    
    print(f"\nAll features are now numeric. Shape: {X.shape}")
    
    # Check for any remaining non-numeric values
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            print(f"Warning: Column {col} is still non-numeric. Attempting to convert...")
            X[col] = pd.to_numeric(X[col], errors='coerce')
    
    # Fill any NaN values that resulted from conversion
    X = X.fillna(0)
    
    # Split data (60% normal for training, 40% for testing)
    # First get normal samples (label = 0)
    X_normal = X[y == 0]
    y_normal = y[y == 0]
    
    print(f"\nNormal samples: {len(X_normal)}")
    print(f"Attack samples: {len(X[y == 1])}")
    
    # Check if we have enough normal samples
    if len(X_normal) < 10:
        print("ERROR: Insufficient normal samples for training.")
        print("Please ensure your dataset has enough normal traffic (Label=0).")
        return None, None, None, None
    
    #spliting normal data for training
    X_train_normal, X_temp, y_train_normal, y_temp = train_test_split(
        X_normal, y_normal, test_size=0.4, random_state=42
    )
    
    # Get remaining data for testing (normal + anomalies)
    X_test = pd.concat([X_temp, X[y == 1]], axis=0)
    y_test = pd.concat([y_temp, y[y == 1]], axis=0)
    
    # Reset indices
    X_train_normal = X_train_normal.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    
    # Normalize features
    scaler = StandardScaler()
    X_train_normal_scaled = scaler.fit_transform(X_train_normal)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nTraining samples (normal only): {len(X_train_normal_scaled)}")
    print(f"Test samples (normal + anomalies): {len(X_test_scaled)}")
    print(f"Test set attack rate: {(y_test.sum() / len(y_test) * 100):.2f}%")
    
    return X_train_normal_scaled, X_test_scaled, y_test.values, scaler