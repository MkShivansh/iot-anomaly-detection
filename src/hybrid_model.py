# src/hybrid_model.py (modified)
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class HybridAnomalyDetector:
    def __init__(self, model_if, model_ocsvm, weight_if=0.7, weight_svm=0.3):
        """
        Weighted combination: final_score = weight_if * IF_score + weight_svm * SVM_score
        """
        self.model_if = model_if
        self.model_ocsvm = model_ocsvm
        self.weight_if = weight_if
        self.weight_svm = weight_svm
        self.scaler = MinMaxScaler()  # to scale scores to [0,1]

    def predict(self, X_test):
        # Get raw anomaly scores (higher = more anomalous)
        scores_if_raw = -self.model_if.decision_function(X_test)
        scores_svm_raw = -self.model_ocsvm.decision_function(X_test)

        # Normalize each to [0,1]
        scores_if_norm = self.scaler.fit_transform(scores_if_raw.reshape(-1, 1)).flatten()
        scores_svm_norm = self.scaler.fit_transform(scores_svm_raw.reshape(-1, 1)).flatten()

        # Weighted combination
        final_scores = self.weight_if * scores_if_norm + self.weight_svm * scores_svm_norm

        # Use threshold 0.5 (can be adjusted)
        predictions = (final_scores > 0.5).astype(int)
        return predictions



# # src/hybrid_model.py
# import numpy as np
# from sklearn.preprocessing import MinMaxScaler

# class HybridAnomalyDetector:
#     def __init__(self, model_if, model_ocsvm, method='voting'):
#         """
#         method: 'voting' or 'average'
#         """
#         self.model_if = model_if
#         self.model_ocsvm = model_ocsvm
#         self.method = method
#         self.scaler = MinMaxScaler()  # for averaging scores
        
#     def predict(self, X_test):
#         # Get raw predictions (1 = normal, -1 = anomaly for both models)
#         pred_if = self.model_if.predict(X_test)
#         pred_ocsvm = self.model_ocsvm.predict(X_test)
        
#         if self.method == 'voting':
#             # Convert to 0/1: 1=anomaly
#             binary_if = (pred_if == -1).astype(int)
#             binary_ocsvm = (pred_ocsvm == -1).astype(int)
#             # Majority vote
#             combined = (binary_if + binary_ocsvm) >= 1  # at least one votes anomaly
#             return combined.astype(int)
        
#         elif self.method == 'average':
#             # Get decision scores (higher = more normal for IF; lower = more anomaly for OCSVM)
#             scores_if = self.model_if.decision_function(X_test)
#             scores_ocsvm = self.model_ocsvm.decision_function(X_test)
            
#             # For Isolation Forest: lower scores = more anomalous, so we invert
#             scores_if = -scores_if
#             # For One-Class SVM: lower scores = more anomalous, already negative for anomalies
#             # We'll scale both to [0,1] where 1 = anomaly
#             scores_if_anomaly = 1 - self.scaler.fit_transform(scores_if.reshape(-1,1)).flatten()
#             scores_ocsvm_anomaly = 1 - self.scaler.fit_transform(scores_ocsvm.reshape(-1,1)).flatten()
            
#             avg_score = (scores_if_anomaly + scores_ocsvm_anomaly) / 2
#             # Use threshold 0.5 (can be adjusted)
#             predictions = (avg_score > 0.5).astype(int)
#             return predictions