"""
Models module for Sentiment Analysis
Các mô hình Machine Learning
"""

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class SentimentLinearRegression:
    """
    Linear Regression cho Sentiment Analysis
    Dự đoán sentiment score liên tục
    """
    def __init__(self, alpha=1.0):
        self.model = Ridge(alpha=alpha)
        self.name = "Linear Regression (Ridge)"
    
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_class(self, X, thresholds=(0.5, 1.5)):
        """
        Chuyển đổi score liên tục thành class
        thresholds: (t1, t2) để phân ngưỡng
        - score < t1: Negative (0)
        - t1 <= score < t2: Neutral (1)
        - score >= t2: Positive (2)
        """
        scores = self.predict(X)
        classes = np.zeros(len(scores), dtype=int)
        classes[scores >= thresholds[1]] = 2
        classes[(scores >= thresholds[0]) & (scores < thresholds[1])] = 1
        return classes


class SentimentLogisticRegression:
    """
    Logistic Regression cho phân loại cảm xúc
    - Binary: 2 classes (Positive/Negative)
    - Multiclass: 3+ classes
    """
    def __init__(self, C=1.0, max_iter=1000, multi_class='auto'):
        self.model = LogisticRegression(
            C=C, 
            max_iter=max_iter,
            multi_class=multi_class,
            solver='lbfgs',
            random_state=42
        )
        self.name = "Logistic Regression"
    
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)


class SentimentNaiveBayes:
    """
    Naive Bayes cho phân loại cảm xúc
    - MultinomialNB cho TF-IDF/Count features
    """
    def __init__(self, alpha=1.0):
        self.model = MultinomialNB(alpha=alpha)
        self.name = "Naive Bayes (Multinomial)"
    
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)


class SentimentSoftmax:
    """
    Softmax Regression (Multinomial Logistic Regression)
    Cho bài toán phân loại đa lớp
    """
    def __init__(self, C=1.0, max_iter=1000):
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            multi_class='multinomial',
            solver='lbfgs',
            random_state=42
        )
        self.name = "Softmax Regression"
    
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Trả về xác suất Softmax cho mỗi class
        P(y=k|x) = exp(w_k^T x) / sum_j(exp(w_j^T x))
        """
        return self.model.predict_proba(X)


class SentimentSVM:
    """
    Support Vector Machine cho phân loại cảm xúc
    """
    def __init__(self, C=1.0, kernel='linear'):
        self.model = SVC(
            C=C,
            kernel=kernel,
            probability=True,
            random_state=42
        )
        self.name = f"SVM ({kernel})"
    
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)


class SentimentRandomForest:
    """
    Random Forest cho phân loại cảm xúc
    """
    def __init__(self, n_estimators=100, max_depth=None):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        self.name = "Random Forest"
    
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)


class SentimentKMeans:
    """
    K-Means Clustering cho phân cụm cảm xúc
    Thuật toán không giám sát
    """
    def __init__(self, n_clusters=3, random_state=42):
        self.model = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10
        )
        self.scaler = StandardScaler(with_mean=False)
        self.name = f"K-Means (k={n_clusters})"
    
    def fit(self, X):
        # Chuẩn hóa dữ liệu
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        return self
    
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_cluster_centers(self):
        return self.model.cluster_centers_
    
    def get_inertia(self):
        """SSE - Sum of Squared Errors"""
        return self.model.inertia_


def build_simple_neural_network(input_dim, num_classes=3):
    """
    Xây dựng mạng Neural Network đơn giản với TensorFlow/Keras
    Foundations of Deep Learning
    """
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
        from tensorflow.keras.optimizers import Adam
        
        model = Sequential([
            # Input layer
            Dense(256, activation='relu', input_dim=input_dim),
            BatchNormalization(),
            Dropout(0.3),
            
            # Hidden layer 1
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            # Hidden layer 2
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            # Output layer
            Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    except ImportError:
        print("TensorFlow not installed. Please run: pip install tensorflow")
        return None


class SentimentNeuralNetwork:
    """
    Neural Network wrapper cho Sentiment Analysis
    """
    def __init__(self, input_dim, num_classes=3, epochs=50, batch_size=32):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = build_simple_neural_network(input_dim, num_classes)
        self.scaler = StandardScaler(with_mean=False)
        self.name = "Neural Network (Deep Learning)"
        self.history = None
    
    def fit(self, X, y, validation_data=None, verbose=1):
        if self.model is None:
            return self
        
        # Chuyển sparse matrix thành dense nếu cần
        if hasattr(X, 'toarray'):
            X = X.toarray()
        
        # Chuẩn hóa
        X_scaled = self.scaler.fit_transform(X)
        
        # Chuẩn bị validation data
        val_data = None
        if validation_data is not None:
            X_val, y_val = validation_data
            if hasattr(X_val, 'toarray'):
                X_val = X_val.toarray()
            X_val_scaled = self.scaler.transform(X_val)
            val_data = (X_val_scaled, y_val)
        
        self.history = self.model.fit(
            X_scaled, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=val_data,
            verbose=verbose
        )
        return self
    
    def predict(self, X):
        if self.model is None:
            return np.zeros(X.shape[0])
        
        if hasattr(X, 'toarray'):
            X = X.toarray()
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled, verbose=0)
        return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X):
        if self.model is None:
            return np.zeros((X.shape[0], self.num_classes))
        
        if hasattr(X, 'toarray'):
            X = X.toarray()
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled, verbose=0)


if __name__ == "__main__":
    # Test models
    print("Models module loaded successfully!")
    print("Available models:")
    print("- SentimentLinearRegression")
    print("- SentimentLogisticRegression")
    print("- SentimentNaiveBayes")
    print("- SentimentSoftmax")
    print("- SentimentSVM")
    print("- SentimentRandomForest")
    print("- SentimentKMeans")
    print("- SentimentNeuralNetwork")
