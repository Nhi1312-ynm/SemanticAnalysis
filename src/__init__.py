"""
Sentiment Analysis Package
"""

from .preprocessing import (
    clean_text, 
    preprocess_text, 
    load_and_preprocess_data,
    prepare_features_tfidf,
    prepare_features_count
)

from .models import (
    SentimentLinearRegression,
    SentimentLogisticRegression,
    SentimentNaiveBayes,
    SentimentSoftmax,
    SentimentSVM,
    SentimentRandomForest,
    SentimentKMeans,
    SentimentNeuralNetwork
)

from .evaluation import (
    calculate_classification_metrics,
    calculate_regression_metrics,
    calculate_clustering_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_all_metrics_comparison,
    compare_models
)

__version__ = "1.0.0"
__author__ = "Sinh viên SP Tin K45 - ĐH Quy Nhơn"
