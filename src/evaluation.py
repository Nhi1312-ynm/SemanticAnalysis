"""
Evaluation module for Sentiment Analysis
Đánh giá và so sánh các mô hình
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score, adjusted_rand_score
)
from sklearn.preprocessing import label_binarize


def calculate_classification_metrics(y_true, y_pred, average='weighted'):
    """
    Tính các độ đo cho bài toán phân loại:
    - Accuracy
    - Precision
    - Recall
    - F1-score
    """
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'Recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'F1-score': f1_score(y_true, y_pred, average=average, zero_division=0)
    }
    return metrics


def calculate_regression_metrics(y_true, y_pred):
    """
    Tính các độ đo cho bài toán hồi quy:
    - MSE (Mean Squared Error)
    - RMSE (Root Mean Squared Error)
    - MAE (Mean Absolute Error)
    - R² Score
    """
    metrics = {
        'MSE': mean_squared_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred)
    }
    return metrics


def calculate_clustering_metrics(X, labels, y_true=None):
    """
    Tính các độ đo cho bài toán phân cụm:
    - Silhouette Score
    - Adjusted Rand Index (nếu có nhãn thực)
    """
    metrics = {
        'Silhouette Score': silhouette_score(X, labels)
    }
    if y_true is not None:
        metrics['Adjusted Rand Index'] = adjusted_rand_score(y_true, labels)
    return metrics


def plot_confusion_matrix(y_true, y_pred, labels=None, title='Confusion Matrix', 
                          figsize=(8, 6), cmap='Blues'):
    """
    Vẽ Confusion Matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=labels if labels else np.unique(y_true),
                yticklabels=labels if labels else np.unique(y_true))
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    return plt.gcf()


def plot_model_comparison(results_df, metric='F1-score', figsize=(10, 6)):
    """
    Vẽ biểu đồ so sánh các mô hình
    """
    plt.figure(figsize=figsize)
    
    colors = sns.color_palette("husl", len(results_df))
    bars = plt.bar(results_df['Model'], results_df[metric], color=colors)
    
    # Thêm giá trị lên các cột
    for bar, val in zip(bars, results_df[metric]):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.title(f'Model Comparison by {metric}')
    plt.xlabel('Model')
    plt.ylabel(metric)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.1)
    plt.tight_layout()
    return plt.gcf()


def plot_all_metrics_comparison(results_df, figsize=(12, 6)):
    """
    Vẽ biểu đồ so sánh tất cả các độ đo
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score']
    x = np.arange(len(results_df))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for i, metric in enumerate(metrics):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, results_df[metric], width, label=metric)
    
    ax.set_xlabel('Model')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison - All Metrics')
    ax.set_xticks(x)
    ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    return fig


def plot_training_history(history, figsize=(12, 4)):
    """
    Vẽ biểu đồ training history cho Neural Network
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Loss
    axes[0].plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    
    # Accuracy
    axes[1].plot(history.history['accuracy'], label='Training Accuracy')
    if 'val_accuracy' in history.history:
        axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[1].set_title('Model Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    
    plt.tight_layout()
    return fig


def plot_kmeans_elbow(X, k_range=range(2, 11), figsize=(10, 4)):
    """
    Vẽ biểu đồ Elbow Method cho K-Means
    """
    from sklearn.cluster import KMeans
    
    inertias = []
    silhouettes = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X, kmeans.labels_))
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Elbow plot
    axes[0].plot(k_range, inertias, 'bo-')
    axes[0].set_xlabel('Number of Clusters (k)')
    axes[0].set_ylabel('Inertia (SSE)')
    axes[0].set_title('Elbow Method')
    
    # Silhouette plot
    axes[1].plot(k_range, silhouettes, 'go-')
    axes[1].set_xlabel('Number of Clusters (k)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Silhouette Score vs k')
    
    plt.tight_layout()
    return fig, inertias, silhouettes


def plot_cluster_distribution(labels, y_true=None, figsize=(10, 4)):
    """
    Vẽ phân phối các cluster
    """
    fig, axes = plt.subplots(1, 2 if y_true is not None else 1, figsize=figsize)
    
    if y_true is None:
        axes = [axes]
    
    # Cluster distribution
    unique, counts = np.unique(labels, return_counts=True)
    axes[0].bar(unique, counts, color=sns.color_palette("husl", len(unique)))
    axes[0].set_xlabel('Cluster')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Cluster Distribution')
    
    # Cluster vs True labels
    if y_true is not None:
        cross_tab = pd.crosstab(labels, y_true)
        cross_tab.plot(kind='bar', ax=axes[1], colormap='viridis')
        axes[1].set_xlabel('Cluster')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Cluster vs True Labels')
        axes[1].legend(title='True Label')
    
    plt.tight_layout()
    return fig


def generate_classification_report(y_true, y_pred, target_names=None):
    """
    Tạo báo cáo phân loại chi tiết
    """
    report = classification_report(y_true, y_pred, target_names=target_names, 
                                   output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    return report_df


def compare_models(models_results):
    """
    So sánh và tổng hợp kết quả của các mô hình
    
    Parameters:
    -----------
    models_results : dict
        Dictionary với key là tên model, value là dict các metrics
    
    Returns:
    --------
    pd.DataFrame : Bảng so sánh các mô hình
    """
    results_list = []
    for model_name, metrics in models_results.items():
        result = {'Model': model_name}
        result.update(metrics)
        results_list.append(result)
    
    results_df = pd.DataFrame(results_list)
    
    # Sắp xếp theo F1-score
    if 'F1-score' in results_df.columns:
        results_df = results_df.sort_values('F1-score', ascending=False)
    
    return results_df


if __name__ == "__main__":
    # Test evaluation functions
    print("Evaluation module loaded successfully!")
    
    # Sample test
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    y_pred = np.array([0, 1, 1, 0, 1, 2, 1, 1, 2, 0])
    
    metrics = calculate_classification_metrics(y_true, y_pred)
    print("\nSample metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
