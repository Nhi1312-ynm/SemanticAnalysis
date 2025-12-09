"""
SCRIPT CHẠY TỰ ĐỘNG TẤT CẢ CÁC MÔ HÌNH SENTIMENT ANALYSIS
=========================================================
Chạy script này để thực hiện toàn bộ pipeline một lần.
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, classification_report, confusion_matrix,
                            silhouette_score, mean_squared_error, r2_score)
from sklearn.decomposition import TruncatedSVD
import re
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🚀 SENTIMENT ANALYSIS - CHẠY TỰ ĐỘNG TẤT CẢ MÔ HÌNH")
print("="*70)

# ============================================================
# BƯỚC 1: LOAD VÀ TIỀN XỬ LÝ DỮ LIỆU
# ============================================================
print("\n📌 BƯỚC 1: Load và tiền xử lý dữ liệu...")

# Load data
df = pd.read_csv('data/sentimentdataset.csv')
print(f"   Đã load {len(df)} samples")

# Clean text function
def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Clean sentiment labels
df['Sentiment'] = df['Sentiment'].str.strip().str.lower()

# Map sentiments
positive_words = ['positive', 'happy', 'joy', 'love', 'excitement', 'admiration', 
                  'gratitude', 'optimism', 'hope', 'enthusiasm', 'elation', 'contentment',
                  'euphoria', 'serenity', 'amusement', 'pride', 'relief', 'satisfaction']
negative_words = ['negative', 'sad', 'anger', 'fear', 'disgust', 'sadness', 'anxiety',
                  'frustration', 'disappointment', 'grief', 'loneliness', 'jealousy',
                  'embarrassment', 'despair', 'melancholy', 'pessimism', 'regret']

def map_to_binary(sentiment):
    sentiment = str(sentiment).lower().strip()
    if any(word in sentiment for word in positive_words):
        return 1
    elif any(word in sentiment for word in negative_words):
        return 0
    return -1  # Neutral/Unknown

def map_to_multiclass(sentiment):
    sentiment = str(sentiment).lower().strip()
    if any(word in sentiment for word in positive_words):
        return 2  # Positive
    elif any(word in sentiment for word in negative_words):
        return 0  # Negative
    return 1  # Neutral

# Apply preprocessing
df['cleaned_text'] = df['Text'].apply(clean_text)
df['binary_label'] = df['Sentiment'].apply(map_to_binary)
df['multiclass_label'] = df['Sentiment'].apply(map_to_multiclass)

# Remove empty texts
df = df[df['cleaned_text'].str.len() > 0]

print(f"   Sau tiền xử lý: {len(df)} samples")
print(f"   Binary labels: Neg={sum(df['binary_label']==0)}, Pos={sum(df['binary_label']==1)}")
print(f"   Multiclass: Neg={sum(df['multiclass_label']==0)}, Neu={sum(df['multiclass_label']==1)}, Pos={sum(df['multiclass_label']==2)}")

# ============================================================
# BƯỚC 2: TF-IDF VECTORIZATION
# ============================================================
print("\n📌 BƯỚC 2: TF-IDF Vectorization...")

vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, max_df=0.95)
X = vectorizer.fit_transform(df['cleaned_text'])
y_binary = df['binary_label'].values
y_multiclass = df['multiclass_label'].values
texts = df['cleaned_text'].values

print(f"   TF-IDF shape: {X.shape}")

# Save full data
with open('data/processed/full_tfidf.pkl', 'wb') as f:
    pickle.dump({'X': X, 'y_binary': y_binary, 'y_multiclass': y_multiclass, 'texts': texts}, f)

with open('data/processed/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

# Split data - Binary (chỉ lấy pos/neg)
mask_binary = y_binary >= 0
X_binary = X[mask_binary]
y_bin = y_binary[mask_binary]

X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
    X_binary, y_bin, test_size=0.2, random_state=42, stratify=y_bin
)

# Split data - Multiclass
X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
    X, y_multiclass, test_size=0.2, random_state=42, stratify=y_multiclass
)

# Save splits
with open('data/processed/train_data.pkl', 'wb') as f:
    pickle.dump({'X': X_train_bin, 'y_binary': y_train_bin, 
                 'X_multi': X_train_multi, 'y_multi': y_train_multi}, f)
    
with open('data/processed/test_data.pkl', 'wb') as f:
    pickle.dump({'X': X_test_bin, 'y_binary': y_test_bin,
                 'X_multi': X_test_multi, 'y_multi': y_test_multi}, f)

print("   ✅ Đã lưu dữ liệu tiền xử lý!")

# ============================================================
# BƯỚC 3: HUẤN LUYỆN VÀ ĐÁNH GIÁ CÁC MÔ HÌNH
# ============================================================
all_results = {}

# --- 3.1 LINEAR REGRESSION ---
print("\n📌 BƯỚC 3.1: Linear Regression...")
lr = LinearRegression()
lr.fit(X_train_bin.toarray(), y_train_bin)
y_pred_lr = lr.predict(X_test_bin.toarray())
y_pred_lr_class = (y_pred_lr > 0.5).astype(int)

lr_results = {
    'binary': {
        'Accuracy': accuracy_score(y_test_bin, y_pred_lr_class),
        'Precision': precision_score(y_test_bin, y_pred_lr_class, zero_division=0),
        'Recall': recall_score(y_test_bin, y_pred_lr_class, zero_division=0),
        'F1-Score': f1_score(y_test_bin, y_pred_lr_class, zero_division=0)
    }
}
all_results['Linear Regression'] = lr_results
with open('results/linear_regression_results.pkl', 'wb') as f:
    pickle.dump(lr_results, f)
print(f"   Accuracy: {lr_results['binary']['Accuracy']:.4f}")

# --- 3.2 LOGISTIC REGRESSION ---
print("\n📌 BƯỚC 3.2: Logistic Regression...")
# Binary
log_bin = LogisticRegression(max_iter=1000, random_state=42)
log_bin.fit(X_train_bin, y_train_bin)
y_pred_log_bin = log_bin.predict(X_test_bin)

# Multiclass
log_multi = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial')
log_multi.fit(X_train_multi, y_train_multi)
y_pred_log_multi = log_multi.predict(X_test_multi)

log_results = {
    'binary': {
        'Accuracy': accuracy_score(y_test_bin, y_pred_log_bin),
        'Precision': precision_score(y_test_bin, y_pred_log_bin, zero_division=0),
        'Recall': recall_score(y_test_bin, y_pred_log_bin, zero_division=0),
        'F1-Score': f1_score(y_test_bin, y_pred_log_bin, zero_division=0)
    },
    'multiclass': {
        'Accuracy': accuracy_score(y_test_multi, y_pred_log_multi),
        'Precision': precision_score(y_test_multi, y_pred_log_multi, average='weighted', zero_division=0),
        'Recall': recall_score(y_test_multi, y_pred_log_multi, average='weighted', zero_division=0),
        'F1-Score': f1_score(y_test_multi, y_pred_log_multi, average='weighted', zero_division=0)
    }
}
all_results['Logistic Regression'] = log_results
with open('results/logistic_regression_results.pkl', 'wb') as f:
    pickle.dump(log_results, f)
print(f"   Binary Accuracy: {log_results['binary']['Accuracy']:.4f}")
print(f"   Multiclass Accuracy: {log_results['multiclass']['Accuracy']:.4f}")

# --- 3.3 NAIVE BAYES ---
print("\n📌 BƯỚC 3.3: Naive Bayes...")
# Binary
nb_bin = MultinomialNB()
nb_bin.fit(X_train_bin, y_train_bin)
y_pred_nb_bin = nb_bin.predict(X_test_bin)

# Multiclass
nb_multi = MultinomialNB()
nb_multi.fit(X_train_multi, y_train_multi)
y_pred_nb_multi = nb_multi.predict(X_test_multi)

nb_results = {
    'binary': {
        'Accuracy': accuracy_score(y_test_bin, y_pred_nb_bin),
        'Precision': precision_score(y_test_bin, y_pred_nb_bin, zero_division=0),
        'Recall': recall_score(y_test_bin, y_pred_nb_bin, zero_division=0),
        'F1-Score': f1_score(y_test_bin, y_pred_nb_bin, zero_division=0)
    },
    'multiclass': {
        'Accuracy': accuracy_score(y_test_multi, y_pred_nb_multi),
        'Precision': precision_score(y_test_multi, y_pred_nb_multi, average='weighted', zero_division=0),
        'Recall': recall_score(y_test_multi, y_pred_nb_multi, average='weighted', zero_division=0),
        'F1-Score': f1_score(y_test_multi, y_pred_nb_multi, average='weighted', zero_division=0)
    }
}
all_results['Naive Bayes'] = nb_results
with open('results/naive_bayes_results.pkl', 'wb') as f:
    pickle.dump(nb_results, f)
print(f"   Binary Accuracy: {nb_results['binary']['Accuracy']:.4f}")
print(f"   Multiclass Accuracy: {nb_results['multiclass']['Accuracy']:.4f}")

# --- 3.4 SOFTMAX REGRESSION ---
print("\n📌 BƯỚC 3.4: Softmax Regression...")
softmax = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial', solver='lbfgs')
softmax.fit(X_train_multi, y_train_multi)
y_pred_softmax = softmax.predict(X_test_multi)

softmax_results = {
    'multiclass': {
        'Accuracy': accuracy_score(y_test_multi, y_pred_softmax),
        'Precision': precision_score(y_test_multi, y_pred_softmax, average='weighted', zero_division=0),
        'Recall': recall_score(y_test_multi, y_pred_softmax, average='weighted', zero_division=0),
        'F1-Score': f1_score(y_test_multi, y_pred_softmax, average='weighted', zero_division=0)
    }
}
all_results['Softmax Regression'] = softmax_results
with open('results/softmax_results.pkl', 'wb') as f:
    pickle.dump(softmax_results, f)
print(f"   Multiclass Accuracy: {softmax_results['multiclass']['Accuracy']:.4f}")

# --- 3.5 K-MEANS CLUSTERING ---
print("\n📌 BƯỚC 3.5: K-Means Clustering...")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X)

kmeans_results = {
    'K': 3,
    'Silhouette Score': silhouette_score(X, cluster_labels),
    'Inertia': kmeans.inertia_
}
with open('results/kmeans_results.pkl', 'wb') as f:
    pickle.dump(kmeans_results, f)
print(f"   Silhouette Score: {kmeans_results['Silhouette Score']:.4f}")

# ============================================================
# BƯỚC 4: TỔNG HỢP KẾT QUẢ
# ============================================================
print("\n" + "="*70)
print("📊 BẢNG TỔNG HỢP KẾT QUẢ")
print("="*70)

# Binary Results
print("\n--- BINARY CLASSIFICATION (Positive vs Negative) ---")
print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
print("-"*70)
for model_name in ['Linear Regression', 'Logistic Regression', 'Naive Bayes']:
    if 'binary' in all_results[model_name]:
        r = all_results[model_name]['binary']
        print(f"{model_name:<25} {r['Accuracy']:>10.4f} {r['Precision']:>10.4f} {r['Recall']:>10.4f} {r['F1-Score']:>10.4f}")

# Multiclass Results
print("\n--- MULTICLASS CLASSIFICATION (Negative/Neutral/Positive) ---")
print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
print("-"*70)
for model_name in ['Logistic Regression', 'Naive Bayes', 'Softmax Regression']:
    if 'multiclass' in all_results[model_name]:
        r = all_results[model_name]['multiclass']
        print(f"{model_name:<25} {r['Accuracy']:>10.4f} {r['Precision']:>10.4f} {r['Recall']:>10.4f} {r['F1-Score']:>10.4f}")

# ============================================================
# BƯỚC 5: TẠO BIỂU ĐỒ SO SÁNH
# ============================================================
print("\n📌 BƯỚC 5: Tạo biểu đồ so sánh...")

# Biểu đồ Binary
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

models_bin = ['Linear Regression', 'Logistic Regression', 'Naive Bayes']
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(models_bin))
width = 0.2

for i, metric in enumerate(metrics):
    values = [all_results[m]['binary'][metric] for m in models_bin]
    axes[0].bar(x + i*width, values, width, label=metric)

axes[0].set_xlabel('Model')
axes[0].set_ylabel('Score')
axes[0].set_title('Binary Classification Comparison')
axes[0].set_xticks(x + width*1.5)
axes[0].set_xticklabels(models_bin, rotation=15)
axes[0].legend()
axes[0].set_ylim(0, 1.1)

# Biểu đồ Multiclass
models_multi = ['Logistic Regression', 'Naive Bayes', 'Softmax Regression']
x = np.arange(len(models_multi))

for i, metric in enumerate(metrics):
    values = [all_results[m]['multiclass'][metric] for m in models_multi]
    axes[1].bar(x + i*width, values, width, label=metric)

axes[1].set_xlabel('Model')
axes[1].set_ylabel('Score')
axes[1].set_title('Multiclass Classification Comparison')
axes[1].set_xticks(x + width*1.5)
axes[1].set_xticklabels(models_multi, rotation=15)
axes[1].legend()
axes[1].set_ylim(0, 1.1)

plt.tight_layout()
plt.savefig('results/model_comparison.png', dpi=150, bbox_inches='tight')
print("   ✅ Đã lưu biểu đồ: results/model_comparison.png")

# Lưu kết quả cuối cùng
with open('results/final_comparison.pkl', 'wb') as f:
    pickle.dump(all_results, f)

print("\n" + "="*70)
print("🎉 HOÀN THÀNH! Tất cả kết quả đã được lưu trong thư mục 'results/'")
print("="*70)
print("\n📁 Files đã tạo:")
print("   - data/processed/full_tfidf.pkl")
print("   - data/processed/train_data.pkl") 
print("   - data/processed/test_data.pkl")
print("   - results/linear_regression_results.pkl")
print("   - results/logistic_regression_results.pkl")
print("   - results/naive_bayes_results.pkl")
print("   - results/softmax_results.pkl")
print("   - results/kmeans_results.pkl")
print("   - results/model_comparison.png")
print("   - results/final_comparison.pkl")
print("\n💡 Bạn có thể mở các notebooks để xem chi tiết từng mô hình!")
