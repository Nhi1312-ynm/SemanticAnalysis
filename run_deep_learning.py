"""
DEEP LEARNING - NEURAL NETWORK CHO SENTIMENT ANALYSIS
"""
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🧠 DEEP LEARNING - NEURAL NETWORK")
print("="*70)

# Import TensorFlow
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

print(f"TensorFlow version: {tf.__version__}")

# Load dữ liệu
print("\n📌 Loading data...")
with open('data/processed/full_tfidf.pkl', 'rb') as f:
    data = pickle.load(f)

X = data['X'].toarray()
y_multiclass = data['y_multiclass']
y_binary = data['y_binary']

# Binary data
mask = y_binary >= 0
X_bin = X[mask]
y_bin = y_binary[mask]

print(f"   Full data: {X.shape}")
print(f"   Binary data: {X_bin.shape}")

# Split Multiclass
X_train, X_test, y_train, y_test = train_test_split(
    X, y_multiclass, test_size=0.2, random_state=42, stratify=y_multiclass
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# Split Binary
X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
    X_bin, y_bin, test_size=0.2, random_state=42, stratify=y_bin
)
X_train_bin, X_val_bin, y_train_bin, y_val_bin = train_test_split(
    X_train_bin, y_train_bin, test_size=0.2, random_state=42
)

print(f"   Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

# ============================================================
# MULTICLASS NEURAL NETWORK
# ============================================================
print("\n📌 Training Multiclass Neural Network...")

model = Sequential([
    Dense(256, activation='relu', input_dim=X_train.shape[1]),
    BatchNormalization(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# Train
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[EarlyStopping(patience=10, restore_best_weights=True, verbose=1)],
    verbose=1
)

# Evaluate
y_pred_multi = np.argmax(model.predict(X_test), axis=1)
multi_acc = accuracy_score(y_test, y_pred_multi)
multi_prec = precision_score(y_test, y_pred_multi, average='weighted', zero_division=0)
multi_rec = recall_score(y_test, y_pred_multi, average='weighted', zero_division=0)
multi_f1 = f1_score(y_test, y_pred_multi, average='weighted', zero_division=0)

print("\n" + "="*50)
print("📊 MULTICLASS RESULTS")
print("="*50)
print(classification_report(y_test, y_pred_multi, target_names=['Negative', 'Neutral', 'Positive']))

# ============================================================
# BINARY NEURAL NETWORK
# ============================================================
print("\n📌 Training Binary Neural Network...")

model_bin = Sequential([
    Dense(256, activation='relu', input_dim=X_train_bin.shape[1]),
    BatchNormalization(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

model_bin.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_bin = model_bin.fit(
    X_train_bin, y_train_bin,
    epochs=50,
    batch_size=32,
    validation_data=(X_val_bin, y_val_bin),
    callbacks=[EarlyStopping(patience=10, restore_best_weights=True, verbose=1)],
    verbose=1
)

# Evaluate
y_pred_bin = (model_bin.predict(X_test_bin) > 0.5).astype(int).flatten()
bin_acc = accuracy_score(y_test_bin, y_pred_bin)
bin_prec = precision_score(y_test_bin, y_pred_bin, zero_division=0)
bin_rec = recall_score(y_test_bin, y_pred_bin, zero_division=0)
bin_f1 = f1_score(y_test_bin, y_pred_bin, zero_division=0)

print("\n" + "="*50)
print("📊 BINARY RESULTS")
print("="*50)
print(classification_report(y_test_bin, y_pred_bin, target_names=['Negative', 'Positive']))

# ============================================================
# SAVE RESULTS
# ============================================================
dl_results = {
    'Model': 'Neural Network',
    'binary': {
        'Accuracy': bin_acc,
        'Precision': bin_prec,
        'Recall': bin_rec,
        'F1-Score': bin_f1
    },
    'multiclass': {
        'Accuracy': multi_acc,
        'Precision': multi_prec,
        'Recall': multi_rec,
        'F1-Score': multi_f1
    }
}

with open('results/deep_learning_results.pkl', 'wb') as f:
    pickle.dump(dl_results, f)

# Plot training history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history['accuracy'], label='Train')
axes[0].plot(history.history['val_accuracy'], label='Validation')
axes[0].set_title('Multiclass - Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].legend()

axes[1].plot(history.history['loss'], label='Train')
axes[1].plot(history.history['val_loss'], label='Validation')
axes[1].set_title('Multiclass - Loss')
axes[1].set_xlabel('Epoch')
axes[1].legend()

plt.tight_layout()
plt.savefig('results/deep_learning_history.png', dpi=150)
print("\n✅ Đã lưu biểu đồ: results/deep_learning_history.png")

# Final Summary
print("\n" + "="*70)
print("📊 TỔNG KẾT NEURAL NETWORK")
print("="*70)
print(f"\n🔹 BINARY CLASSIFICATION:")
print(f"   Accuracy:  {bin_acc:.4f}")
print(f"   Precision: {bin_prec:.4f}")
print(f"   Recall:    {bin_rec:.4f}")
print(f"   F1-Score:  {bin_f1:.4f}")

print(f"\n🔹 MULTICLASS CLASSIFICATION:")
print(f"   Accuracy:  {multi_acc:.4f}")
print(f"   Precision: {multi_prec:.4f}")
print(f"   Recall:    {multi_rec:.4f}")
print(f"   F1-Score:  {multi_f1:.4f}")

print("\n✅ Đã lưu kết quả: results/deep_learning_results.pkl")
print("="*70)
