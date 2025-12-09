# 🎯 SENTIMENT ANALYSIS PROJECT
## Bài tập cuối kỳ môn Nhập môn Học máy - Đại học Quy Nhơn

---

## 📋 YÊU CẦU HỆ THỐNG

### ✅ Python Version
- **Python 3.8 - 3.11** (khuyến nghị **Python 3.10**)
- ⚠️ **KHÔNG dùng Python 3.12+** (TensorFlow chưa hỗ trợ đầy đủ)

### ✅ Hệ điều hành
- Windows 10/11
- macOS
- Linux (Ubuntu, etc.)

### ✅ RAM tối thiểu
- 4GB RAM (khuyến nghị 8GB)

---

## 🚀 HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY

### Bước 1: Cài đặt Python
Tải Python từ: https://www.python.org/downloads/
- Chọn phiên bản **3.10.x** hoặc **3.11.x**
- ☑️ **QUAN TRỌNG:** Tick vào **"Add Python to PATH"** khi cài đặt

### Bước 2: Giải nén project
Giải nén file `SentimentAnalysis.zip` vào thư mục bất kỳ

### Bước 3: Mở Terminal/Command Prompt
**Windows:** Nhấn `Win + R`, gõ `cmd`, Enter
```bash
cd đường_dẫn_tới_thư_mục\SentimentAnalysis
```
Ví dụ: `cd D:\SentimentAnalysis`

### Bước 4: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

Hoặc cài thủ công:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk tabulate tensorflow jupyter
```

### Bước 5: Chạy project

**🔹 Cách 1 - Chạy script tự động (KHUYẾN NGHỊ - NHANH NHẤT):**
```bash
python run_all.py
python run_deep_learning.py
```

**🔹 Cách 2 - Chạy từng notebook (xem chi tiết):**
```bash
jupyter notebook
```
Sau đó mở từng file trong thư mục `notebooks/` theo thứ tự 01 → 09

---

## 📁 CẤU TRÚC THƯ MỤC

```
SentimentAnalysis/
├── 📂 data/
│   ├── sentimentdataset.csv      # Dataset gốc từ Kaggle (732 samples)
│   └── 📂 processed/             # Dữ liệu đã tiền xử lý (tự động tạo)
│
├── 📂 notebooks/                 # 9 Jupyter Notebooks chi tiết
│   ├── 01_Introduction_EDA.ipynb       # Giới thiệu + Khám phá dữ liệu
│   ├── 02_Preprocessing.ipynb          # Tiền xử lý văn bản
│   ├── 03_Linear_Regression.ipynb      # Hồi quy tuyến tính
│   ├── 04_Logistic_Regression.ipynb    # Hồi quy logistic
│   ├── 05_Naive_Bayes.ipynb            # Naive Bayes
│   ├── 06_Softmax_Regression.ipynb     # Softmax (Multiclass)
│   ├── 07_KMeans_Clustering.ipynb      # K-Means Clustering
│   ├── 08_Deep_Learning.ipynb          # Neural Network
│   └── 09_Model_Comparison.ipynb       # So sánh tất cả models
│
├── 📂 results/                   # Kết quả & biểu đồ (tự động tạo)
│   ├── model_comparison.png
│   ├── deep_learning_history.png
│   └── *.pkl (kết quả từng model)
│
├── 📂 src/                       # Source code Python
│   ├── preprocessing.py          # Hàm tiền xử lý
│   ├── models.py                 # Các class mô hình
│   └── evaluation.py             # Hàm đánh giá
│
├── run_all.py                    # ⭐ Script chạy tất cả models (trừ DL)
├── run_deep_learning.py          # ⭐ Script chạy Neural Network
├── requirements.txt              # Danh sách thư viện
└── README.md                     # File hướng dẫn này
```

---

## 📊 KẾT QUẢ CÁC MÔ HÌNH

| Mô hình | Binary Accuracy | Multiclass Accuracy | F1-Score |
|---------|-----------------|---------------------|----------|
| **Linear Regression** | **85.29%** | - | 90.74% |
| Naive Bayes | 77.94% | 68.71% | 87.39% |
| Logistic Regression | 76.47% | 68.71% | 86.67% |
| Softmax Regression | - | 68.71% | 63.85% |
| Neural Network | 76.47% | 68.03% | 86.67% |
| K-Means | Silhouette: 0.006 | - | - |

---

## ⚠️ XỬ LÝ LỖI THƯỜNG GẶP

### 1. Lỗi "python không được nhận dạng"
→ Cài lại Python và tick **"Add Python to PATH"**

### 2. Lỗi "No module named xxx"
```bash
pip install tên_module
```

### 3. Lỗi TensorFlow
```bash
pip uninstall tensorflow
pip install tensorflow==2.15.0
```

### 4. Lỗi khi chạy Deep Learning (máy yếu)
→ Bỏ qua `run_deep_learning.py`, chỉ chạy `run_all.py` là đủ

### 5. Jupyter notebook không mở
```bash
pip install jupyter notebook
jupyter notebook
```

### 6. Lỗi encoding tiếng Việt
→ Đảm bảo terminal dùng UTF-8

---

## 💡 MẸO

1. **Muốn xem nhanh kết quả?** 
   → Chạy `python run_all.py`

2. **Muốn hiểu chi tiết từng model?**
   → Mở notebooks từ 01-09

3. **Máy không có GPU?**
   → Deep Learning sẽ chạy trên CPU (chậm hơn nhưng vẫn OK)

4. **Muốn thay dataset khác?**
   → Thay file `data/sentimentdataset.csv` (giữ nguyên format)

---

## 📚 NỘI DUNG BÁO CÁO

### I. Bài toán
- Sentiment Analysis (Phân tích cảm xúc)
- Phân loại văn bản → Positive / Negative / Neutral

### II. Mô hình
- Linear Regression
- Logistic Regression  
- Naive Bayes
- Softmax Regression
- K-Means Clustering
- Neural Network (Deep Learning)

### III. Thực nghiệm
1. **Dữ liệu:** Social Media Sentiments (Kaggle) - 732 samples
2. **Cài đặt:** TF-IDF + sklearn + TensorFlow
3. **Kết quả:** So sánh Accuracy, Precision, Recall, F1-score

---

## 👨‍🎓 THÔNG TIN

- **Môn học:** Nhập môn Học máy
- **Trường:** Đại học Quy Nhơn
- **Chủ đề:** Sentiment Analysis (Opinion Mining)
- **Dataset:** Social Media Sentiments Analysis Dataset (Kaggle)

---

## ✅ CHECKLIST TRƯỚC KHI CHẠY

- [ ] Python 3.8-3.11 đã cài đặt
- [ ] Đã chạy `pip install -r requirements.txt`
- [ ] Đang ở đúng thư mục SentimentAnalysis
- [ ] File `data/sentimentdataset.csv` tồn tại

**Kiểm tra:**
```bash
python --version
pip --version
```
