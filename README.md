# 🎯 ĐỒ ÁN CUỐI KỲ: ỨNG DỤNG HỌC MÁY TRONG PHÂN TÍCH CẢM XÚC

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange?logo=tensorflow)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-green?logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-success)

**Môn học:** Nhập môn Học máy  
**Chủ đề:** Sentiment Analysis (Opinion Mining)  
**Trường:** Đại học Quy Nhơn

</div>

---

## 👨‍🎓 THÔNG TIN SINH VIÊN

| Thông tin | Chi tiết |
|-----------|----------|
| **Họ và tên** | Đoàn Nguyễn Hìu Nhi |
| **Mã sinh viên** | 4551130008 |
| **Lớp** | Sư phạm Tin học K45 |
| **Khoa** | Khoa Sư phạm – Trường Đại học Quy Nhơn |
| **GVHD** | TS. Lê Quang Hùng |

---

## 📋 MỤC LỤC

1. [Giới thiệu bài toán](#-i-giới-thiệu-bài-toán)
2. [Các mô hình sử dụng](#-ii-các-mô-hình-sử-dụng)
3. [Thực nghiệm](#-iii-thực-nghiệm)
4. [Kết quả](#-iv-kết-quả)
5. [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
6. [Hướng dẫn cài đặt và chạy](#-hướng-dẫn-cài-đặt-và-chạy)

---

## 📖 I. GIỚI THIỆU BÀI TOÁN

### 1.1. Sentiment Analysis là gì?

**Sentiment Analysis** (Phân tích cảm xúc) hay còn gọi là **Opinion Mining** là một lĩnh vực con của Xử lý Ngôn ngữ Tự nhiên (NLP), tập trung vào việc xác định và trích xuất thông tin chủ quan từ văn bản.

### 1.2. Tại sao Sentiment Analysis quan trọng?

- 📊 **Thương mại điện tử:** Phân tích đánh giá sản phẩm
- 📱 **Mạng xã hội:** Theo dõi phản hồi của người dùng
- 🏢 **Doanh nghiệp:** Đánh giá mức độ hài lòng khách hàng
- 📰 **Truyền thông:** Phân tích xu hướng dư luận

### 1.3. Phát biểu bài toán

| Thành phần | Mô tả |
|------------|-------|
| **Input** | Văn bản bài đăng mạng xã hội (Text) |
| **Output** | Nhãn cảm xúc: Positive / Negative / Neutral |
| **Phương pháp** | Machine Learning + Deep Learning |

---

## 🤖 II. CÁC MÔ HÌNH SỬ DỤNG

### 2.1. Mô hình Supervised Learning

| # | Mô hình | Mô tả | Notebook |
|---|---------|-------|----------|
| 1 | **Linear Regression** | Dự đoán sentiment score liên tục, sử dụng threshold để phân loại | `03_Linear_Regression.ipynb` |
| 2 | **Logistic Regression** | Phân loại nhị phân (Binary), sử dụng hàm Sigmoid | `04_Logistic_Regression.ipynb` |
| 3 | **Naive Bayes** | Multinomial Naive Bayes, dựa trên định lý Bayes | `05_Naive_Bayes.ipynb` |
| 4 | **Softmax Regression** | Mở rộng Logistic cho bài toán đa lớp (Multiclass) | `06_Softmax_Regression.ipynb` |

### 2.2. Mô hình Unsupervised Learning

| # | Mô hình | Mô tả | Notebook |
|---|---------|-------|----------|
| 5 | **K-Means Clustering** | Phân cụm không giám sát, tìm K nhóm tương tự | `07_KMeans_Clustering.ipynb` |

### 2.3. Deep Learning

| # | Mô hình | Mô tả | Notebook |
|---|---------|-------|----------|
| 6 | **Neural Network** | Mạng nơ-ron nhiều lớp với ReLU, Dropout, BatchNorm | `08_Deep_Learning.ipynb` |

### 2.4. Công thức toán học chính

**Logistic Regression (Sigmoid):**
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**Softmax Function:**
$$P(y=k|x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

**Naive Bayes:**
$$P(y|x_1,...,x_n) = \frac{P(y) \prod_{i=1}^{n} P(x_i|y)}{P(x_1,...,x_n)}$$

---

## 🔬 III. THỰC NGHIỆM

### 3.1. Dữ liệu

| Thông tin | Chi tiết |
|-----------|----------|
| **Nguồn** | Kaggle - Social Media Sentiments Analysis Dataset |
| **Link** | https://www.kaggle.com/datasets/kashishparmar02/social-media-sentiments-analysis-dataset |
| **Số mẫu** | 732 samples |
| **Các cột** | Text, Sentiment, Timestamp, User, Platform, Hashtags, Retweets, Likes, Country, Year, Month, Day, Hour |

### 3.2. Tiền xử lý dữ liệu (Preprocessing)

1. **Làm sạch văn bản:**
   - Chuyển về chữ thường
   - Xóa URL, mentions, hashtags
   - Xóa ký tự đặc biệt, số
   - Xóa khoảng trắng thừa

2. **Trích xuất đặc trưng:**
   - **TF-IDF Vectorization**
   - `max_features=3000`
   - `ngram_range=(1, 2)` (unigram + bigram)

3. **Chia dữ liệu:**
   - Training: 80%
   - Testing: 20%
   - Stratified split

### 3.3. Metrics đánh giá

| Metric | Công thức | Ý nghĩa |
|--------|-----------|---------|
| **Accuracy** | (TP + TN) / (TP + TN + FP + FN) | Tỷ lệ dự đoán đúng |
| **Precision** | TP / (TP + FP) | Độ chính xác của dự đoán Positive |
| **Recall** | TP / (TP + FN) | Tỷ lệ tìm được các mẫu Positive |
| **F1-Score** | 2 × (Precision × Recall) / (Precision + Recall) | Trung bình điều hòa |

---

## 📊 IV. KẾT QUẢ

### 4.1. Binary Classification (Positive vs Negative)

| Mô hình | Accuracy | Precision | Recall | F1-Score |
|---------|----------|-----------|--------|----------|
| **Linear Regression** | **85.29%** | **87.50%** | **94.23%** | **90.74%** |
| Naive Bayes | 77.94% | 77.61% | 100.00% | 87.39% |
| Logistic Regression | 76.47% | 76.47% | 100.00% | 86.67% |
| Neural Network | 76.47% | 76.47% | 100.00% | 86.67% |

### 4.2. Multiclass Classification (Negative/Neutral/Positive)

| Mô hình | Accuracy | Precision | Recall | F1-Score |
|---------|----------|-----------|--------|----------|
| Logistic Regression | 68.71% | 63.33% | 68.71% | 63.85% |
| Naive Bayes | 68.71% | 63.33% | 68.71% | 63.85% |
| Softmax Regression | 68.71% | 63.33% | 68.71% | 63.85% |
| Neural Network | 68.03% | 63.32% | 68.03% | 62.90% |

### 4.3. Clustering (K-Means)

| Metric | Giá trị |
|--------|---------|
| K (số clusters) | 3 |
| Silhouette Score | 0.006 |
| Inertia (SSE) | ~700 |

### 4.4. Nhận xét

1. **Linear Regression** cho kết quả tốt nhất với Binary Classification (85.29%)
2. **Naive Bayes** và **Logistic Regression** có performance tương đương
3. **Neural Network** không vượt trội do dataset nhỏ (732 samples)
4. **K-Means** cho Silhouette Score thấp, cho thấy clusters không rõ ràng

---

## 📁 CẤU TRÚC THƯ MỤC

```
SentimentAnalysis/
│
├── 📂 data/
│   ├── sentimentdataset.csv          # Dataset gốc từ Kaggle
│   └── 📂 processed/                 # Dữ liệu đã tiền xử lý
│       ├── full_tfidf.pkl
│       ├── train_data.pkl
│       ├── test_data.pkl
│       └── tfidf_vectorizer.pkl
│
├── 📂 notebooks/                     # 9 Jupyter Notebooks
│   ├── 01_Introduction_EDA.ipynb     # Giới thiệu + EDA
│   ├── 02_Preprocessing.ipynb        # Tiền xử lý dữ liệu
│   ├── 03_Linear_Regression.ipynb    # Linear Regression
│   ├── 04_Logistic_Regression.ipynb  # Logistic Regression
│   ├── 05_Naive_Bayes.ipynb          # Naive Bayes
│   ├── 06_Softmax_Regression.ipynb   # Softmax Regression
│   ├── 07_KMeans_Clustering.ipynb    # K-Means
│   ├── 08_Deep_Learning.ipynb        # Neural Network
│   └── 09_Model_Comparison.ipynb     # So sánh các mô hình
│
├── 📂 results/                       # Kết quả thực nghiệm
│   ├── model_comparison.png
│   ├── deep_learning_history.png
│   └── *.pkl (kết quả từng model)
│
├── 📂 src/                           # Source code Python
│   ├── __init__.py
│   ├── preprocessing.py              # Hàm tiền xử lý
│   ├── models.py                     # Các class mô hình
│   └── evaluation.py                 # Hàm đánh giá
│
├── run_all.py                        # Script chạy tất cả models
├── run_deep_learning.py              # Script chạy Deep Learning
├── requirements.txt                  # Thư viện cần thiết
├── HUONG_DAN_CHAY.md                 # Hướng dẫn chi tiết
└── README.md                         # File này
```

---

## 🚀 HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY

### Yêu cầu hệ thống

- **Python:** 3.8 - 3.11 (khuyến nghị 3.10)
- **RAM:** Tối thiểu 4GB
- **OS:** Windows / macOS / Linux

### Bước 1: Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### Bước 2: Chạy project

**Cách 1 - Chạy tự động (khuyến nghị):**
```bash
python run_all.py
python run_deep_learning.py
```

**Cách 2 - Chạy từng notebook:**
```bash
jupyter notebook
```
Mở các file trong thư mục `notebooks/` theo thứ tự 01 → 09

### Bước 3: Xem kết quả

- Biểu đồ: `results/model_comparison.png`
- Kết quả chi tiết: `results/*.pkl`

---

## 📚 TÀI LIỆU THAM KHẢO

1. Scikit-learn Documentation: https://scikit-learn.org/
2. TensorFlow Documentation: https://www.tensorflow.org/
3. NLTK Documentation: https://www.nltk.org/
4. Kaggle Dataset: https://www.kaggle.com/datasets/kashishparmar02/social-media-sentiments-analysis-dataset

---

## 📝 KẾT LUẬN

Project đã hoàn thành việc triển khai và so sánh 6 mô hình Machine Learning cho bài toán Sentiment Analysis:

✅ Linear Regression  
✅ Logistic Regression  
✅ Naive Bayes  
✅ Softmax Regression  
✅ K-Means Clustering  
✅ Neural Network (Deep Learning)

**Mô hình tốt nhất:** Linear Regression với Accuracy 85.29% cho Binary Classification.

---

<div align="center">

**© 2024 - Đoàn Nguyễn Hìu Nhi - MSSV: 4551130008**  
**Đại học Quy Nhơn - Khoa Sư phạm**

</div>
