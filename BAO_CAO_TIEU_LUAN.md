# 📝 BÁO CÁO TIỂU LUẬN CUỐI KỲ

<div align="center">

# **ỨNG DỤNG HỌC MÁY TRONG PHÂN TÍCH CẢM XÚC**
## **SENTIMENT ANALYSIS (OPINION MINING)**

---

**Môn học:** Nhập môn Học máy  
**Giảng viên hướng dẫn:** TS. Lê Quang Hùng  

---

**Sinh viên thực hiện:**  
**Đoàn Nguyễn Hìu Nhi**  
**MSSV: 4551130008**  
**Lớp: Sư phạm Tin học K45**  

---

**Khoa Sư phạm – Trường Đại học Quy Nhơn**  
**Năm học 2024 - 2025**

</div>

---

## 📋 MỤC LỤC

1. [Introduction (Giới thiệu)](#1-introduction-giới-thiệu)
2. [Problem Statement (Phát biểu bài toán)](#2-problem-statement-phát-biểu-bài-toán)
3. [Methodology (Phương pháp)](#3-methodology-phương-pháp)
4. [Experiments (Thực nghiệm)](#4-experiments-thực-nghiệm)
   - 4.1. Dataset
   - 4.2. Metric Evaluation
   - 4.3. Experimental Setup
5. [Results and Discussion (Kết quả và Thảo luận)](#5-results-and-discussion-kết-quả-và-thảo-luận)
6. [Conclusion (Kết luận)](#6-conclusion-kết-luận)
7. [References (Tài liệu tham khảo)](#7-references-tài-liệu-tham-khảo)

---

# 1. INTRODUCTION (Giới thiệu)

## 1.1. What is Sentiment Analysis? (Sentiment Analysis là gì?)

**Sentiment Analysis** (Phân tích cảm xúc), còn được gọi là **Opinion Mining** (Khai phá quan điểm), là một lĩnh vực nghiên cứu trong Xử lý Ngôn ngữ Tự nhiên (Natural Language Processing - NLP) và Học máy (Machine Learning). Mục tiêu của Sentiment Analysis là xác định và trích xuất thông tin chủ quan từ văn bản, cụ thể là xác định thái độ, cảm xúc hoặc quan điểm của người viết đối với một chủ đề, sản phẩm hoặc dịch vụ cụ thể.

Sentiment Analysis có thể được phân loại thành nhiều cấp độ:

- **Document-level:** Phân tích cảm xúc của toàn bộ văn bản
- **Sentence-level:** Phân tích từng câu riêng lẻ
- **Aspect-level:** Phân tích cảm xúc về từng khía cạnh cụ thể

## 1.2. Why is Sentiment Analysis important? (Tại sao Sentiment Analysis quan trọng?)

Trong thời đại số hóa, lượng dữ liệu văn bản được tạo ra hàng ngày là khổng lồ. Sentiment Analysis đóng vai trò quan trọng trong nhiều lĩnh vực:

### 🛒 Thương mại điện tử (E-commerce)
- Phân tích đánh giá sản phẩm từ khách hàng
- Tự động phân loại review tích cực/tiêu cực
- Hỗ trợ quyết định mua hàng

### 📱 Mạng xã hội (Social Media)
- Theo dõi xu hướng dư luận
- Phát hiện khủng hoảng truyền thông
- Đánh giá hiệu quả chiến dịch marketing

### 🏢 Doanh nghiệp (Business Intelligence)
- Đo lường mức độ hài lòng khách hàng
- Phân tích phản hồi về sản phẩm/dịch vụ
- Cải thiện chất lượng dịch vụ khách hàng

### 🏛️ Chính trị và Xã hội
- Phân tích quan điểm công chúng về các chính sách
- Dự đoán kết quả bầu cử
- Theo dõi phản ứng của cộng đồng

### 📈 Tài chính (Finance)
- Phân tích tin tức tài chính
- Dự đoán xu hướng thị trường
- Đánh giá rủi ro đầu tư

---

# 2. PROBLEM STATEMENT (Phát biểu bài toán)

## 2.1. Định nghĩa bài toán

Bài toán **Sentiment Analysis** trong đồ án này được định nghĩa như sau:

| Thành phần | Mô tả |
|------------|-------|
| **Input** | Một đoạn văn bản (text) từ mạng xã hội |
| **Output** | Nhãn cảm xúc: **Positive** (Tích cực), **Negative** (Tiêu cực), hoặc **Neutral** (Trung lập) |
| **Mục tiêu** | Xây dựng mô hình Machine Learning có khả năng tự động phân loại cảm xúc của văn bản |

## 2.2. Các thách thức

### 2.2.1. Thách thức về ngôn ngữ
- **Irony và Sarcasm:** Câu có vẻ tích cực nhưng ý nghĩa tiêu cực
  - Ví dụ: *"Great, another Monday!"* (mỉa mai)
- **Negation:** Phủ định làm đảo ngược ý nghĩa
  - Ví dụ: *"This is not good"* vs *"This is good"*
- **Comparative sentences:** Câu so sánh
  - Ví dụ: *"iPhone is better than Samsung"*

### 2.2.2. Thách thức về dữ liệu
- **Imbalanced data:** Dữ liệu không cân bằng giữa các lớp
- **Noisy data:** Dữ liệu nhiễu từ mạng xã hội (viết tắt, emoji, slang)
- **Domain-specific:** Từ vựng khác nhau giữa các lĩnh vực

### 2.2.3. Thách thức về kỹ thuật
- **Feature extraction:** Trích xuất đặc trưng từ văn bản
- **Model selection:** Lựa chọn mô hình phù hợp
- **Overfitting:** Mô hình quá khớp với dữ liệu huấn luyện

## 2.3. Phạm vi đồ án

Trong đồ án này, chúng tôi tập trung vào:

1. **Binary Classification:** Phân loại Positive vs Negative
2. **Multiclass Classification:** Phân loại Positive vs Negative vs Neutral
3. **Unsupervised Clustering:** Phân cụm văn bản không có nhãn

---

# 3. METHODOLOGY (Phương pháp)

## 3.1. Quy trình tổng quan

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐    ┌────────────┐
│   Raw Data  │ -> │ Preprocessing│ -> │   Feature   │ -> │   Model     │ -> │ Evaluation │
│   (Text)    │    │   (Clean)    │    │  Extraction │    │  Training   │    │  (Metrics) │
└─────────────┘    └──────────────┘    └─────────────┘    └──────────────┘    └────────────┘
```

## 3.2. Tiền xử lý dữ liệu (Preprocessing)

### 3.2.1. Làm sạch văn bản (Text Cleaning)

```python
def clean_text(text):
    # 1. Chuyển về chữ thường
    text = text.lower()
    
    # 2. Xóa URL
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # 3. Xóa mentions và hashtags
    text = re.sub(r'@\w+|#\w+', '', text)
    
    # 4. Xóa ký tự đặc biệt và số
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\d+', '', text)
    
    # 5. Xóa khoảng trắng thừa
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
```

### 3.2.2. Trích xuất đặc trưng (Feature Extraction)

Sử dụng **TF-IDF (Term Frequency - Inverse Document Frequency)**:

$$TF(t, d) = \frac{\text{Số lần từ } t \text{ xuất hiện trong văn bản } d}{\text{Tổng số từ trong văn bản } d}$$

$$IDF(t) = \log\frac{\text{Tổng số văn bản}}{\text{Số văn bản chứa từ } t}$$

$$TF\text{-}IDF(t, d) = TF(t, d) \times IDF(t)$$

**Cấu hình TF-IDF:**
- `max_features = 3000`: Giữ 3000 từ quan trọng nhất
- `ngram_range = (1, 2)`: Sử dụng unigram và bigram
- `min_df = 2`: Từ phải xuất hiện ít nhất 2 lần
- `max_df = 0.95`: Loại bỏ từ xuất hiện quá nhiều (>95% văn bản)

## 3.3. Các mô hình Machine Learning

### 3.3.1. Linear Regression

**Mục đích:** Dự đoán sentiment score liên tục, sau đó dùng threshold để phân loại.

**Công thức:**
$$\hat{y} = w_0 + w_1x_1 + w_2x_2 + ... + w_nx_n = \mathbf{w}^T\mathbf{x}$$

**Hàm mất mát (MSE):**
$$J(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

### 3.3.2. Logistic Regression

**Mục đích:** Phân loại nhị phân (Binary Classification)

**Hàm Sigmoid:**
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**Dự đoán xác suất:**
$$P(y=1|x) = \sigma(\mathbf{w}^T\mathbf{x}) = \frac{1}{1 + e^{-\mathbf{w}^T\mathbf{x}}}$$

**Hàm mất mát (Binary Cross-Entropy):**
$$J(\mathbf{w}) = -\frac{1}{n}\sum_{i=1}^{n}[y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$$

### 3.3.3. Naive Bayes

**Mục đích:** Phân loại dựa trên định lý Bayes với giả định các đặc trưng độc lập.

**Định lý Bayes:**
$$P(y|x_1, x_2, ..., x_n) = \frac{P(y) \cdot P(x_1, x_2, ..., x_n|y)}{P(x_1, x_2, ..., x_n)}$$

**Giả định Naive (độc lập có điều kiện):**
$$P(x_1, x_2, ..., x_n|y) = \prod_{i=1}^{n} P(x_i|y)$$

**Multinomial Naive Bayes (cho văn bản):**
$$P(x_i|y) = \frac{N_{yi} + \alpha}{N_y + \alpha \cdot n}$$

Trong đó:
- $N_{yi}$: Số lần từ $x_i$ xuất hiện trong các văn bản thuộc lớp $y$
- $N_y$: Tổng số từ trong các văn bản thuộc lớp $y$
- $\alpha$: Laplace smoothing parameter (thường = 1)

### 3.3.4. Softmax Regression

**Mục đích:** Mở rộng Logistic Regression cho bài toán đa lớp (Multiclass).

**Hàm Softmax:**
$$P(y=k|x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

Trong đó: $z_k = \mathbf{w}_k^T\mathbf{x}$

**Tính chất:**
- $0 \leq P(y=k|x) \leq 1$
- $\sum_{k=1}^{K} P(y=k|x) = 1$

**Hàm mất mát (Cross-Entropy):**
$$J(\mathbf{W}) = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K} y_{ik}\log(\hat{y}_{ik})$$

### 3.3.5. K-Means Clustering

**Mục đích:** Phân cụm văn bản không giám sát (Unsupervised).

**Thuật toán:**
1. Khởi tạo K centroids ngẫu nhiên
2. Gán mỗi điểm vào cluster có centroid gần nhất
3. Cập nhật centroid = trung bình các điểm trong cluster
4. Lặp lại bước 2-3 cho đến khi hội tụ

**Hàm mục tiêu (Inertia/SSE):**
$$J = \sum_{i=1}^{n} \sum_{k=1}^{K} r_{ik} ||\mathbf{x}_i - \boldsymbol{\mu}_k||^2$$

Trong đó:
- $r_{ik} = 1$ nếu $\mathbf{x}_i$ thuộc cluster $k$
- $\boldsymbol{\mu}_k$ là centroid của cluster $k$

### 3.3.6. Neural Network (Deep Learning)

**Mục đích:** Học các pattern phức tạp trong dữ liệu.

**Kiến trúc:**
```
Input Layer (TF-IDF features: 3000)
        ↓
Dense Layer (256 units, ReLU) + BatchNorm + Dropout(0.5)
        ↓
Dense Layer (128 units, ReLU) + BatchNorm + Dropout(0.3)
        ↓
Dense Layer (64 units, ReLU)
        ↓
Output Layer (Softmax, 3 classes)
```

**Hàm kích hoạt ReLU:**
$$f(x) = \max(0, x)$$

**Dropout:** Ngẫu nhiên tắt một số neurons trong quá trình training để tránh overfitting.

---

# 4. EXPERIMENTS (Thực nghiệm)

## 4.1. Dataset

### 4.1.1. Nguồn dữ liệu

| Thông tin | Chi tiết |
|-----------|----------|
| **Tên dataset** | Social Media Sentiments Analysis Dataset |
| **Nguồn** | Kaggle |
| **Link** | https://www.kaggle.com/datasets/kashishparmar02/social-media-sentiments-analysis-dataset |
| **Số lượng mẫu** | 732 samples |
| **Ngôn ngữ** | Tiếng Anh |

### 4.1.2. Các thuộc tính

| Cột | Mô tả | Kiểu dữ liệu |
|-----|-------|--------------|
| Text | Nội dung bài đăng | String |
| Sentiment | Nhãn cảm xúc | String |
| Timestamp | Thời gian đăng | Datetime |
| User | Tên người dùng | String |
| Platform | Nền tảng (Twitter, Instagram, Facebook) | String |
| Hashtags | Các hashtag | String |
| Retweets | Số lượt chia sẻ | Integer |
| Likes | Số lượt thích | Integer |
| Country | Quốc gia | String |

### 4.1.3. Phân bố dữ liệu

**Phân bố theo Sentiment:**

| Sentiment | Số lượng | Tỷ lệ |
|-----------|----------|-------|
| Positive | 257 | 35.1% |
| Neutral | 394 | 53.8% |
| Negative | 81 | 11.1% |

**Nhận xét:** Dữ liệu không cân bằng (imbalanced), với lớp Neutral chiếm đa số và lớp Negative chiếm thiểu số.

## 4.2. Metric Evaluation (Các độ đo đánh giá)

### 4.2.1. Confusion Matrix

```
                    Predicted
                 Pos    Neg
Actual  Pos      TP     FN
        Neg      FP     TN
```

### 4.2.2. Các metrics

| Metric | Công thức | Ý nghĩa |
|--------|-----------|---------|
| **Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | Tỷ lệ dự đoán đúng tổng thể |
| **Precision** | $\frac{TP}{TP + FP}$ | Trong các mẫu dự đoán Positive, bao nhiêu đúng? |
| **Recall** | $\frac{TP}{TP + FN}$ | Trong các mẫu thực sự Positive, bao nhiêu được tìm ra? |
| **F1-Score** | $2 \times \frac{Precision \times Recall}{Precision + Recall}$ | Trung bình điều hòa của Precision và Recall |

### 4.2.3. Metrics cho Clustering

| Metric | Công thức | Ý nghĩa |
|--------|-----------|---------|
| **Silhouette Score** | $\frac{b - a}{\max(a, b)}$ | Đo độ phân tách và gắn kết của clusters (-1 đến 1) |
| **Inertia (SSE)** | $\sum_{i=1}^{n} ||\mathbf{x}_i - \boldsymbol{\mu}_{c_i}||^2$ | Tổng bình phương khoảng cách đến centroid |

## 4.3. Experimental Setup (Cài đặt thực nghiệm)

### 4.3.1. Môi trường

| Thành phần | Phiên bản |
|------------|-----------|
| Python | 3.10.11 |
| scikit-learn | 1.3.x |
| TensorFlow | 2.15.0 |
| pandas | 2.x |
| numpy | 1.x |

### 4.3.2. Chia dữ liệu

- **Training set:** 80%
- **Test set:** 20%
- **Phương pháp:** Stratified Split (giữ nguyên tỷ lệ các lớp)
- **Random state:** 42 (để reproducible)

### 4.3.3. Cấu hình các mô hình

**Logistic Regression:**
```python
LogisticRegression(max_iter=1000, random_state=42)
```

**Naive Bayes:**
```python
MultinomialNB(alpha=1.0)  # Laplace smoothing
```

**Softmax Regression:**
```python
LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
```

**K-Means:**
```python
KMeans(n_clusters=3, random_state=42, n_init=10)
```

**Neural Network:**
```python
Sequential([
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(3, activation='softmax')
])
# Optimizer: Adam (lr=0.001)
# Loss: sparse_categorical_crossentropy
# Epochs: 50 (with Early Stopping)
```

---

# 5. RESULTS AND DISCUSSION (Kết quả và Thảo luận)

## 5.1. Kết quả Binary Classification (Positive vs Negative)

| Mô hình | Accuracy | Precision | Recall | F1-Score |
|---------|----------|-----------|--------|----------|
| **Linear Regression** | **85.29%** | **87.50%** | **94.23%** | **90.74%** |
| Naive Bayes | 77.94% | 77.61% | 100.00% | 87.39% |
| Logistic Regression | 76.47% | 76.47% | 100.00% | 86.67% |
| Neural Network | 76.47% | 76.47% | 100.00% | 86.67% |

### Nhận xét:

1. **Linear Regression** đạt Accuracy cao nhất (85.29%) với F1-Score 90.74%
2. **Naive Bayes** và **Logistic Regression** có Recall = 100%, nghĩa là tìm được tất cả các mẫu Positive
3. **Neural Network** không vượt trội do dataset nhỏ (chỉ 338 samples cho binary)

## 5.2. Kết quả Multiclass Classification (3 classes)

| Mô hình | Accuracy | Precision | Recall | F1-Score |
|---------|----------|-----------|--------|----------|
| Logistic Regression | 68.71% | 63.33% | 68.71% | 63.85% |
| Naive Bayes | 68.71% | 63.33% | 68.71% | 63.85% |
| Softmax Regression | 68.71% | 63.33% | 68.71% | 63.85% |
| Neural Network | 68.03% | 63.32% | 68.03% | 62.90% |

### Nhận xét:

1. Các mô hình có performance tương đương (~68.7% Accuracy)
2. F1-Score giảm so với Binary do thêm lớp Neutral
3. Lớp Negative có ít mẫu nhất nên khó dự đoán chính xác

## 5.3. Kết quả K-Means Clustering

| Metric | Giá trị |
|--------|---------|
| K (số clusters) | 3 |
| Silhouette Score | 0.006 |
| Inertia | ~700 |

### Nhận xét:

1. **Silhouette Score rất thấp** (gần 0), cho thấy các clusters không phân tách rõ ràng
2. Dữ liệu văn bản sau TF-IDF có chiều cao, khó phân cụm tốt
3. K-Means không phù hợp lắm cho sentiment analysis

## 5.4. So sánh và Thảo luận

### 5.4.1. So sánh Logistic Regression vs Naive Bayes

| Tiêu chí | Logistic Regression | Naive Bayes |
|----------|---------------------|-------------|
| Accuracy | 76.47% | 77.94% |
| Tốc độ huấn luyện | Trung bình | Nhanh |
| Interpretability | Cao (xem weights) | Trung bình |
| Giả định | Không | Độc lập features |

**Kết luận:** Naive Bayes nhỉnh hơn một chút và nhanh hơn, phù hợp cho baseline.

### 5.4.2. Tại sao Linear Regression tốt nhất?

1. Dataset nhỏ và đơn giản
2. Linear Regression có thể học được pattern tuyến tính tốt
3. Threshold 0.5 phù hợp với phân bố dữ liệu

### 5.4.3. Tại sao Neural Network không tốt hơn?

1. **Dataset quá nhỏ** (732 samples) → Neural Network cần nhiều dữ liệu
2. **Overfitting:** Mô hình phức tạp với ít dữ liệu
3. **TF-IDF features:** Neural Network hoạt động tốt hơn với word embeddings

### 5.4.4. Hạn chế của đồ án

1. **Dataset nhỏ:** Chỉ 732 samples
2. **Imbalanced data:** Lớp Negative chiếm thiểu số
3. **Chỉ sử dụng TF-IDF:** Chưa thử các phương pháp embedding hiện đại
4. **Tiếng Anh:** Chưa áp dụng cho tiếng Việt

---

# 6. CONCLUSION (Kết luận)

## 6.1. Tóm tắt

Đồ án đã hoàn thành việc:

✅ Nghiên cứu và triển khai bài toán **Sentiment Analysis**  
✅ Áp dụng **6 mô hình Machine Learning**: Linear Regression, Logistic Regression, Naive Bayes, Softmax Regression, K-Means, Neural Network  
✅ Đánh giá và so sánh các mô hình dựa trên **Accuracy, Precision, Recall, F1-Score**  
✅ Phân tích ưu nhược điểm của từng phương pháp  

## 6.2. Kết quả chính

| Bài toán | Mô hình tốt nhất | Accuracy |
|----------|------------------|----------|
| Binary Classification | Linear Regression | 85.29% |
| Multiclass Classification | Logistic/NB/Softmax | 68.71% |

## 6.3. Bài học rút ra

1. **Với dataset nhỏ**, các mô hình đơn giản (Linear, Logistic, Naive Bayes) thường hoạt động tốt hơn mô hình phức tạp (Neural Network)

2. **Feature engineering** (TF-IDF) đóng vai trò quan trọng trong sentiment analysis

3. **Data preprocessing** ảnh hưởng lớn đến kết quả

4. **Evaluation metrics** cần được chọn phù hợp với bài toán

## 6.4. Hướng phát triển

1. **Sử dụng dataset lớn hơn** để Neural Network phát huy hiệu quả

2. **Áp dụng Word Embeddings** (Word2Vec, GloVe, FastText)

3. **Thử nghiệm các mô hình Deep Learning hiện đại**:
   - LSTM, GRU cho sequential data
   - BERT, RoBERTa cho contextual embeddings

4. **Xử lý Imbalanced Data**:
   - Oversampling (SMOTE)
   - Undersampling
   - Class weights

5. **Mở rộng sang tiếng Việt** với các công cụ như PhoBERT

---

# 7. REFERENCES (Tài liệu tham khảo)

1. Liu, B. (2012). *Sentiment Analysis and Opinion Mining*. Morgan & Claypool Publishers.

2. Pang, B., & Lee, L. (2008). *Opinion Mining and Sentiment Analysis*. Foundations and Trends in Information Retrieval.

3. Scikit-learn Documentation. https://scikit-learn.org/stable/

4. TensorFlow Documentation. https://www.tensorflow.org/

5. Kaggle - Social Media Sentiments Analysis Dataset. https://www.kaggle.com/datasets/kashishparmar02/social-media-sentiments-analysis-dataset

6. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.

7. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

---

# PHỤ LỤC

## Phụ lục A: Các chủ đề tìm hiểu chi tiết

Xem các notebooks trong thư mục `notebooks/`:

| STT | Chủ đề | File | Nội dung |
|-----|--------|------|----------|
| 1 | Logistic Regression | `04_Logistic_Regression.ipynb` | I. Bài toán - II. Mô hình - III. Thực nghiệm |
| 2 | Naive Bayes | `05_Naive_Bayes.ipynb` | So sánh với Logistic Regression |
| 3 | Softmax Regression | `06_Softmax_Regression.ipynb` | Mô hình đa lớp |
| 4 | K-Means | `07_KMeans_Clustering.ipynb` | Phân cụm không giám sát |
| 5 | Deep Learning | `08_Deep_Learning.ipynb` | Neural Network cơ bản |

## Phụ lục B: Hướng dẫn chạy code

```bash
# Cài đặt thư viện
pip install -r requirements.txt

# Chạy tất cả mô hình
python run_all.py
python run_deep_learning.py

# Hoặc chạy từng notebook
jupyter notebook
```

---

<div align="center">

**--- HẾT ---**

**Đoàn Nguyễn Hìu Nhi - MSSV: 4551130008**  
**Đại học Quy Nhơn - Khoa Sư phạm**  
**Năm học 2024 - 2025**

</div>
