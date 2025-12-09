# 🌐 WEB DEMO - SENTIMENT ANALYSIS

Demo web đơn giản để thử nghiệm các mô hình Sentiment Analysis.

---

## 🚀 HƯỚNG DẪN CHẠY

### Bước 1: Cài đặt thư viện

```bash
pip install streamlit scikit-learn numpy pandas
```

Hoặc:

```bash
pip install -r requirements_web.txt
```

### Bước 2: Copy models đã train

Chạy script sau để copy models vào thư mục `saved_models/`:

```bash
# Từ thư mục gốc SentimentAnalysis
python web_demo/copy_models.py
```

Hoặc copy thủ công:
- `data/processed/tfidf_vectorizer.pkl` → `web_demo/saved_models/`
- `results/*.pkl` → `web_demo/saved_models/`

### Bước 3: Chạy web

```bash
cd web_demo
streamlit run app.py
```

Web sẽ tự động mở tại: **http://localhost:8501**

---

## 📋 TÍNH NĂNG

✅ Nhập văn bản tiếng Anh  
✅ Chọn mô hình: Naive Bayes / Logistic Regression / Linear Regression  
✅ Dự đoán cảm xúc: Positive / Negative / Neutral  
✅ Hiển thị độ tin cậy  
✅ Các ví dụ mẫu  

---

## 🎨 GIAO DIỆN

- **Header:** Tiêu đề + thông tin sinh viên
- **Input:** Text area để nhập văn bản
- **Model Selection:** Dropdown chọn mô hình
- **Button:** Nút "Dự đoán cảm xúc"
- **Output:** Hiển thị kết quả với emoji và màu sắc

---

## ⚙️ CÔNG NGHỆ

- **Framework:** Streamlit
- **ML Models:** scikit-learn
- **Preprocessing:** Regex, TF-IDF

---

## 📝 LƯU Ý

1. Văn bản phải là **tiếng Anh**
2. Models phải được train trước (chạy `run_all.py`)
3. Web chạy ở chế độ demo (không cần database)

---

## 🐛 XỬ LÝ LỖI

**Lỗi: "Không tìm thấy saved_models/"**
→ Chạy `copy_models.py` hoặc copy thủ công

**Lỗi: "ModuleNotFoundError: No module named 'streamlit'"**
→ Cài đặt: `pip install streamlit`

**Lỗi: Web không mở**
→ Kiểm tra port 8501 có bị chiếm không

---

## 👨‍🎓 THÔNG TIN

**Sinh viên:** Đoàn Nguyễn Hìu Nhi  
**MSSV:** 4551130008  
**Trường:** Đại học Quy Nhơn
