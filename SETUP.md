# 🚀 HƯỚNG DẪN CÀI ĐẶT
## Dành cho người chưa có gì ngoài VS Code

---

## ✅ BƯỚC 1: CÀI ĐẶT PYTHON

### 1.1. Tải Python
- Truy cập: https://www.python.org/downloads/
- Tải **Python 3.10.x** (khuyến nghị) hoặc **Python 3.11.x**
- ⚠️ **QUAN TRỌNG:** Khi cài đặt, **PHẢI TICK** vào ô **"Add Python to PATH"**

### 1.2. Kiểm tra Python đã cài thành công
```powershell
python --version
```
Kết quả mong đợi: `Python 3.10.x` hoặc `Python 3.11.x`

---

## ✅ BƯỚC 2: CÀI ĐẶT CÁC THƯ VIỆN CẦN THIẾT

### 2.1. Mở Terminal trong VS Code
- Nhấn **Ctrl + `** (dấu backtick) hoặc
- Menu: **Terminal → New Terminal**

### 2.2. Di chuyển vào thư mục project
```powershell
cd D:\SentimentAnalysis
```
(Thay `D:\SentimentAnalysis` bằng đường dẫn thực tế sau khi giải nén)

### 2.3. Cài đặt tất cả thư viện cần thiết
```powershell
pip install -r requirements.txt
```

⏱️ **Thời gian:** Khoảng 5-10 phút (tùy tốc độ mạng)

### 2.4. Kiểm tra cài đặt thành công
```powershell
pip list
```
Phải thấy các thư viện: `pandas`, `numpy`, `scikit-learn`, `tensorflow`, `matplotlib`, `seaborn`, `streamlit`

---

## ✅ BƯỚC 3: CÀI ĐẶT EXTENSION CHO VS CODE (TÙY CHỌN NHƯNG NÊN CÀI)

### 3.1. Python Extension
1. Nhấn **Ctrl + Shift + X** để mở Extensions
2. Tìm kiếm: **Python** (của Microsoft)
3. Nhấn **Install**

### 3.2. Jupyter Extension (để chạy notebooks)
1. Tìm kiếm: **Jupyter** (của Microsoft)
2. Nhấn **Install**

---

## ✅ BƯỚC 4: CHẠY PROJECT

### Cách 1: Chạy tất cả models (tự động)
```powershell
python run_all.py
```

### Cách 2: Chạy từng notebook
1. Mở file `.ipynb` trong `notebooks/`
2. Nhấn **Run All** ở trên cùng
3. Chọn kernel: **Python 3.10.x** (hoặc phiên bản bạn đã cài)

### Cách 3: Chạy web demo
```powershell
cd web_demo
streamlit run app.py
```
Sau đó mở trình duyệt: http://localhost:8501

---

## ❓ XỬ LÝ SỰ CỐ

### Lỗi: "python không được nhận dạng"
**Nguyên nhân:** Chưa thêm Python vào PATH  
**Giải pháp:**
1. Gỡ cài đặt Python
2. Cài lại và **PHẢI TICK** "Add Python to PATH"
3. Khởi động lại máy tính

### Lỗi: "No module named 'xxx'"
**Nguyên nhân:** Thiếu thư viện  
**Giải pháp:**
```powershell
pip install xxx
```
(Thay `xxx` bằng tên thư viện bị thiếu)

### Lỗi: TensorFlow không cài được
**Nguyên nhân:** Python quá mới (3.12+)  
**Giải pháp:**
1. Gỡ Python hiện tại
2. Cài **Python 3.10.x** thay vì phiên bản mới nhất

### Lỗi: "sentimentdataset.csv not found"
**Nguyên nhân:** File dataset bị thiếu  
**Giải pháp:**
1. Tải dataset từ: https://www.kaggle.com/datasets/saurabhshahane/twitter-sentiment-dataset
2. Đổi tên thành `sentimentdataset.csv`
3. Copy vào thư mục `data/`

---

## 📦 DANH SÁCH ĐẦY ĐỦ CÁC THƯ VIỆN CẦN CÀI

| Thư viện | Phiên bản | Mục đích |
|----------|-----------|----------|
| pandas | ≥ 2.0.0 | Xử lý dữ liệu |
| numpy | ≥ 1.24.0 | Tính toán số học |
| scikit-learn | ≥ 1.3.0 | Machine Learning models |
| tensorflow | ≥ 2.15.0 | Deep Learning |
| matplotlib | ≥ 3.7.0 | Vẽ biểu đồ |
| seaborn | ≥ 0.12.0 | Biểu đồ đẹp |
| streamlit | ≥ 1.28.0 | Web demo |
| wordcloud | ≥ 1.9.0 | Word cloud visualization |

---

## 💡 LƯU Ý QUAN TRỌNG

1. ✅ **Phải cài Python trước** rồi mới cài thư viện
2. ✅ **Phải tick "Add to PATH"** khi cài Python
3. ✅ **Nên cài Python 3.10.x** thay vì phiên bản mới nhất
4. ✅ Dataset phải có tên chính xác: `sentimentdataset.csv`
5. ✅ Dataset phải nằm trong thư mục `data/`

---

## 📞 HỖ TRỢ

Nếu gặp lỗi không giải quyết được, gửi screenshot lỗi kèm theo:
1. Kết quả lệnh: `python --version`
2. Kết quả lệnh: `pip list`
3. Thông báo lỗi chi tiết

---

**Sinh viên thực hiện:** Đoàn Nguyễn Hìu Nhi  
**MSSV:** 4551130008  
**Trường:** Đại học Quy Nhơn
